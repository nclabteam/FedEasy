"""FedMeanStd: Federated Aggregation With Outliers Filtering (IEEE Access, 2026).
Paper: https://doi.org/10.1109/ACCESS.2025.3648805
Reference implementation: https://github.com/nclabteam/FedMeanStd (ts.py, ts_aggregate.py)

Client models outside a mean / standard-deviation confidence interval are excluded from FedAvg.

Every round, over the m client models W' received:

    mu    = (1/m) * sum_c w^c
    sigma = sqrt((1/m) * sum_c (w^c - mu)^2)
    S_k   = {c : |w^c - mu| <= lambda * sigma}      (S_k = all clients if empty)
    w_t+1 = sum_{k in S_k} (n_k / N) * w^k

Note: by Samuelson's inequality no value can be more than sqrt(m - 1) population standard
deviations from the mean, so lambda >= sqrt(m - 1) never filters anything (FedMeanStd == FedAvg).
"""

import csv
import json
import os
from logging import INFO, WARNING
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from flwr.common import FitRes, NDArrays, Parameters, Scalar, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.common.logger import log
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg
from flwr.server.strategy.aggregate import aggregate

CRITERIA = ("paper", "original", "distance")


def select_paper(weights: List[NDArrays], std_lambda: float) -> np.ndarray:
    """Algorithm 1: keep client c if |w^c - mu| <= lambda * sigma for every parameter."""
    keep = np.ones(len(weights), dtype=bool)
    for layer in zip(*weights):
        values = np.stack(layer).reshape(len(weights), -1).astype(np.float64)
        mean, std = values.mean(axis=0), values.std(axis=0)
        keep &= np.all(np.abs(values - mean) <= std_lambda * std, axis=1)
    return np.flatnonzero(keep)


def select_original(weights: List[NDArrays], std_lambda: float) -> np.ndarray:
    """Exact behaviour of ``selected_clients_mean_std`` in the reference code.

    Per layer it applies ``np.all(..., axis=1)`` on the un-flattened layer, so for layers with
    more than two dimensions a client passes if *any* remaining position is in range for all
    entries along axis 1; the selected sets of all layers are then intersected.
    """
    selected = np.arange(len(weights))
    for layer in zip(*weights):
        values = np.stack(layer)
        mean, std = values.mean(axis=0), values.std(axis=0)
        within = (values >= mean - std_lambda * std) & (values <= mean + std_lambda * std)
        if within.ndim > 1:
            within = np.all(within, axis=1)
        selected = np.intersect1d(selected, np.unique(np.where(within)[0]))
    return selected


def select_distance(weights: List[NDArrays], std_lambda: float) -> np.ndarray:
    """Vector form: keep client c if ||w^c - mu|| <= lambda * sqrt(mean_c ||w^c - mu||^2)."""
    sq_dist = np.zeros(len(weights))
    for layer in zip(*weights):
        values = np.stack(layer).reshape(len(weights), -1).astype(np.float64)
        sq_dist += np.sum((values - values.mean(axis=0)) ** 2, axis=1)
    dist, sigma = np.sqrt(sq_dist), np.sqrt(sq_dist.mean())
    return np.flatnonzero(dist <= std_lambda * sigma)


SELECTORS = {"paper": select_paper, "original": select_original, "distance": select_distance}


class FedMeanStdStrategy(FedAvg):
    """FedAvg over the clients whose models fall within mean +/- lambda * std."""

    def __init__(
        self,
        *,
        std_lambda: float = 5.0,
        criterion: str = "paper",
        out_dir: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if criterion not in CRITERIA:
            raise ValueError(f"Unknown fedmeanstd criterion '{criterion}', expected one of {CRITERIA}")
        self.std_lambda = float(std_lambda)
        self.criterion = criterion
        self.filter_log = os.path.join(out_dir, "client_filter.csv") if out_dir else None
        if self.filter_log:
            with open(self.filter_log, "w", newline="") as f:
                csv.writer(f).writerow(["round", "num_clients", "num_selected", "fallback", "selected", "filtered"])

    def __repr__(self) -> str:
        return "FedMeanStd"

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if not results:
            return None, {}
        if not self.accept_failures and failures:
            return None, {}

        weights = [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
        selected = SELECTORS[self.criterion](weights, self.std_lambda)
        # Fallback (Algorithm 1, lines 30-31): use all clients if none meet the criterion
        fallback = len(selected) == 0
        if fallback:
            selected = np.arange(len(results))

        cids = [client.cid for client, _ in results]
        kept = [cids[i] for i in selected]
        dropped = [cid for cid in cids if cid not in set(kept)]
        log(INFO, f"FedMeanStd round {server_round}: kept {len(kept)}/{len(cids)} clients"
                  f"{' (fallback: none within the interval)' if fallback else ''} filtered={dropped}")
        if self.filter_log:
            with open(self.filter_log, "a", newline="") as f:
                csv.writer(f).writerow(
                    [server_round, len(cids), len(kept), int(fallback), json.dumps(kept), json.dumps(dropped)]
                )

        parameters_aggregated = ndarrays_to_parameters(
            aggregate([(weights[i], results[i][1].num_examples) for i in selected])
        )

        metrics_aggregated: Dict[str, Scalar] = {}
        if self.fit_metrics_aggregation_fn:
            fit_metrics = [(results[i][1].num_examples, results[i][1].metrics) for i in selected]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)
        elif server_round == 1:
            log(WARNING, "No fit_metrics_aggregation_fn provided")
        metrics_aggregated.update({"num_selected": len(kept), "num_filtered": len(dropped)})
        return parameters_aggregated, metrics_aggregated
