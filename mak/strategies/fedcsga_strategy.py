"""FedCSGA: Evolutionary Client Selection with Joint Statistical and System Heterogeneity
in Federated Learning (Journal of Systems Architecture, Vol. 176, 2026, 103813).
Reference implementation: https://github.com/nclabteam/FedCSGA

Client selection is solved as a subset-level combinatorial problem with a genetic algorithm.
Each chromosome is a set of m clients with fitness

    Fitness(S) = (sum_{c in S} Res(c)) * (1/|S|) * sum_{c in S} exp(-gamma * f_c)
    Res(c)     = lambda_r * Res_stat(c) + lambda_s * Res_sys(c)
    Res_stat   = |D_c| * L_c,   Res_sys = 1 / tau_c

|D_c| is the client's dataset size, L_c its latest training loss, tau_c its time per local
update (from the resource tier it reports this round) and f_c how often it was selected so far.
Aggregation is plain FedAvg.
"""

import concurrent.futures
import csv
import json
import math
import os
import random
import time
from collections import defaultdict
from logging import INFO
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from flwr.common import FitIns, FitRes, GetPropertiesIns, Parameters, Scalar
from flwr.common.logger import log
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

Properties = Dict[str, Dict]


class ResourceScorer:
    """Res(c) = lambda_r * Res_stat(c) + lambda_s * Res_sys(c), each term max-normalised to [0, 1].

    Robustness options perturb what the server observes: Laplace noise on the statistical metrics
    (privacy_noise_scale), uniform multiplicative noise on the system metric (system_variance) and
    stale, last-reported metrics with probability stale_prob.
    """

    def __init__(self, cfg: dict) -> None:
        self.lambda_stat = cfg["lambda_stat"]
        self.lambda_sys = cfg["lambda_sys"]
        self.privacy_noise_scale = cfg.get("privacy_noise_scale", 0.0)
        self.system_variance = cfg.get("system_variance", 0.0)
        self.stale_prob = cfg.get("stale_prob", 0.0)
        self.last_reported: Properties = {}

    def _observed(self, cid: str, props: Properties) -> Dict:
        if random.random() < self.stale_prob and cid in self.last_reported:
            return self.last_reported[cid]
        self.last_reported[cid] = props[cid]
        return props[cid]

    def _privatize(self, dataset_size: float, prev_loss: float) -> Tuple[float, float]:
        if self.privacy_noise_scale > 0:
            # dataset sizes are ~2 orders of magnitude larger than losses, hence the 10x scale
            dataset_size = max(1.0, dataset_size + np.random.laplace(0.0, self.privacy_noise_scale * 10))
            prev_loss = max(0.0, prev_loss + np.random.laplace(0.0, self.privacy_noise_scale))
        return dataset_size, prev_loss

    def score(self, cids: List[str], props: Properties) -> Dict[str, float]:
        stat, sys = {}, {}
        for cid in cids:
            observed = self._observed(cid, props)
            dataset_size, prev_loss = self._privatize(
                float(observed["dataset_size"]), float(observed["prev_loss"])
            )
            stat[cid] = dataset_size * prev_loss
            sys_metric = 1.0 / float(observed["tau"])
            if self.system_variance > 0:
                sys_metric *= 1.0 + np.random.uniform(-self.system_variance, self.system_variance)
            sys[cid] = max(0.0, sys_metric)

        max_stat = max(stat.values()) or 1.0
        max_sys = max(sys.values()) or 1.0
        return {
            cid: self.lambda_stat * stat[cid] / max_stat + self.lambda_sys * sys[cid] / max_sys
            for cid in cids
        }


class GeneticSelector:
    """Evolves fixed-size client subsets to maximise the FedCSGA fitness.

    fitness variant (ablation): ``full`` (default), ``resource`` drops the history-aware factor,
    ``history`` skips the GA and picks the least-selected clients.
    """

    def __init__(self, cfg: dict, scorer: ResourceScorer) -> None:
        self.scorer = scorer
        self.population_size = cfg["population_size"]
        self.generations = cfg["generations"]
        self.parent_frac = cfg["parent_frac"]
        self.offspring_frac = cfg["offspring_frac"]
        self.tournament_size = cfg["tournament_size"]
        self.gamma = cfg["gamma"]
        self.variant = cfg.get("fitness", "full")
        if self.variant not in ("full", "resource", "history"):
            raise ValueError(f"Unknown fedcsga fitness '{self.variant}', expected full | resource | history")
        self.selection_count: Dict[str, int] = defaultdict(int)

    def fitness(self, subset: List[str], scores: Dict[str, float]) -> float:
        base = sum(scores[cid] for cid in subset)
        if self.variant == "resource":
            return float(base)
        weight = np.mean([math.exp(-self.gamma * self.selection_count[cid]) for cid in subset])
        return float(base * weight)

    def select(self, cids: List[str], num_clients: int, props: Properties) -> Tuple[List[str], float, float]:
        start = time.time()
        scores = self.scorer.score(cids, props)
        if self.variant == "history":
            best = sorted(cids, key=lambda cid: self.selection_count[cid])[:num_clients]
        else:
            best = self._evolve(cids, num_clients, scores)
        best_fitness = self.fitness(best, scores)
        for cid in best:
            self.selection_count[cid] += 1
        return best, best_fitness, time.time() - start

    def _cached_fitness(self, scores: Dict[str, float]):
        # fitness depends only on set membership and is fixed within a round
        cache: Dict[frozenset, float] = {}

        def fitness(subset: List[str]) -> float:
            key = frozenset(subset)
            if key not in cache:
                cache[key] = self.fitness(subset, scores)
            return cache[key]

        return fitness

    def _tournament(self, parents: List[List[str]], fitness) -> List[str]:
        contenders = random.sample(parents, min(self.tournament_size, len(parents)))
        return max(contenders, key=fitness)

    @staticmethod
    def _crossover(parent1: List[str], parent2: List[str]) -> Tuple[List[str], List[str]]:
        """Prefix crossover that keeps every child a set of m distinct clients."""
        length = len(parent1)
        if length < 2:
            return list(parent1), list(parent2)
        point = random.randint(1, length - 1)

        def child(prefix_parent, fill_parent):
            prefix = prefix_parent[:point]
            fill = [cid for cid in fill_parent if cid not in prefix][: length - point]
            return prefix + fill

        return child(parent1, parent2), child(parent2, parent1)

    def _evolve(self, cids: List[str], num_clients: int, scores: Dict[str, float]) -> List[str]:
        fitness = self._cached_fitness(scores)
        num_parents = max(2, int(self.parent_frac * self.population_size))
        num_children = int(round(self.offspring_frac * self.population_size))

        population = [random.sample(cids, num_clients) for _ in range(self.population_size)]
        for _ in range(self.generations):
            # elitism: keep the best rho_p * P chromosomes as parents
            parents = sorted(population, key=fitness, reverse=True)[:num_parents]

            children: List[List[str]] = []
            while len(children) < num_children:
                parent1 = self._tournament(parents, fitness)
                parent2 = self._tournament(parents, fitness)
                children.extend(self._crossover(parent1, parent2))
            children = children[:num_children]

            # mutation: each gene is replaced with probability 1/m by a client outside the subset
            for child in children:
                for idx in range(len(child)):
                    if random.random() < 1.0 / len(child):
                        outside = [cid for cid in cids if cid not in child]
                        if outside:
                            child[idx] = random.choice(outside)

            population = parents + children
        return max(population, key=fitness)


class FedCSGAStrategy(FedAvg):
    """FedAvg aggregation with FedCSGA genetic-algorithm client selection.

    Every round all available clients report their properties (dataset size and this round's
    resource tier from ``client.tiers``, see ``FedCSGAClient.get_properties``). The server adds each
    client's latest training loss and runs the GA; selected clients train with the tier they
    reported. Training losses returned by ``fit`` refresh the server-side loss table.
    """

    def __init__(self, *, config: dict, out_dir: Optional[str] = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.cfg = config["fedcsga"]
        self.selector = GeneticSelector(self.cfg, ResourceScorer(self.cfg))
        self.loss_init = float(self.cfg.get("loss_init", 20.0))
        self.prev_losses: Dict[str, float] = {}
        self.selection_log = os.path.join(out_dir, "client_selection.csv") if out_dir else None
        if self.selection_log:
            with open(self.selection_log, "w", newline="") as f:
                csv.writer(f).writerow(["round", "fitness", "selection_time", "selected_clients"])

    def __repr__(self) -> str:
        return "FedCSGA"

    def _client_properties(self, clients: Dict[str, ClientProxy], server_round: int) -> Properties:
        ins = GetPropertiesIns({"round": server_round})
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = {cid: executor.submit(proxy.get_properties, ins, None) for cid, proxy in clients.items()}
            props = {cid: dict(fut.result().properties) for cid, fut in futures.items()}
        for cid in props:
            props[cid]["prev_loss"] = self.prev_losses.get(cid, self.loss_init)
        return props

    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager: ClientManager
    ) -> List[Tuple[ClientProxy, FitIns]]:
        base_config: Dict[str, Scalar] = {}
        if self.on_fit_config_fn is not None:
            base_config = self.on_fit_config_fn(server_round)

        sample_size, min_num_clients = self.num_fit_clients(client_manager.num_available())
        client_manager.wait_for(min_num_clients)
        clients = client_manager.all()
        props = self._client_properties(clients, server_round)

        selected, fitness, selection_time = self.selector.select(list(clients), sample_size, props)
        log(INFO, f"FedCSGA round {server_round}: selected {selected} fitness={fitness:.4f} "
                  f"selection_time={selection_time:.3f}s")
        if self.selection_log:
            with open(self.selection_log, "a", newline="") as f:
                csv.writer(f).writerow(
                    [server_round, fitness, selection_time, json.dumps({cid: props[cid] for cid in selected})]
                )

        # each client applies its own tier for this round in fit (BaseClient.apply_tier)
        fit_ins = FitIns(parameters, base_config)
        return [(clients[cid], fit_ins) for cid in selected]

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        for client, fit_res in results:
            if "train_loss" in fit_res.metrics:
                self.prev_losses[client.cid] = float(fit_res.metrics["train_loss"])
        return super().aggregate_fit(server_round, results, failures)
