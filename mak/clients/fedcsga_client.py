from torch.utils.data import DataLoader

from mak.clients.base_client import BaseClient
from mak.utils.general import get_loss
from mak.utils.helper import get_optimizer


class FedCSGAClient(BaseClient):
    """
    Flwr client implementation for FedCSGA with per-round system heterogeneity.
    based on: FedCSGA (Journal of Systems Architecture, 2026, 103813)
    https://github.com/nclabteam/FedCSGA

    Every round the client is assigned one of the resource tiers in ``client.tiers`` at random
    (``BaseClient.get_tier``) and reports it through ``get_properties``; ``fit`` trains with that
    tier's epochs / batch size / lr and returns the average training loss used for selection.
    Without ``client.tiers`` every client reports the fixed client settings with tau = 1.
    """

    def __init__(
        self, client_id, model, trainset, valset, config_sim, device, save_dir
    ):
        super().__init__(
            client_id, model, trainset, valset, config_sim, device, save_dir
        )

    def __repr__(self) -> str:
        return " FedCSGA Client"

    def get_properties(self, config):
        tier = self.get_tier(config.get("round", 0))
        if tier is None:
            client_cfg = self.config_sim["client"]
            tier = {"epochs": client_cfg["epochs"], "batch_size": client_cfg["batch_size"],
                    "lr": client_cfg["lr"], "tau": 1.0}
        return {
            "dataset_size": len(self.trainset),
            "epochs": int(tier["epochs"]),
            "batch_size": int(tier["batch_size"]),
            "lr": float(tier["lr"]),
            "tau": float(tier["tau"]),
        }

    def fit(self, parameters, config):
        config = self.apply_tier(config)
        self.set_parameters(parameters)
        trainloader = DataLoader(self.trainset, batch_size=int(config["batch_size"]), shuffle=True)
        optimizer = get_optimizer(model=self.model, client_config=config)
        train_loss = self.train(
            net=self.model,
            trainloader=trainloader,
            optim=optimizer,
            epochs=int(config["epochs"]),
            device=self.device,
            config=config,
        )
        return self.get_parameters({}), len(trainloader.dataset), {"train_loss": train_loss}

    def train(self, net, trainloader, optim, epochs, device: str, config: dict):
        """Train the network and return the average per-sample training loss."""
        criterion = get_loss(loss=config["loss"])
        net.train()
        total_loss, total_samples = 0.0, 0
        for _ in range(epochs):
            for batch in trainloader:
                keys = list(batch.keys())
                x_label, y_label = keys[0], keys[1]
                images, labels = batch[x_label].to(device), batch[y_label].to(device)
                # Skip batches that have only one sample (BatchNorm can't handle these)
                if images.size(0) == 1:
                    continue
                optim.zero_grad()
                loss = criterion(net(images), labels)
                loss.backward()
                optim.step()
                total_loss += loss.item() * labels.size(0)
                total_samples += labels.size(0)
        return total_loss / max(total_samples, 1)
