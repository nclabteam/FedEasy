import os
import random

import flwr as fl
from torch.utils.data import DataLoader

from mak.utils.general import set_params, test, get_loss
from mak.utils.helper import get_optimizer


class BaseClient(fl.client.NumPyClient):
    """flwr base client implementaion"""

    def __init__(
        self,
        client_id,
        model,
        trainset,
        valset,
        config_sim,
        device,
        save_dir,
    ):
        self.client_id = client_id
        self.config_sim = config_sim
        self.trainset = trainset
        self.valset = valset
        self.model = model
        self.device = device
        self.train_batch_size = self.config_sim["client"]["batch_size"]
        self.test_batch_size = config_sim["client"]["test_batch_size"]
        self.model.to(self.device)
        self.save_dir = os.path.join(save_dir, "clients")

    def __repr__(self) -> str:
        return " Flwr base client"

    def get_tier(self, server_round):
        """Resource tier of this client in ``server_round``, or None when ``client.tiers`` is not set.

        System heterogeneity: every round each client is randomly assigned one tier from
        ``client.tiers``. The draw is deterministic per (seed, round, client), so ``get_properties``
        and ``fit`` agree on it and every strategy sees the same tiers for a given seed.
        """
        tiers = self.config_sim["client"].get("tiers")
        if not tiers:
            return None
        seed = self.config_sim["common"]["seed"]
        return random.Random(f"{seed}-{server_round}-{self.client_id}").choice(tiers)

    def apply_tier(self, config):
        """Override epochs / batch_size / lr of the fit config with this round's tier (if tiers are set)."""
        tier = self.get_tier(config.get("round", 0))
        if tier is None:
            return config
        return {
            **config,
            "epochs": int(tier["epochs"]),
            "batch_size": int(tier["batch_size"]),
            "lr": float(tier["lr"]),
        }

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        set_params(self.model, parameters)

    def fit(self, parameters, config):
        config = self.apply_tier(config)
        self.set_parameters(parameters)

        batch, epochs, learning_rate = (
            config["batch_size"],
            config["epochs"],
            config["lr"],
        )
        

        trainloader = DataLoader(self.trainset, batch_size=batch, shuffle=True)
        optimizer = get_optimizer(model=self.model, client_config=config)
        self.train(
            net=self.model,
            trainloader=trainloader,
            optim=optimizer,
            epochs=epochs,
            device=self.device,
            config=config,
        )

        return self.get_parameters({}), len(trainloader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        valloader = DataLoader(self.valset, batch_size=self.test_batch_size)
        loss, accuracy = self.test(self.model, valloader, config=config,device=self.device)
        return float(loss), len(valloader.dataset), {"accuracy": float(accuracy)}

    def train(self, net, trainloader, optim, epochs, device: str, config: dict):
        """Train the network on the training set."""
        criterion = get_loss(loss=config["loss"])
        net.train()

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

    def test(self, net, testloader, config: dict, device: str):
        return test(net=net, testloader=testloader, loss=config["loss"], device=device)
