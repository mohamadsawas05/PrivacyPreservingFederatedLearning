import os
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import flwr as fl
from flwr.common import Context

from opacus import PrivacyEngine


SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


def load_data():
    data = load_breast_cancer()
    X = data.data
    y = data.target  # 0/1

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, y_train, X_test, y_test


def make_loaders(X, y, batch_size=32, shuffle=True):
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    ds = TensorDataset(X_t, y_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


class MLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


def get_model(input_dim: int):
    return MLP(input_dim=input_dim)


def get_params(model: nn.Module):
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_params(model: nn.Module, params):
    state_dict = model.state_dict()
    keys = list(state_dict.keys())
    new_state_dict = {k: torch.tensor(v) for k, v in zip(keys, params)}
    model.load_state_dict(new_state_dict, strict=True)


def train_one_epoch(model, loader, device, optimizer, criterion):
    model.train()
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()


def evaluate(model, loader, device, criterion):
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb)
            loss = criterion(preds, yb)
            loss_sum += loss.item() * xb.size(0)

            pred_labels = (preds >= 0.5).float()
            correct += (pred_labels == yb).sum().item()
            total += xb.size(0)

    return loss_sum / total, correct / total


def split_clients(X_train, y_train, num_clients: int):
    idx = np.arange(len(X_train))
    np.random.shuffle(idx)
    splits = np.array_split(idx, num_clients)

    client_data = []
    for s in splits:
        client_data.append((X_train[s], y_train[s]))
    return client_data


class FlowerClient(fl.client.NumPyClient):
    def __init__(self, Xc, yc, input_dim, device, use_dp, noise_multiplier, max_grad_norm, delta):
        self.device = device
        self.model = get_model(input_dim).to(device)
        self.criterion = nn.BCELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

        self.train_loader = make_loaders(Xc, yc, batch_size=32, shuffle=True)

        self.use_dp = use_dp
        self.delta = delta
        self.privacy_engine = None

        if self.use_dp:
            self.privacy_engine = PrivacyEngine()
            self.model, self.optimizer, self.train_loader = self.privacy_engine.make_private(
                module=self.model,
                optimizer=self.optimizer,
                data_loader=self.train_loader,
                noise_multiplier=noise_multiplier,
                max_grad_norm=max_grad_norm,
            )

    def get_parameters(self, config):
        return get_params(self.model)

    def set_parameters(self, parameters):
        set_params(self.model, parameters)

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        local_epochs = int(config.get("local_epochs", 1))
        for _ in range(local_epochs):
            train_one_epoch(
                self.model, self.train_loader, self.device, self.optimizer, self.criterion
            )

        metrics = {}
        if self.use_dp and self.privacy_engine is not None:
            eps = self.privacy_engine.accountant.get_epsilon(delta=self.delta)
            metrics["epsilon"] = float(eps)

        return self.get_parameters(config), len(self.train_loader.dataset), metrics

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        return 0.0, len(self.train_loader.dataset), {}


def get_evaluate_fn(X_test, y_test, input_dim):
    test_loader = make_loaders(X_test, y_test, batch_size=256, shuffle=False)

    def evaluate_fn(server_round, parameters, config):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = get_model(input_dim).to(device)
        set_params(model, parameters)

        criterion = nn.BCELoss()
        loss, acc = evaluate(model, test_loader, device, criterion)
        return loss, {"accuracy": acc}

    return evaluate_fn


def main():
    NUM_CLIENTS = 5
    NUM_ROUNDS = 15
    LOCAL_EPOCHS = 1

    USE_DP = True
    NOISE_MULTIPLIER = 1.0   # higher = more privacy, lower accuracy
    MAX_GRAD_NORM = 1.0

    X_train, y_train, X_test, y_test = load_data()
    input_dim = X_train.shape[1]
    client_data = split_clients(X_train, y_train, NUM_CLIENTS)

    delta = 1.0 / len(X_train)  # standard choice: 1 / n

    def client_fn(context: Context):
        cid_int = int(context.cid)
        Xc, yc = client_data[cid_int]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return FlowerClient(
            Xc, yc, input_dim, device,
            use_dp=USE_DP,
            noise_multiplier=NOISE_MULTIPLIER,
            max_grad_norm=MAX_GRAD_NORM,
            delta=delta,
        ).to_client()

    def fit_metrics_aggregation_fn(fit_metrics):
        epsilons = [m.get("epsilon") for _, m in fit_metrics if m is not None and "epsilon" in m]
        if len(epsilons) == 0:
            return {}
        return {"epsilon": float(sum(epsilons) / len(epsilons))}

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        evaluate_fn=get_evaluate_fn(X_test, y_test, input_dim),
        on_fit_config_fn=lambda rnd: {"local_epochs": LOCAL_EPOCHS},
        fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,
    )

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

    rounds = []
    accs = []
    losses = []

    if history.metrics_centralized and "accuracy" in history.metrics_centralized:
        for r, a in history.metrics_centralized["accuracy"]:
            rounds.append(r)
            accs.append(a)

    if history.losses_centralized:
        for r, l in history.losses_centralized:
            losses.append(l)

    epsilon_series = {}
    try:
        if hasattr(history, "metrics_distributed_fit") and history.metrics_distributed_fit:
            epsilon_series = dict(history.metrics_distributed_fit.get("epsilon", []))
    except Exception:
        epsilon_series = {}

    os.makedirs("results", exist_ok=True)

    csv_path = "results/federated_dp_metrics.csv" if USE_DP else "results/federated_metrics.csv"
    plot_path = "results/federated_dp_accuracy.png" if USE_DP else "results/federated_accuracy.png"

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "test_accuracy", "test_loss", "epsilon_avg"])
        for i, r in enumerate(rounds):
            loss_val = losses[i] if i < len(losses) else None
            eps_val = epsilon_series.get(r, "")
            writer.writerow([r, accs[i], loss_val, eps_val])

    plt.figure()
    plt.plot(rounds, accs, label="Test Acc (server eval)")
    plt.xlabel("Federated Round")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    print(f"\nSaved metrics to: {csv_path}")
    print(f"Saved plot to: {plot_path}")
    if USE_DP:
        print(f"DP enabled: noise={NOISE_MULTIPLIER}, max_grad_norm={MAX_GRAD_NORM}, delta={delta:.5f}")


if __name__ == "__main__":
    main()
