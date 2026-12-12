# run_experiments.py
# EG3000 Individual Project - Mohamad Sawas
# Supervisor: Prof. M. Rajarajan
#
# Runs three experiment types:
#   1. Centralised baseline (standard training, no FL or DP)
#   2. Federated Learning only (FedAvg via Flower)
#   3. FL + Differential Privacy (Opacus) at different noise levels
#
# Tested on three healthcare datasets - see DATA REQUIREMENTS below.
#
# ---------------------------------------------------------------
# DATA REQUIREMENTS
# ---------------------------------------------------------------
# Dataset 1: Breast Cancer Wisconsin
#   - Built into sklearn, no download needed.
#
# Dataset 2: Pima Indians Diabetes
#   - Download from: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
#   - Save the file as: data/diabetes.csv
#   - Expected columns: Pregnancies, Glucose, BloodPressure, SkinThickness,
#                       Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome
#
# Dataset 3: Heart Disease Cleveland
#   - Option A (preferred): Download from https://www.kaggle.com/datasets/cherngs/heart-disease-cleveland-uci
#                           Save as: data/heart_disease_cleveland.csv
#   - Option B: Install ucimlrepo (pip install ucimlrepo) and it downloads automatically.
#   - Expected columns: age, sex, cp, trestbps, chol, fbs, restecg,
#                       thalach, exang, oldpeak, slope, ca, thal, target
#
# The data/ folder should sit in the same directory as this script.
# ---------------------------------------------------------------

import os
import csv
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_breast_cancer

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import flwr as fl
from flwr.common import Context

from opacus import PrivacyEngine


# --- settings ---
# change these to control what gets run

DATASETS = ["breast_cancer", "pima_diabetes", "heart_disease"]

PIMA_CSV_PATH = "data/diabetes.csv"
HEART_CSV_PATH = "data/heart_disease_cleveland.csv"

NUM_CLIENTS_LIST = [5]
NUM_ROUNDS = 30
LOCAL_EPOCHS = 1

NOISE_MULTIPLIERS = [0.0, 0.5, 1.0, 2.0]
MAX_GRAD_NORM = 1.0

BASELINE_EPOCHS = 30
BASELINE_LR = 1e-3
BASELINE_BATCH_SIZE = 32

SEED = 42
RESULTS_DIR = "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# reproducibility
def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --- dataset loaders ---

def load_breast_cancer_data():
    data = load_breast_cancer()
    X, y = data.data, data.target
    return X, y, data.feature_names.tolist(), "Breast Cancer Wisconsin"


def load_pima_diabetes_data():
    if not os.path.exists(PIMA_CSV_PATH):
        print(f"\n[ERROR] Pima Diabetes CSV not found at: {PIMA_CSV_PATH}")
        print("Download it from Kaggle:")
        print("  https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database")
        print(f"Then place it at: {PIMA_CSV_PATH}")
        print("Expected columns: Pregnancies, Glucose, BloodPressure, SkinThickness,")
        print("                  Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome")
        sys.exit(1)

    df = pd.read_csv(PIMA_CSV_PATH)

    if "Outcome" in df.columns:
        target_col = "Outcome"
    elif "outcome" in df.columns:
        target_col = "outcome"
    elif "class" in df.columns:
        target_col = "class"
    else:
        target_col = df.columns[-1]

    y = df[target_col].values.astype(int)
    X = df.drop(columns=[target_col]).values.astype(float)
    feature_names = [c for c in df.columns if c != target_col]

    # some columns use 0 as a placeholder for missing values, replace with median
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col_name in zero_cols:
        if col_name in feature_names:
            col_idx = feature_names.index(col_name)
            col_data = X[:, col_idx]
            col_data[col_data == 0] = np.nan
            col_data[np.isnan(col_data)] = np.nanmedian(col_data)
            X[:, col_idx] = col_data

    return X, y, feature_names, "Pima Indians Diabetes"


def load_heart_disease_data():
    if os.path.exists(HEART_CSV_PATH):
        df = pd.read_csv(HEART_CSV_PATH)

        target_candidates = ["target", "num", "condition", "goal", "class"]
        target_col = None
        for tc in target_candidates:
            if tc in df.columns:
                target_col = tc
                break
        if target_col is None:
            target_col = df.columns[-1]

        y = df[target_col].values.astype(int)
        y = (y > 0).astype(int)
        X = df.drop(columns=[target_col]).values.astype(float)
        feature_names = [c for c in df.columns if c != target_col]

        mask = ~np.isnan(X).any(axis=1)
        X, y = X[mask], y[mask]

        return X, y, feature_names, "Heart Disease Cleveland"

    try:
        from ucimlrepo import fetch_ucirepo
        heart_disease = fetch_ucirepo(id=45)
        X_df = heart_disease.data.features
        y_df = heart_disease.data.targets

        X = X_df.values.astype(float)
        y = y_df.values.flatten().astype(int)
        y = (y > 0).astype(int)
        feature_names = X_df.columns.tolist()

        mask = ~np.isnan(X).any(axis=1)
        X, y = X[mask], y[mask]

        return X, y, feature_names, "Heart Disease Cleveland"

    except ImportError:
        pass

    print(f"\n[ERROR] Heart Disease dataset not found.")
    print("Option A: Download CSV from Kaggle and save at:", HEART_CSV_PATH)
    print("  https://www.kaggle.com/datasets/cherngs/heart-disease-cleveland-uci")
    print("Option B: pip install ucimlrepo  (downloads automatically)")
    sys.exit(1)


def load_dataset(name):
    loaders = {
        "breast_cancer": load_breast_cancer_data,
        "pima_diabetes": load_pima_diabetes_data,
        "heart_disease": load_heart_disease_data,
    }
    if name not in loaders:
        raise ValueError(f"Unknown dataset: {name}. Choose from: {list(loaders.keys())}")
    return loaders[name]()


def preprocess_and_split(X, y, test_size=0.2):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, y_train, X_test, y_test


# --- model ---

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
    return MLP(input_dim=input_dim).to(DEVICE)


def get_params(model: nn.Module):
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_params(model: nn.Module, params):
    state_dict = model.state_dict()
    keys = list(state_dict.keys())
    new_state_dict = {k: torch.tensor(v) for k, v in zip(keys, params)}
    model.load_state_dict(new_state_dict, strict=True)


# --- data utilities ---

def make_loader(X, y, batch_size=32, shuffle=True):
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    ds = TensorDataset(X_t, y_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def split_clients(X_train, y_train, num_clients: int):
    idx = np.arange(len(X_train))
    np.random.shuffle(idx)
    splits = np.array_split(idx, num_clients)
    return [(X_train[s], y_train[s]) for s in splits]


# --- training helpers ---

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * xb.size(0)
        pred_labels = (preds >= 0.5).float()
        total_correct += (pred_labels == yb).sum().item()
        total_samples += xb.size(0)

    return total_loss / total_samples, total_correct / total_samples


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            preds = model(xb)
            loss = criterion(preds, yb)
            total_loss += loss.item() * xb.size(0)
            pred_labels = (preds >= 0.5).float()
            total_correct += (pred_labels == yb).sum().item()
            total_samples += xb.size(0)

    return total_loss / total_samples, total_correct / total_samples


# --- experiment 1: centralised baseline ---

def run_baseline(dataset_name, X_train, y_train, X_test, y_test, input_dim, output_dir):
    print(f"\n{'='*60}")
    print(f"  BASELINE (Centralised) - {dataset_name}")
    print(f"{'='*60}")

    set_seed()
    model = get_model(input_dim)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=BASELINE_LR)

    train_loader = make_loader(X_train, y_train, batch_size=BASELINE_BATCH_SIZE)
    test_loader = make_loader(X_test, y_test, batch_size=256, shuffle=False)

    results = []
    for epoch in range(1, BASELINE_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        test_loss, test_acc = evaluate(model, test_loader, criterion)
        results.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
        })
        print(f"  Epoch {epoch:3d}/{BASELINE_EPOCHS}  |  "
              f"Train Acc: {train_acc:.4f}  Test Acc: {test_acc:.4f}  "
              f"Train Loss: {train_loss:.4f}  Test Loss: {test_loss:.4f}")

    csv_path = os.path.join(output_dir, "baseline_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_acc", "test_loss", "test_acc"])
        writer.writeheader()
        writer.writerows(results)

    epochs = [r["epoch"] for r in results]
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [r["train_acc"] for r in results], label="Train Acc", linewidth=2)
    plt.plot(epochs, [r["test_acc"] for r in results], label="Test Acc", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Baseline (Centralised) - {dataset_name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "baseline_accuracy.png"), dpi=150)
    plt.close()

    final_acc = results[-1]["test_acc"]
    print(f"\n  Final baseline test accuracy: {final_acc:.4f}")
    print(f"  Saved to: {csv_path}")
    return final_acc


# --- experiment 2 & 3: federated learning (with and without DP) ---

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, Xc, yc, input_dim, use_dp, noise_multiplier, max_grad_norm, delta):
        self.model = get_model(input_dim)
        self.criterion = nn.BCELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.train_loader = make_loader(Xc, yc, batch_size=32, shuffle=True)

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
            train_one_epoch(self.model, self.train_loader, self.optimizer, self.criterion)

        metrics = {}
        if self.use_dp and self.privacy_engine is not None:
            eps = self.privacy_engine.accountant.get_epsilon(delta=self.delta)
            metrics["epsilon"] = float(eps)

        return self.get_parameters(config), len(self.train_loader.dataset), metrics

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        return 0.0, len(self.train_loader.dataset), {}


def get_evaluate_fn(X_test, y_test, input_dim):
    test_loader = make_loader(X_test, y_test, batch_size=256, shuffle=False)

    def evaluate_fn(server_round, parameters, config):
        model = get_model(input_dim)
        set_params(model, parameters)
        criterion = nn.BCELoss()
        loss, acc = evaluate(model, test_loader, criterion)
        return loss, {"accuracy": acc}

    return evaluate_fn


def run_federated(dataset_name, X_train, y_train, X_test, y_test, input_dim,
                  num_clients, num_rounds, noise_multiplier, output_dir):
    use_dp = noise_multiplier > 0.0
    label = f"FL+DP(noise={noise_multiplier})" if use_dp else "FL (no DP)"

    print(f"\n{'='*60}")
    print(f"  {label} - {dataset_name}")
    print(f"  Clients: {num_clients} | Rounds: {num_rounds}")
    print(f"{'='*60}")

    set_seed()
    client_data = split_clients(X_train, y_train, num_clients)
    delta = 1.0 / len(X_train)

    def client_fn(context: Context):
        cid_int = int(context.node_config.get("partition-id", 0))
        Xc, yc = client_data[cid_int]
        return FlowerClient(
            Xc, yc, input_dim,
            use_dp=use_dp,
            noise_multiplier=noise_multiplier,
            max_grad_norm=MAX_GRAD_NORM,
            delta=delta,
        ).to_client()

    def fit_metrics_aggregation_fn(fit_metrics):
        epsilons = [m.get("epsilon") for _, m in fit_metrics if m and "epsilon" in m]
        if not epsilons:
            return {}
        return {"epsilon": float(sum(epsilons) / len(epsilons))}

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=num_clients,
        min_available_clients=num_clients,
        evaluate_fn=get_evaluate_fn(X_test, y_test, input_dim),
        on_fit_config_fn=lambda rnd: {"local_epochs": LOCAL_EPOCHS},
        fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,
    )

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )

    rounds, accs, losses = [], [], []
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

    if use_dp:
        nm_str = f"nm{noise_multiplier}".replace(".", "p")
        tag = f"federated_dp_{nm_str}_c{num_clients}"
    else:
        tag = f"federated_c{num_clients}"

    csv_path = os.path.join(output_dir, f"{tag}_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["round", "test_accuracy", "test_loss"]
        if use_dp:
            header.append("epsilon_avg")
        writer.writerow(header)
        for i, r in enumerate(rounds):
            loss_val = losses[i] if i < len(losses) else ""
            row = [r, accs[i], loss_val]
            if use_dp:
                row.append(epsilon_series.get(r, ""))
            writer.writerow(row)

    plt.figure(figsize=(8, 5))
    plt.plot(rounds, accs, label="Test Acc (server eval)", linewidth=2)
    plt.xlabel("Federated Round")
    plt.ylabel("Accuracy")
    plt.title(f"{label} - {dataset_name} ({num_clients} clients)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{tag}_accuracy.png"), dpi=150)
    plt.close()

    final_acc = accs[-1] if accs else 0.0
    print(f"\n  Final test accuracy: {final_acc:.4f}")
    print(f"  Saved to: {csv_path}")

    return {
        "label": label,
        "num_clients": num_clients,
        "noise_multiplier": noise_multiplier,
        "final_accuracy": final_acc,
        "rounds": rounds,
        "accuracies": accs,
    }


# --- comparison plots and summary ---

def plot_comparison(all_results, baseline_acc, dataset_name, num_clients, output_dir):
    plt.figure(figsize=(10, 6))

    for res in all_results:
        if res["num_clients"] == num_clients:
            plt.plot(res["rounds"], res["accuracies"], label=res["label"], linewidth=2)

    if all_results:
        plt.axhline(y=baseline_acc, color="black", linestyle="--",
                    linewidth=1.5, label=f"Centralised baseline: {baseline_acc:.3f}")

    plt.xlabel("Federated Round", fontsize=12)
    plt.ylabel("Test Accuracy", fontsize=12)
    plt.title(f"Privacy-Utility Trade-off - {dataset_name} ({num_clients} clients)", fontsize=13)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"comparison_c{num_clients}.png"), dpi=150)
    plt.close()
    print(f"  Saved comparison plot: comparison_c{num_clients}.png")


def save_summary_table(all_results, baseline_acc, dataset_name, output_dir):
    csv_path = os.path.join(output_dir, "summary_table.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "experiment", "num_clients", "noise_multiplier",
                         "final_test_accuracy", "accuracy_drop_vs_baseline"])
        writer.writerow([dataset_name, "Centralised Baseline", "-", "-",
                         f"{baseline_acc:.4f}", "0.0000"])
        for res in all_results:
            drop = baseline_acc - res["final_accuracy"]
            writer.writerow([
                dataset_name,
                res["label"],
                res["num_clients"],
                res["noise_multiplier"],
                f"{res['final_accuracy']:.4f}",
                f"{drop:.4f}",
            ])
    print(f"  Saved summary table: {csv_path}")


# --- main ---

def run_all_experiments_for_dataset(dataset_key):
    X, y, feature_names, display_name = load_dataset(dataset_key)
    X_train, y_train, X_test, y_test = preprocess_and_split(X, y)
    input_dim = X_train.shape[1]

    print(f"\n{'#'*60}")
    print(f"#  DATASET: {display_name}")
    print(f"#  Samples: {len(X)} (train: {len(X_train)}, test: {len(X_test)})")
    print(f"#  Features: {input_dim}")
    print(f"#  Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"{'#'*60}")

    output_dir = os.path.join(RESULTS_DIR, dataset_key)
    os.makedirs(output_dir, exist_ok=True)

    baseline_acc = run_baseline(display_name, X_train, y_train, X_test, y_test,
                                input_dim, output_dir)

    all_results = []
    for num_clients in NUM_CLIENTS_LIST:
        for nm in NOISE_MULTIPLIERS:
            result = run_federated(
                display_name, X_train, y_train, X_test, y_test, input_dim,
                num_clients=num_clients,
                num_rounds=NUM_ROUNDS,
                noise_multiplier=nm,
                output_dir=output_dir,
            )
            all_results.append(result)

    for num_clients in NUM_CLIENTS_LIST:
        plot_comparison(all_results, baseline_acc, display_name, num_clients, output_dir)

    save_summary_table(all_results, baseline_acc, display_name, output_dir)

    return baseline_acc, all_results


def main():
    start_time = time.time()

    print("\n" + "=" * 60)
    print("  PRIVACY-PRESERVING FEDERATED LEARNING EXPERIMENTS")
    print("  EG3000 Individual Project - Mohamad Sawas")
    print("=" * 60)
    print(f"\n  Device: {DEVICE}")
    print(f"  Datasets: {DATASETS}")
    print(f"  Client counts: {NUM_CLIENTS_LIST}")
    print(f"  Noise multipliers: {NOISE_MULTIPLIERS}")
    print(f"  FL rounds: {NUM_ROUNDS}")
    print(f"  Baseline epochs: {BASELINE_EPOCHS}")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_dataset_results = {}
    for ds in DATASETS:
        baseline_acc, results = run_all_experiments_for_dataset(ds)
        all_dataset_results[ds] = {"baseline": baseline_acc, "results": results}

    elapsed = time.time() - start_time
    print(f"\n\n{'='*60}")
    print(f"  ALL EXPERIMENTS DONE - {elapsed:.1f}s total")
    print(f"{'='*60}")

    for ds, data in all_dataset_results.items():
        print(f"\n  {ds}:")
        print(f"    Baseline: {data['baseline']:.4f}")
        for r in data["results"]:
            print(f"    {r['label']} (c={r['num_clients']}): {r['final_accuracy']:.4f}")

    print(f"\n  Results saved to: {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
