# Privacy-Preserving Federated Learning with Differential Privacy

**How much accuracy do you give up when you add differential privacy to federated learning, and does the answer depend on the data?**

My BEng Systems Engineering final year project at City, St George's, University of London (EG3000 Individual Project, 2025/26, supervised by Professor M. Rajarajan). I built a federated learning pipeline in **Flower**, added client-side differential privacy with **Opacus** (DP-SGD), and ran **15 experiments across 3 clinical datasets** to measure the privacy-utility trade-off.

**[Final report](docs/FinalReport.pdf)** · [Viva slides](docs/VivaSlides.pdf) · [Poster](docs/Poster.pdf) · [Literature review](docs/LiteratureReview.pdf) · [Project outline](docs/ProjectOutline.pdf)

---

## Why this matters

Federated learning lets several organisations train one model without sharing raw data: each one trains locally and only sends model updates. But those updates can still leak information. Gradients can be used to rebuild training samples (Zhu et al., 2019) and to tell whether a person was in the training set (Shokri et al., 2017; Nasr et al., 2019).

Differential privacy fixes this with maths: clip each sample's gradient, add calibrated Gaussian noise, and track the privacy budget **ε**. The cost is accuracy. This project measures that cost and asks whether it is the same for every dataset. (It isn't.)

The idea started from a finance example in my [project outline](docs/ProjectOutline.pdf): competing trading firms that want a better shared model without revealing their data or strategies. The experiments use public clinical datasets, where the privacy stakes are just as clear.

## How it works

```mermaid
flowchart LR
    subgraph Clients["5 simulated hospitals (IID split)"]
        C1["Client 1<br/>local data"] --> D1["DP-SGD<br/>clip C=1.0 + Gaussian noise σ"]
        C2["Client 2<br/>local data"] --> D2["DP-SGD"]
        C5["Client 5<br/>local data"] --> D5["DP-SGD"]
    end
    D1 -- noisy update + ε --> S["Server<br/>FedAvg"]
    D2 -- noisy update + ε --> S
    D5 -- noisy update + ε --> S
    S -- global model --> C1
    S -- global model --> C2
    S -- global model --> C5
    S --> E["Evaluate on held-out test set<br/>every round"]
```

Each round, the server sends the global model to all 5 clients. Each client trains for one local epoch, with Opacus clipping every per-sample gradient to C = 1.0 and adding Gaussian noise of scale σ × C. The server averages the updates (FedAvg), averages the clients' ε values, and scores the new model on the test set. This repeats for 30 rounds.

## Results

Final test accuracy after 30 rounds (5 clients). ε is the per-round privacy budget from Opacus's RDP accountant, with δ = 1/n.

| Configuration | Breast Cancer | Pima Diabetes | Heart Disease |
|---|---|---|---|
| Centralised baseline | 95.6% | 76.0% | 83.3% |
| Federated (no DP) | 96.5% | 70.8% | 83.3% |
| Federated + DP, σ = 0.5 | 93.9% (ε 8.59) | 64.9% (ε 8.61) | 68.3% (ε 7.97) |
| Federated + DP, σ = 1.0 | 90.4% (ε 2.49) | 64.9% (ε 2.32) | 53.3% (ε 2.54) |
| Federated + DP, σ = 2.0 | 75.4% (ε 0.81) | 66.9% (ε 0.73) | 81.7% (ε 0.87) |

Higher σ means more noise, a smaller ε and stronger privacy. Full per-round numbers for every run are in [`results/`](results).

### What I found

**1. Federation on its own costs very little.** Without DP, the federated model stayed within 5.2 points of centralised training on all three datasets. It matched centralised training on Heart Disease and slightly beat it on Breast Cancer.

**2. Breast Cancer shows the classic trade-off.** Accuracy falls steadily as noise rises: 93.9% → 90.4% → 75.4% as ε goes from 8.59 to 0.81. Noise also slows learning. At σ = 2.0 the model was still improving at round 30.

**3. Pima Diabetes hits a floor.** Every DP run ended between 64.9% and 66.9%, whatever the noise level. With only 8 features and heavy class overlap, any noise wipes out the fine detail the model needs. On data like this, the real decision is whether to use DP at all, not which σ to pick.

**4. On Heart Disease, the most noise did best.** σ = 2.0 reached 81.7%, well ahead of σ = 0.5 (68.3%) and σ = 1.0 (53.3%). Each client holds only about 47 training records, so light noise lets the model memorise them. I explain this as DP noise acting as a regulariser, in line with Dwork et al. (2015) and Park et al. (2023). This is a single-seed result on a 60-patient test set, so it needs multi-seed runs to confirm (see Limitations).

<table>
<tr>
<td><img src="results/breast_cancer/comparison_c5.png" alt="Breast Cancer trade-off"></td>
<td><img src="results/pima_diabetes/comparison_c5.png" alt="Pima Diabetes trade-off"></td>
<td><img src="results/heart_disease/comparison_c5.png" alt="Heart Disease trade-off"></td>
</tr>
<tr>
<td align="center">Breast Cancer: steady decline</td>
<td align="center">Pima Diabetes: performance floor</td>
<td align="center">Heart Disease: noise as regulariser</td>
</tr>
</table>

**Takeaway:** the right privacy setting depends on the data. The same σ gave three very different outcomes, so DP noise has to be calibrated per dataset, not set once and reused.

## Setup

| | Breast Cancer Wisconsin | Pima Indians Diabetes | Heart Disease Cleveland |
|---|---|---|---|
| Records | 569 | 768 | 303 (297 after dropping rows with missing values) |
| Features | 30 | 8 | 13 |
| Training records per client | ~91 | ~123 | ~47 |
| Source | scikit-learn | `data/diabetes.csv` | UCI repository (`ucimlrepo`) |
| Preprocessing | none | zeros in 5 columns median-imputed | target turned binary (disease / no disease) |

All datasets use an 80/20 stratified split (seed 42) and z-score scaling fitted on the training set.

| Setting | Value |
|---|---|
| Model | MLP: input → 64 → 32 → 1, ReLU, sigmoid output |
| Training | Binary cross-entropy, Adam (lr 0.001), batch size 32 |
| Federated learning | Flower simulation, 5 IID clients, FedAvg, 1 local epoch, 30 rounds |
| Differential privacy | Opacus DP-SGD on each client, clipping norm C = 1.0, σ ∈ {0.5, 1.0, 2.0}, δ = 1/n, RDP accountant |
| Baseline | Same MLP trained centrally for 30 epochs |

The model is deliberately simple, so any difference comes from federation and privacy rather than from the architecture.

## Run it

Tested with Python 3.13.

```bash
git clone https://github.com/mohamadsawas05-cell/PrivacyPreservingFederatedLearning.git
cd PrivacyPreservingFederatedLearning
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_experiments.py
```

This runs all 15 experiments in a few minutes on a laptop CPU and writes CSVs and plots to `results/<dataset>/`. Breast Cancer comes with scikit-learn, Pima is included in `data/`, and Heart Disease downloads automatically from the UCI repository. You can change the datasets, noise levels, client counts and rounds at the top of `run_experiments.py`.

## Repository layout

```
├── run_experiments.py       Main script: baseline, FL and FL + DP for all three datasets
├── requirements.txt         Pinned library versions
├── data/
│   └── diabetes.csv         Pima Indians Diabetes dataset
├── results/
│   ├── breast_cancer/       Per-round metrics, plots and summary table for each run
│   ├── pima_diabetes/
│   ├── heart_disease/
│   └── pilot_breast_cancer_15_rounds/   First pilot runs (15 rounds), which showed
│                                        DP runs needed longer, so I moved to 30 rounds
├── prototype/               Early single-dataset Flower + Opacus scripts used for the pilot
└── docs/                    Report, viva slides, poster, literature review, outline
```

## Implementation notes

The client and server follow the official Flower and Opacus examples. The changes I made for this project:

- **DP inside the Flower client.** Each client wraps its model, optimiser and data loader with Opacus `make_private()` before training, and returns its ε with the update.
- **Privacy budget on the server.** A custom `fit_metrics_aggregation_fn` averages ε across the 5 clients each round, so every run logs one privacy figure per round.
- **Parameter exchange.** Opacus wraps the model in a `GradSampleModule`, which changes the state-dict keys Flower uses to send weights. Exchanging parameters by position through `get_params` / `set_params` keeps the wrapped and unwrapped models in sync.
- **One runner for everything.** `run_experiments.py` loads each dataset, sweeps every configuration, and writes the CSVs, convergence plots, comparison chart and summary table.

## Limitations

- **ε is per round, not cumulative.** Flower creates a fresh client, and so a fresh `PrivacyEngine`, every round, so the accountant only sees one round at a time. A persistent accountant would give the total budget over all 30 rounds.
- **Single seed, small test sets.** Every result comes from one run. The Heart Disease test set has 60 patients, so one patient moves accuracy by 1.7 points.
- **Federated runs are not bit-for-bit repeatable.** The baselines reproduce exactly, but client training happens in Flower's worker processes, which the script does not seed. In a clean re-run (December 2026), Breast Cancer and Pima kept the same overall pattern, but single DP results moved by up to about 4 points (for example, Breast Cancer at σ = 1.0 came out at 94.7% instead of 90.4%). The numbers in `results/` are from the original run used in the report.
- **IID clients.** Real hospitals hold different patient populations (non-IID), which would make the accuracy cost worse.
- **Accuracy only.** Clinical use would also need precision, recall, F1 and AUC.

**Next steps:** seed each client for exact reproducibility, repeat every configuration over several seeds, track cumulative ε, test non-IID splits (FedProx, SCAFFOLD) and try adaptive noise.

## Documents

| Document | What it is |
|---|---|
| [Final report](docs/FinalReport.pdf) | Full dissertation (30 pages): method, results, discussion, appendices with all convergence plots and formal DP definitions |
| [Viva slides](docs/VivaSlides.pdf) | 7-slide summary presented at the viva |
| [Poster](docs/Poster.pdf) | January progress poster |
| [Literature review](docs/LiteratureReview.pdf) | Review of privacy attacks, DP, FL and cryptographic approaches |
| [Project outline](docs/ProjectOutline.pdf) | Original proposal, aims and plan |

## Built with

[PyTorch](https://pytorch.org) · [Flower](https://flower.ai) · [Opacus](https://opacus.ai) · [scikit-learn](https://scikit-learn.org) · pandas · Matplotlib

Thanks to Professor M. Rajarajan for supervising the project.
