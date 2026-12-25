# Federated Learning Management: Influence of Design Choices on Model Performance

Team project for the Federated Learning Management course at **Friedrich-Alexander-Universität Erlangen-Nürnberg (FAU)**, supervised by Prof. Kristina Müller.

Authors: Prem Prakash Singh, Siddhant Chindhe, Pratiksha Katap

The project trains the same small neural network on the Adult Census Income data in two ways: centrally on all data, and federated across 6 simulated clients (Flower) with non-IID data. The federated runs vary how many clients train in each round.

---

## Files

```
FLM/
├── experiment_non-iid_pytorch.ipynb   # federated runs (Flower simulation, 6 clients, 15 rounds)
├── experiment_pytorch.ipynb           # centralised baseline (30 epochs)
├── common_fun.py                      # preprocessing and plotting helpers
├── output_agg_stra_iid_accuracy.png   # accuracy per round, IID run
├── output_agg_stra_iid_loss.png       # loss per round, IID run
├── requirements.txt
└── LICENSE                            # GPL-3.0
```

---

## Data

**Adult Census Income** (`scikit-learn/adult-census-income` on Hugging Face, loaded with `flwr_datasets`). Task: predict whether income is above $50K.

* Rows with missing values (`?`) are dropped: 32,561 → 30,162 rows.
* `workclass` and `occupation` are one-hot encoded. `race`, `sex`, `relationship`, `marital_status`, `education`, `native_country` and `fnlwgt` are dropped. This leaves 24 input features. Numeric features are not scaled.
* **Federated split:** `DirichletPartitioner` on `income` with alpha = 1 gives 6 clients with 8,265 / 10,049 / 6,682 / 1,977 / 320 / 5,268 rows (before dropping missing values). The share of >50K per client ranges from 1.4 % to 62.1 %. Each client keeps 10 % as test data; the global test set is the union of these (3,020 rows).
* **Centralised split:** one stratified 80/20 split (24,129 train / 6,033 test rows).

## Model

MLP in PyTorch: 24 → 128 → ReLU → Dropout(0.2) → 64 → ReLU → 1. Loss `BCEWithLogitsLoss` with a positive-class weight (negatives / positives, 3.02 in the federated set-up), Adam with learning rate 0.001, batch size 32. In the federated runs each client trains 8 local epochs per round, for 15 rounds.

## Federated set-ups

All three runs use Flower's `FedProx` **server** strategy with `proximal_mu = 1`. That strategy only sends mu to the clients; the client `fit` method in the notebook does not add the proximal term to its loss. So all three runs are, in effect, **FedAvg** (sample-weighted averaging of client weights).

All rounds are **synchronous**: the server waits for every sampled client before averaging. The runs differ only in how many of the 6 clients train per round:

| Name in notebook | Clients training per round | Setting |
|---|---|---|
| `FedProx` | 6 of 6 | `min_fit_clients=6` |
| `FedAsync_2` | 2 of 6 | `fraction_fit=0.33`, `min_fit_clients=2` |
| `FedAsync_4` | 4 of 6 | `fraction_fit=0.66`, `min_fit_clients=4` |

Despite the names, the `FedAsync_*` runs are not asynchronous training; they are synchronous rounds with partial client participation.

---

## Results

Federated numbers are from the saved outputs of `experiment_non-iid_pytorch.ipynb` (non-IID split, global test set of 3,020 rows). The centralised numbers are from `experiment_pytorch.ipynb`, re-run on CPU (its own test set of 6,033 rows). Always predicting "≤50K" scores 75.1 % on both test sets.

| Model | Accuracy | Precision | Recall | Accuracy range |
|---|---|---|---|---|
| Majority class (always ≤50K) | 75.1 % | – | 0.00 | – |
| Untrained model (round 0) | 74.4 % | 0.09 | 0.00 | – |
| `FedProx` label, 6/6 clients (round 15) | 79.9 % | 0.60 | 0.60 | 78.9–80.4 % (rounds 5–15) |
| `FedAsync_2`, 2/6 clients (round 15) | 71.0 % | 0.46 | 0.85 | 67.0–80.5 % (rounds 5–15) |
| `FedAsync_4`, 4/6 clients (round 15) | 82.0 % | 0.73 | 0.44 | 69.4–82.2 % (rounds 5–15) |
| Centralised (epoch 30) | 77.0 % | 0.53 | 0.73 | 70.3–78.9 % (epochs 10–30) |

What the saved runs show:

* With all 6 clients per round, accuracy is steady from round 5 on (78.9–80.4 %), about 4–5 points above the majority-class level.
* With 2 or 4 clients per round, results swing from round to round depending on which clients were sampled. Recall ranges from 0.12 to 0.88 (2 clients) and 0.22 to 0.86 (4 clients) over rounds 5–15. The round-15 values are single points on these curves, so the 82.0 % of `FedAsync_4` is not a stable result.
* The centralised model also moves between epochs (70.3–78.9 % accuracy over epochs 10–30). Its recall is higher than its precision because of the positive-class weight.
* The two PNG files show accuracy and loss per round for an IID split of the same three set-ups; there the curves stay close together. Only the plots were saved, not the numbers.

| Accuracy per round (IID split) | Loss per round (IID split) |
|---|---|
| ![Accuracy per round for the three set-ups](output_agg_stra_iid_accuracy.png) | ![Loss per round for the three set-ups](output_agg_stra_iid_loss.png) |

## Limitations

* No client-side proximal term, so the `FedProx` run is FedAvg in practice and mu = 1 has no effect.
* The `FedAsync_*` runs are not asynchronous FL; they model partial participation only.
* One run per set-up, without a fixed seed for model initialisation and training (the data splits are seeded). Differences of a few points can be noise.
* Centralised and federated results use different test sets (6,033 vs 3,020 rows), so the comparison between them is rough.
* Accuracy is a weak measure here: the classes are imbalanced (75 / 25) and the untrained model already scores 74.4 %. The decision threshold is fixed at 0.5; there is no F1, AUC or threshold tuning.
* Numeric features are not scaled, and several demographic features are dropped without a fairness analysis.
* The federated notebook uses the deprecated `flwr.simulation.start_simulation` API (its saved output already shows deprecation warnings) and was not re-run with current Flower versions. `requirements.txt` is unpinned.

---

## How to run

```bash
git clone https://github.com/sidd-24/FLM.git
cd FLM
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter
jupyter notebook
```

* `experiment_pytorch.ipynb`: centralised baseline. Runs on CPU in about a minute; the dataset is downloaded from Hugging Face on first run.
* `experiment_non-iid_pytorch.ipynb`: federated runs (Flower simulation with Ray). Set `IID_SENARIO = True` for the IID split.

## Licence

GPL-3.0, see [LICENSE](LICENSE).
