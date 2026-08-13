# 💳 Credit Card Fraud Detection

A complete, end-to-end machine learning project for detecting fraudulent credit card
transactions in a highly imbalanced dataset — including data generation, exploratory
data analysis, preprocessing, model training, evaluation, and a ready-to-use inference
script.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 📌 Project Overview

Credit card fraud detection is a classic **imbalanced classification** problem: fraud
typically accounts for well under 1% of all transactions, so a naive model that predicts
"genuine" every time can score >99.8% accuracy while catching zero fraud. This project
demonstrates how to approach that problem properly — from EDA through model selection —
using metrics that actually matter (PR-AUC, recall, precision) instead of accuracy.

**What this repo includes:**
- 📊 A transaction dataset (`data/creditcard.csv`) with `Time`, `V1`–`V28` (anonymized
  features), `Amount`, and `Class` (0 = genuine, 1 = fraud) — the same schema as the
  well-known ULB/Kaggle *Credit Card Fraud Detection* dataset
- 🔍 A full exploratory data analysis with saved charts
- ⚙️ A preprocessing + training pipeline (Logistic Regression & Random Forest, with
  class-weighting and undersampling strategies for imbalance)
- 📈 Model evaluation (ROC-AUC, PR-AUC, F1, confusion matrices, feature importance)
- 💾 A saved, ready-to-use trained model + inference script
- 📓 A Jupyter notebook version of the analysis for interactive exploration

---

## 🗂️ Project Structure

```
credit-card-fraud-detection/
├── data/
│   └── creditcard.csv            # transaction dataset
├── notebooks/
│   └── EDA_and_Modeling.ipynb    # interactive walkthrough
├── src/
│   ├── generate_data.py          # generates/regenerates the dataset
│   ├── eda.py                    # exploratory data analysis -> reports/figures
│   ├── train_model.py            # trains & evaluates models -> models/, reports/
│   └── predict.py                # load saved model & score new transactions
├── models/
│   ├── fraud_model.pkl           # trained model + scaler (joblib)
│   └── model_metadata.json       # metrics for the saved model
├── reports/
│   ├── eda_summary.txt
│   ├── model_results.txt
│   └── figures/                  # all saved PNG charts
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 📦 About the Dataset

`data/creditcard.csv` is a **synthetically generated** dataset (see
`src/generate_data.py`) built to mirror the structure and statistical behavior of the
well-known [ULB Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud):

| Column | Description |
|---|---|
| `Time` | Seconds elapsed between this transaction and the first transaction |
| `V1`–`V28` | Anonymized/PCA-style numerical features |
| `Amount` | Transaction amount |
| `Class` | Target — `1` = fraud, `0` = genuine |

**Why synthetic?** The original ULB/Kaggle dataset's license does not permit
redistributing the raw file, so it can't simply be checked into a public GitHub repo.
Instead, `generate_data.py` reproduces its key statistical properties from scratch with
a fixed random seed (fully reproducible), including:

- Severe class imbalance (**0.17% fraud**, matching the real dataset's ratio)
- Right-skewed transaction amounts, with fraud skewing bimodal (many small "test"
  charges + some large ones)
- A subset of features that mildly separate fraud from genuine transactions, plus a
  deliberate fraction of "hard" fraud cases with no signal at all — so the classification
  task is realistically difficult, not trivially solvable

Regenerate it any time with:
```bash
python src/generate_data.py --n_samples 100000 --fraud_ratio 0.0017 --out data/creditcard.csv
```

### Using the real dataset instead
If you have access to the real Kaggle dataset, just download `creditcard.csv` from
[kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
and drop it into `data/creditcard.csv` (same column schema) — every script in this repo
will work with it unchanged.

To fetch it directly from Kaggle via CLI (requires a free Kaggle account + API token):
```bash
pip install kaggle
# place your kaggle.json API token in ~/.kaggle/kaggle.json first
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/ --unzip
```

---

## 🚀 Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/credit-card-fraud-detection.git
cd credit-card-fraud-detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) regenerate the dataset
python src/generate_data.py

# 4. Run exploratory data analysis
python src/eda.py

# 5. Train and evaluate models
python src/train_model.py

# 6. Score sample transactions with the trained model
python src/predict.py --n 10
```

Or open `notebooks/EDA_and_Modeling.ipynb` in Jupyter for an interactive walkthrough.

---

## 🔬 Methodology

1. **EDA** — class balance, amount distributions by class, transaction timing patterns,
   correlation with the target.
2. **Preprocessing** — stratified 75/25 train/test split (preserves the fraud ratio in
   both sets); `StandardScaler` applied to `Time` and `Amount` (the `V1`–`V28` features
   are already on a standardized PCA-like scale).
3. **Handling imbalance** — three strategies compared head-to-head:
   - Logistic Regression with `class_weight='balanced'`
   - Random Forest with `class_weight='balanced_subsample'`
   - Random Forest trained on a **10:1 undersampled** training set (10 genuine
     transactions per fraud case)
4. **Evaluation** — because accuracy is meaningless on a 587:1 imbalanced dataset, the
   project reports **ROC-AUC**, **PR-AUC (average precision)**, **F1**, full
   classification reports, and confusion matrices for every model.

---

## 📊 Results

| Model | ROC-AUC | PR-AUC | F1 (fraud) |
|---|---|---|---|
| Logistic Regression (balanced) | 0.841 | 0.165 | 0.018 |
| Random Forest (balanced) | 0.896 | 0.204 | 0.000 |
| **Random Forest (10:1 undersampled)** | **0.913** | **0.354** | **0.255** |

*(Full numbers in `reports/model_results.txt`; regenerate by running `src/train_model.py`.)*

**Key finding:** class-weighting alone was not enough for the Random Forest to learn a
useful decision boundary on this severely imbalanced data — at the default 0.5
threshold it predicted *no* fraud at all. Combining resampling with the ensemble model
gave the best trade-off between precision and recall, roughly tripling the PR-AUC of
plain class-weighting. This mirrors a very common real-world lesson in imbalanced
classification: **the imbalance-handling strategy usually matters more than the choice
of algorithm.**

### Sample figures (see `reports/figures/` for all of them)

| Class Distribution | Precision-Recall Curves |
|---|---|
| ![class distribution](reports/figures/class_distribution.png) | ![PR curves](reports/figures/precision_recall_curves.png) |

| Confusion Matrices | Top Correlated Features |
|---|---|
| ![confusion matrices](reports/figures/confusion_matrices.png) | ![top features](reports/figures/top_correlated_features.png) |

---

## 🔮 Next Steps / Ideas for Improvement

- Threshold tuning on the PR curve instead of the default 0.5 cutoff
- Try gradient boosting (XGBoost / LightGBM) and SMOTE-based oversampling
- Cost-sensitive evaluation (weight false negatives vs. false positives by real dollar
  impact)
- Model calibration (Platt scaling / isotonic regression) since raw probabilities from
  imbalanced training are often poorly calibrated
- Deploy `models/fraud_model.pkl` behind a lightweight REST API (Flask/FastAPI) for
  real-time scoring

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **pandas / numpy** — data manipulation
- **scikit-learn** — modeling & evaluation
- **matplotlib / seaborn** — visualization
- **joblib** — model persistence

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## 🙋 About

Built as a portfolio / learning project demonstrating an end-to-end applied ML workflow
for imbalanced classification. Contributions and suggestions welcome — feel free to open
an issue or PR.
