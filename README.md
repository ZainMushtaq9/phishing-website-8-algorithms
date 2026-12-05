# Phishing Website Detection — 8 Algorithms Compared

Detecting phishing websites from 30 website features (URL structure, SSL state, domain age, anchor URLs, web traffic and more) on 11,055 websites. Eight machine learning algorithms are trained and evaluated on the same stratified 75/25 train/test split, so the comparison is a fair head-to-head.

## Best model

**XGBoost — 0.9729 test accuracy, 0.9725 F1, 0.9968 ROC AUC, 5-fold CV mean 0.9683.**

## Results

| Model | Test accuracy | Precision | Recall | F1 | ROC AUC | CV score |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost** | **0.9729** | **0.9727** | **0.9723** | **0.9725** | **0.9968** | **0.9683** |
| Random Forest | 0.9664 | 0.9659 | 0.9659 | 0.9659 | 0.9889 | — |
| Decision Tree | 0.9606 | 0.9603 | 0.9598 | 0.9600 | 0.9712 | — |
| SVC rbf | 0.9580 | 0.9586 | 0.9564 | 0.9574 | 0.9897 | — |
| KNN k=5 | 0.9472 | 0.9468 | 0.9461 | 0.9464 | 0.9860 | — |
| SVC linear | 0.9345 | 0.9350 | 0.9322 | 0.9335 | 0.9795 | — |
| Logistic Regression | 0.9323 | 0.9324 | 0.9303 | 0.9313 | 0.9794 | — |
| GaussianNB | 0.5955 | 0.7591 | 0.6366 | 0.5585 | 0.9733 | — |

![Test accuracy of 8 models](figures/model_comparison.png)

## What the models learned

The two dominant features are the SSL final state (correlation 0.715 with the target, Random Forest importance 0.2618) and the URL of anchor (correlation 0.693, importance 0.2617). Together they carry 0.5235 of the total feature importance.

![Top 12 features by correlation with Result](figures/correlation_top12.png)

![Random Forest top 12 feature importances](figures/feature_importance.png)

## Best model in detail

XGBoost confusion matrix on the test set (n = 2,764; rows = true, columns = predicted):

|  | Predicted phishing | Predicted legitimate |
|---|---|---:|
| **True phishing** | 1,185 | 40 |
| **True legitimate** | 35 | 1,504 |

![Confusion matrix: XGBoost](figures/confusion_matrix_xgboost.png)

Only 75 of 2,764 test websites are misclassified. Phishing recall is 0.9673 and legitimate recall is 0.9773.

## Validation

- 5-fold stratified cross-validation (XGBoost): folds [0.9614, 0.9662, 0.9704, 0.9717, 0.9717], mean **0.9683**, std 0.0040.
- Train accuracy 0.9870 vs test accuracy 0.9729 — gap **0.0141**, so the fit looks balanced (no overfitting).
- Majority-class baseline: 0.5568 — XGBoost beats it by 0.4161.

## Prediction demo

The best model predicts 3 held-out test samples: **3/3 correct** (sample 0: predicted 0, true 0; sample 1: predicted 0, true 0; sample 2: predicted 1, true 1).

## Dataset

`dataset.csv` — 11,055 rows × 32 columns (row-index column, 30 features, target `Result`). Target: 1 = legitimate (6,157, 55.69%), 0 = phishing after recoding (4,898, 44.31%). Zero missing values. The dataset file is not included in this repository; the notebook reads a local `dataset.csv`.

## Contents

- `35-phishing-website-8-algorithms-github.ipynb` — the full notebook: 35 code cells, 0 markdown cells, fully executed, no error outputs.
- `REPORT.md` — full report: abstract, gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references and reproducibility.
- `figures/` — model comparison chart, XGBoost confusion matrix, feature importance chart and correlation chart.

## Reproducibility

Stratified 75/25 split (`random_state=0`): train 8,291 rows, test 2,764 rows. Python 3.12, scikit-learn, XGBoost, pandas, NumPy, Matplotlib, Seaborn. See `REPORT.md` Section 12 for the full settings.
