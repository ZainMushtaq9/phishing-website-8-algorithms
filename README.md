# Phishing Website Detection with 8 ML Algorithms
An ML notebook, with a full 30-cell EDA,
model training and validation.
Training and results are identical to the checked baseline (same 75/25 split with seed 0, same StandardScaler, same 8 models with the same settings). Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. One fix was made: the baseline encodes the target to 0/1 only for the XGBoost fit while scoring it against the original −1/1 labels; here the 0/1 encoding is used for both training and scoring of XGBoost, so its number is the real one.
- **Dataset:** Phishing website dataset — 11,055 rows, 30 features, target `Result` (1 = legitimate, 6,157; −1 = phishing, 4,898)
- **Notebook:** `phishing-website-8-algorithms.ipynb` (41 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=2764, seed 0)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| **XGBoost** | **0.9689** | 0.9697 | 0.9676 | 0.9685 | 0.9954 |
| Random Forest | 0.9682 | 0.9693 | 0.9666 | 0.9678 | 0.9908 |
| Decision Tree | 0.9649 | 0.9658 | 0.9634 | 0.9645 | 0.9740 |
| SVC rbf | 0.9472 | 0.9482 | 0.9453 | 0.9465 | 0.9874 |
| KNN (k=5) | 0.9367 | 0.9365 | 0.9356 | 0.9360 | 0.9806 |
| SVC linear | 0.9237 | 0.9246 | 0.9213 | 0.9227 | 0.9751 |
| Logistic Regression | 0.9233 | 0.9241 | 0.9210 | 0.9223 | 0.9769 |
| GaussianNB | 0.6071 | 0.7675 | 0.6416 | 0.5692 | 0.9663 |
Per class (XGBoost): phishing (−1): precision 0.9762, recall 0.9544, F1 0.9652; legitimate (1): 0.9631 / 0.9809 / 0.9719. Confusion matrix (test, n=2764): [[1192, 57], [29, 1486]].
5-fold CV on the training set (XGBoost): mean **0.9683**, std 0.0074; fold scores 0.9723, 0.9753, 0.9590, 0.9596, 0.9753. Majority-class dummy baseline: 0.5481. Strongest features (Random Forest): SSLfinal_State 0.2797, URL_of_Anchor 0.2507, web_traffic 0.0687.
## Graphs
![Target balance](outputs/figures/eda05_target_balance.png)
![Phishing rate by feature value](outputs/figures/eda13_phishing_rate.png)
![Confusion matrix](outputs/figures/confusion_matrix.png)
![Feature importance](outputs/figures/feature_importance.png)
![ROC curve](outputs/figures/roc_curve.png)
![Learning curve](outputs/figures/learning_curve.png)
## What's inside
- `phishing-website-8-algorithms.ipynb` — clean notebook: 41 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30), 8 models (Logistic Regression, KNN, SVC linear, SVC rbf, GaussianNB, Decision Tree, Random Forest, XGBoost), validation (CV, confusion matrix, ROC, classification report, learning curve)
- `data/dataset.csv` — dataset (11,055 rows)
- `outputs/figures/` — 27 PNG charts
- `outputs/tables/` — 34 CSV tables (model comparison, CV, classification report, dataset summary, …)
## How to run
```bash
cd 35-phishing-website-8-algorithms
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
phishing-website-8-algorithms.ipynb \
--output phishing-website-8-algorithms.ipynb \
--ExecutePreprocessor.timeout=1800
```
Runs in about 8 minutes and regenerates `outputs/figures/` and `outputs/tables/`.
