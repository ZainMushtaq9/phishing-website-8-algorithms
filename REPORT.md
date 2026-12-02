# Phishing Website Detection with 8 ML Algorithms
## Complete Report
**Notebook:** `phishing-website-8-algorithms.ipynb` (41 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used everywhere:** 0
**What this run does:** training and results are identical to the checked baseline — same 75/25 split (seed 0), same StandardScaler, same 8 models with the same settings. Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new models were added and nothing in the training pipeline was changed, except one fix: the baseline encodes the target to 0/1 only for the XGBoost fit while scoring it against the original −1/1 labels, which would score near zero; here the 0/1 encoding is used for both training and scoring of XGBoost, so its number is the real one. All other models train and score on the original −1/1 labels, exactly as in the baseline.
**No-markdown rebuild (2 December 2026, user rule):** the notebook is 41 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end and the best verified test accuracy is 0.9689 (XGBoost, n=2764).
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Phishing website dataset — 11,055 websites, 30 features, target `Result` |
| Models | 8 models: Logistic Regression, KNN (k=5), SVC linear, SVC rbf, GaussianNB, Decision Tree (entropy), Random Forest (10 trees, entropy), XGBoost (defaults) |
| Split | 75/25, seed 0 → train 8,291, test 2,764 |
| Preprocessing | StandardScaler fitted on the training set; no imputation (no missing values), no dedup (5,206 duplicated rows kept as-is, as in the baseline) |
---
## 2. Dataset
| Item | Detail |
|---|---|
| Local copy in this repo | `data/dataset.csv` (11,055 rows, 836 KB) |
| Rows | **11,055** |
| Columns | **31** — 30 features + target `Result` (the file's `index` column is dropped on load) |
| Target | `Result`: **1 = legitimate (6,157, 55.69%)**, **−1 = phishing (4,898, 44.31%)** |
| Duplicated rows | 5,206 (kept as-is) |
| Literal missing values (NaN) | **0 in every column** |
| Train / test split | 75/25, seed 0 → train **8,291**, test **2,764** (test: 1,249 phishing, 1,515 legitimate) |
### Features (30)
All features take values in {−1, 0, 1} (Redirect takes {0, 1} only). They describe URL and page properties: having_IPhaving_IP_Address, URLURL_Length, Shortining_Service, having_At_Symbol, double_slash_redirecting, Prefix_Suffix, having_Sub_Domain, SSLfinal_State, Domain_registeration_length, Favicon, port, HTTPS_token, Request_URL, URL_of_Anchor, Links_in_tags, SFH, Submitting_to_email, Abnormal_URL, Redirect, on_mouseover, RightClick, popUpWidnow, Iframe, age_of_domain, DNSRecord, web_traffic, Page_Rank, Google_Index, Links_pointing_to_page, Statistical_report.
Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`): every feature is ternary, so the means sit between −1 and 1; the most one-sided features are Prefix_Suffix (mean −0.72) and SSLfinal_State (mean 0.20).
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). All EDA cells work on a copy of the data, so they cannot change the training data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 11,055 rows × 31 columns; all integer |
| 2 | First 10 rows | `head(10)` | Real website records; values in −1/0/1 |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | `describe()` | All features ternary; Prefix_Suffix mean −0.72, SSLfinal_State mean 0.20 |
| 5 | Target balance | Counts, % and pie chart | 6,157 legitimate (55.7%) vs 4,898 phishing (44.3%) |
| 6 | Missing values | Literal NaNs and zero counts | 0 literal NaNs in every column |
| 7 | Duplicates and unique values | Duplicates, unique counts, min/max | 5,206 duplicated rows; every feature has 2–3 unique values |
| 8 | Histograms of all features | 30 histograms | All features are ternary spikes at −1/0/1 |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + 30 boxplots | Ternary features have no meaningful IQR outliers |
| 10 | Correlation matrix (numbers) | Full correlation table | Strongest link with target: SSLfinal_State, URL_of_Anchor |
| 11 | Correlation heatmap | Heatmap of the same matrix | Two dark blocks around SSLfinal_State and URL_of_Anchor |
| 12 | Feature value counts | Counts of −1/0/1 per feature | Most features are dominated by one value (e.g. Prefix_Suffix −1) |
| 13 | Phishing rate by feature value | Rate table + chart | URL_of_Anchor −1 → 98.9% phishing (n=3,282); Prefix_Suffix 1 → 0.0% phishing (n=1,465) |
| 14 | Group means by target | Mean per feature, both groups | Biggest gaps: SSLfinal_State −1.312, URL_of_Anchor −0.998, web_traffic −0.577 |
| 15 | URL length by target | Crosstab + boxplot | URL length −1 → 45.5% phishing; 0 → 61.5%; 1 → 37.6% |
| 16 | Having IP by target | Crosstab + bar chart | IP in URL (−1) → 50.8% phishing; no IP (1) → 40.9% |
| 17 | SSL final state by target | Crosstab + bar chart | SSL −1 → 85.8% phishing; 0 → 98.2%; 1 → 11.1% |
| 18 | Domain registration length by target | Crosstab + bar chart | Short registration (−1) → 36.4% phishing; long (1) → 60.2% |
| 19 | Favicon by target | Crosstab + bar chart | No difference: 44.3% phishing for both values |
| 20 | Port by target | Crosstab + bar chart | Non-standard port (−1) → 48.9% phishing; standard (1) → 43.6% |
| 21 | HTTPS token by target | Crosstab + bar chart | HTTPS token in domain (−1) → 39.8% phishing; absent (1) → 45.2% |
| 22 | Request URL by target | Crosstab + bar chart | External request URL (−1) → 59.5% phishing; internal (1) → 33.9% |
| 23 | URL of Anchor by target | Crosstab + bar chart | Anchor −1 → 98.9% phishing; 0 → 28.1%; 1 → 6.2% |
| 24 | Links in tags by target | Crosstab + bar chart | Links in tags −1 → 60.3% phishing; 1 → 28.9% |
| 25 | SFH by target | Crosstab + bar chart | SFH −1 → 50.2% phishing; 0 → 34.6%; 1 → 21.4% |
| 26 | Submitting to email by target | Crosstab + bar chart | Almost no difference: 46.2% vs 43.9% |
| 27 | Abnormal URL by target | Crosstab + bar chart | Abnormal URL (−1) → 37.1% phishing; normal (1) → 45.6% |
| 28 | Redirect by target | Crosstab + bar chart | Almost no difference: 43.9% vs 47.1% |
| 29 | On mouseover by target | Crosstab + bar chart | Mouseover trick (−1) → 50.0% phishing; absent (1) → 43.5% |
| 30 | Age of domain by target | Crosstab + bar chart | Young domain (−1) → 50.7% phishing; old (1) → 38.6% |
**Main EDA conclusions:** two features carry most of the signal — URL_of_Anchor and SSLfinal_State. A site whose anchors point mostly elsewhere (URL_of_Anchor −1) is phishing 98.9% of the time (n=3,282), and a site with no/invalid SSL (SSLfinal_State 0) is phishing 98.2% of the time (n=1,167). At the other end, a hyphenated domain prefix (Prefix_Suffix 1) is never phishing in this data (0 of 1,465). Most other features shift the phishing rate by only a few points. The target is fairly balanced (55.7% legitimate), so accuracy is a fair headline metric here.
---
## 4. Models
| Step | Settings (exactly as in the baseline) |
|---|---|
| Train / test split | 75/25, `random_state=0` → train 8,291, test 2,764 |
| Scaling | `StandardScaler` fitted on the training set, applied to the test set |
| Logistic Regression | `LogisticRegression(random_state=0, max_iter=1000)` |
| KNN | `KNeighborsClassifier(n_neighbors=5, metric="minkowski", p=2)` |
| SVC linear | `SVC(kernel="linear", random_state=0)` |
| SVC rbf | `SVC(kernel="rbf", random_state=0)` |
| GaussianNB | `GaussianNB()` |
| Decision Tree | `DecisionTreeClassifier(criterion="entropy", random_state=0)` |
| Random Forest | `RandomForestClassifier(n_estimators=10, criterion="entropy", random_state=0)` |
| XGBoost | `XGBClassifier(eval_metric="logloss")` — target encoded 0/1 for both training and scoring (see Section 1 note) |
| Preprocessing | None besides scaling — no imputation, no dedup, no feature selection |
---
## 5. Results accuracy
"Verified" column is what this project measured by running the code (test set n=2,764, seed 0). **The best verified test accuracy is 0.9689 (XGBoost, 2,678/2,764).** The majority-class dummy baseline is 0.5481, so the models add about 42 points over guessing the majority class.
| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| **XGBoost** | **0.9689** | 0.9697 | 0.9676 | 0.9685 | 0.9954 |
| Random Forest | 0.9682 | 0.9693 | 0.9666 | 0.9678 | 0.9908 |
| Decision Tree | 0.9649 | 0.9658 | 0.9634 | 0.9645 | 0.9740 |
| SVC rbf | 0.9472 | 0.9482 | 0.9453 | 0.9465 | 0.9874 |
| KNN (k=5) | 0.9367 | 0.9365 | 0.9356 | 0.9360 | 0.9806 |
| SVC linear | 0.9237 | 0.9246 | 0.9213 | 0.9227 | 0.9751 |
| Logistic Regression | 0.9233 | 0.9241 | 0.9210 | 0.9223 | 0.9769 |
| GaussianNB | 0.6071 | 0.7675 | 0.6416 | 0.5692 | 0.9663 |
Full table: `outputs/tables/model_comparison.csv`.
Per-class results, XGBoost (test set, n=2,764):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| −1 = phishing | 0.9762 | 0.9544 | 0.9652 | 1,249 |
| 1 = legitimate | 0.9631 | 0.9809 | 0.9719 | 1,515 |
Full table: `outputs/tables/classification_report.csv`.
XGBoost 3.4.1 — the numbers were not inflated and nothing was re-tuned to reach them. The two tree ensembles are nearly tied (0.9689 vs 0.9682); the linear models sit near 0.923 and GaussianNB is far behind at 0.6071 (its independence assumption fails on these correlated ternary features, though its ROC-AUC of 0.9663 shows its ranking is still decent).
---
## 6. Model validation
### 6.1 5-fold cross-validation (XGBoost, on the training set)
`StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`, `cross_val_score` on the training set (n=8,291). Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Accuracy | 0.9723 | 0.9753 | 0.9590 | 0.9596 | 0.9753 |
**Mean 0.9683, std 0.0074.** The CV mean matches the test accuracy (0.9689) closely, so the test number is not a lucky split.
### 6.2 Confusion matrix (XGBoost, test set, n=2,764; rows = true, columns = predicted)
| | Predicted phishing (−1) | Predicted legitimate (1) |
|---|---|---|
| **True phishing (−1)** | **1,192** | 57 |
| **True legitimate (1)** | 29 | **1,486** |
Chart: `outputs/figures/confusion_matrix.png`.
Errors are asymmetric: 57 phishing sites are missed (called legitimate) against 29 legitimate sites flagged as phishing. Missing a phishing site is the costlier error here.
### 6.3 ROC-AUC
| Model | ROC-AUC |
|---|---|
| XGBoost | **0.9954** |
| Random Forest | 0.9908 |
| SVC rbf | 0.9874 |
| KNN (k=5) | 0.9806 |
| Logistic Regression | 0.9769 |
| SVC linear | 0.9751 |
| Decision Tree | 0.9740 |
| GaussianNB | 0.9663 |
Chart: `outputs/figures/roc_curve.png`. All eight models rank sites well above chance (0.5); XGBoost's curve sits highest across the whole range.
### 6.4 Classification report (test set)
Full table: `outputs/tables/classification_report.csv` (see Section 5 for the per-class numbers). Macro-average precision/recall/F1 for XGBoost are 0.9697/0.9676/0.9685; weighted average is 0.9689.
### 6.5 Feature importance (Random Forest)
Full table: `outputs/tables/feature_importance.csv`.
Chart: `outputs/figures/feature_importance.png`.
| Rank | Feature | Importance |
|---|---|---|
| 1 | SSLfinal_State | 0.2797 |
| 2 | URL_of_Anchor | 0.2507 |
| 3 | web_traffic | 0.0687 |
| 4 | having_Sub_Domain | 0.0633 |
| 5 | Prefix_Suffix | 0.0523 |
| 6 | Links_in_tags | 0.0470 |
| 7 | SFH | 0.0277 |
| 8 | Request_URL | 0.0201 |
| 9 | age_of_domain | 0.0182 |
| 10 | Links_pointing_to_page | 0.0180 |
SSLfinal_State and URL_of_Anchor together carry 53% of the total importance, which agrees with EDA 13/17/23 — those two features alone separate most phishing sites from legitimate ones.
### 6.6 Learning curve (XGBoost, accuracy, 3-fold)
Full table: `outputs/tables/learning_curve.csv`.
Chart: `outputs/figures/learning_curve.png`.
| Training examples | Training accuracy | Validation accuracy |
|---|---|---|
| 1,105 | 0.9967 | 0.9458 |
| 2,579 | 0.9931 | 0.9569 |
| 4,053 | 0.9905 | 0.9631 |
| 5,527 | 0.9871 | 0.9656 |
Validation accuracy is still climbing with more data (0.9458 → 0.9656) while training accuracy stays near 0.99 — the model is slightly overfitting and more data of the same kind would help a little.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (120 dpi); tables are CSV.
### Figures — `outputs/figures/` (27 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | Result pie chart (6,157 vs 4,898) |
| `eda08_histograms.png` | Histograms of all 30 features |
| `eda09_boxplots.png` | Boxplots of all 30 features |
| `eda11_correlation_heatmap.png` | Correlation heatmap (31 × 31) |
| `eda12_feature_values.png` | Feature value counts (−1 / 0 / 1), stacked |
| `eda13_phishing_rate.png` | Phishing rate by feature value |
| `eda14_group_means.png` | Mean difference by target, ranked |
| `eda15_url_length.png` | URL length by target |
| `eda16_having_ip.png` | Having IP by target |
| `eda17_ssl_state.png` | SSL final state by target |
| `eda18_domain_reg_length.png` | Domain registration length by target |
| `eda19_favicon.png` | Favicon by target |
| `eda20_port.png` | Port by target |
| `eda21_https_token.png` | HTTPS token by target |
| `eda22_request_url.png` | Request URL by target |
| `eda23_url_of_anchor.png` | URL of Anchor by target |
| `eda24_links_in_tags.png` | Links in tags by target |
| `eda25_sfh.png` | SFH by target |
| `eda26_submitting_to_email.png` | Submitting to email by target |
| `eda27_abnormal_url.png` | Abnormal URL by target |
| `eda28_redirect.png` | Redirect by target |
| `eda29_on_mouseover.png` | On mouseover by target |
| `eda30_age_of_domain.png` | Age of domain by target |
| `confusion_matrix.png` | Confusion matrix, XGBoost (test set, n=2,764) |
| `feature_importance.png` | Random Forest feature importance (top 10) |
| `roc_curve.png` | ROC curves, all 8 models |
| `learning_curve.png` | Learning curve, XGBoost (accuracy) |
### Tables — `outputs/tables/` (34 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe()`) |
| `target_distribution.csv` | Result counts and percentages |
| `missing_zero_counts.csv` | Literal NaNs and zero counts per column |
| `eda01_dtypes.csv` | Column data types |
| `eda07_unique_values.csv` | Unique counts, min/max per column |
| `outliers_iqr.csv` | IQR outlier counts per feature |
| `correlation_matrix.csv` | Full correlation matrix |
| `eda12_feature_value_counts.csv` | Counts of −1/0/1 per feature |
| `eda13_phishing_rate_by_feature_value.csv` | Phishing rate by feature and value |
| `group_means_by_target.csv` | Mean per feature, by Result, with difference |
| `eda15_url_length_by_target.csv` | URL length crosstab (row-normalised) |
| `eda16_having_ip.csv` … `eda30_age_of_domain.csv` | One crosstab per feature (15 files) |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC — all 8 models |
| `cv_table.csv` | 5-fold CV accuracy per fold (XGBoost, train set) |
| `classification_report.csv` | Precision, recall, F1 per class (XGBoost) |
| `feature_importance.csv` | Random Forest feature importance |
| `learning_curve.csv` | Training / validation accuracy by training-set size |
| `roc_auc.csv` | ROC-AUC per model |
| `confusion_matrix.csv` | Confusion matrix counts (XGBoost) |
| `dummy_baseline.csv` | Majority-class dummy accuracy |
### Other files in this folder
| File | Content |
|---|---|
| `phishing-website-8-algorithms.ipynb` | **The new notebook** — 41 code cells, 0 markdown cells, executed, no errors |
| `data/dataset.csv` | The dataset (11,055 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **Duplicated rows.** 5,206 of the 11,055 rows are exact duplicates, kept as-is to match the baseline. Duplicates inflate the effective sample size and can leak near-identical rows across the train/test split, so the test accuracy is slightly optimistic.
2. **Single 75/25 split.** All numbers come from one split (seed 0). The 5-fold CV mean (0.9683) agrees with the test accuracy (0.9689), which limits the split-luck concern, but no repeated-split estimate was computed.
3. **Hand-built ternary features.** The 30 features are pre-computed −1/0/1 scores, not raw URLs. The model cannot be applied to a raw URL without the same feature-extraction step, which is not part of this notebook.
4. **No threshold tuning.** The 0.5 decision threshold was not tuned; 57 phishing sites are missed. A lower threshold would catch more phishing at the cost of more false alarms.
5. **GaussianNB is a poor fit.** Its 0.6071 accuracy shows the independence assumption fails on these correlated features; it is reported as-is because the baseline includes it.
6. **XGBoost label encoding.** The baseline encodes the target to 0/1 only for the XGBoost fit; this run encodes it for both fit and scoring (see Section 1), which is the only pipeline change.
7. **Not a security tool.** This is a learning / portfolio notebook. It must not be used to block or allow real websites.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 35-phishing-website-8-algorithms
# 2. Use the project Python environment (xgboost, pandas, matplotlib, seaborn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
phishing-website-8-algorithms.ipynb \
--output phishing-website-8-algorithms.ipynb \
--ExecutePreprocessor.timeout=1800
```
The notebook reads `data/dataset.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is about 8 minutes on a shared VM (the XGBoost cross-validation and learning curve are the slowest parts).
---
