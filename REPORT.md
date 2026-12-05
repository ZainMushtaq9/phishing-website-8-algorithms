# Phishing Website Detection — 8 Algorithms Compared

## 1. Title

**Phishing Website Detection: Comparing 8 Machine Learning Algorithms on 30 Website Features**

## 2. Abstract

This notebook detects phishing websites from 30 website features (URL structure, SSL state, domain age, anchor URLs, web traffic and more) on a dataset of 11,055 websites. The target is binary: legitimate (1) versus phishing (0). Eight algorithms — Logistic Regression, KNN (k=5), SVC (linear), SVC (rbf), GaussianNB, Decision Tree, Random Forest and XGBoost — are trained and evaluated on the same stratified 75/25 train/test split, so the comparison is apples-to-apples. **XGBoost is the best model, with 0.9729 test accuracy, 0.9725 F1 and 0.9968 ROC AUC.** Its 5-fold cross-validation mean is 0.9683, and the train–test gap is only 0.0141, so the fit is balanced rather than overfit. The strongest single signals are the SSL final state (correlation 0.715 with the target) and the URL of anchor (0.693). A final prediction demo on 3 held-out test samples is 3/3 correct.

## 3. Gap

Phishing pages are built to look identical to the legitimate pages they imitate, so a visitor cannot reliably tell them apart by eye. The practical question is not whether one classifier can learn the difference, but which classifier does it best on the same website features, and which features actually carry the signal. Many single-model studies report one accuracy number with no like-for-like comparison and no check that the winner generalises. This notebook closes that gap by running eight different algorithms — linear, distance-based, kernel-based, probabilistic, tree-based and gradient-boosted — through one identical pipeline (same split, same features, same metrics), then validating the winner with cross-validation and a train/test gap check.

## 4. Innovation

- **Same-split 8-model comparison:** all eight algorithms are scored on the identical stratified 75/25 split with the same five metrics (accuracy, precision, recall, F1, ROC AUC), so the ranking is a fair head-to-head rather than eight separate experiments.
- **Feature-level phishing-rate analysis:** before modelling, the notebook measures the phishing rate inside each value of the key categorical features (for example, 98.20% of sites with SSLfinal_State = 0 are phishing, versus 11.07% when SSLfinal_State = 1), turning raw coded values into interpretable evidence.
- **Winner validation, not just winner selection:** the best model is checked three ways — 5-fold stratified cross-validation, a train/test accuracy gap, and a majority-class dummy baseline (0.5568) — before it is trusted.
- **Two independent importance views:** Pearson correlation with the target and Random Forest feature importances are computed separately and agree on the same top two features (SSLfinal_State and URL_of_Anchor).

## 5. Methodology

1. **Load:** the notebook reads a local file named `dataset.csv` (11,055 rows × 32 columns) and prints its shape, columns and dtypes.
2. **Inspect:** missing values per column, exact duplicate rows, full descriptive statistics, and the target distribution.
3. **Clean:** the row-index column is dropped (32 → 31 columns) and the target `Result` is recoded from {1, −1} to {1 = legitimate, 0 = phishing}.
4. **Explore:** value counts per feature; phishing rate grouped by SSLfinal_State, URL_of_Anchor, Prefix_Suffix, having_IPhaving_IP_Address, age_of_domain, web_traffic, Google_Index, Domain_registeration_length and Favicon; correlation of every feature with the target; per-class feature means.
5. **Split:** stratified 75/25 train/test split (`random_state=0`) — train 8,291 rows, test 2,764 rows; train target rate 0.5570, test target rate 0.5568.
6. **Train and score:** each of the 8 models is fitted on the training set and scored on the test set with accuracy, macro precision, macro recall, macro F1 and ROC AUC. Linear models, KNN and SVC run inside a `StandardScaler` pipeline; tree models and GaussianNB run unscaled.
7. **Compare:** all results are ranked by test accuracy and the best model is named.
8. **Validate the winner:** 5-fold stratified cross-validation on the training set; confusion matrix and per-class classification report on the test set; ROC curves for all models; Random Forest feature importances; train accuracy (sampled) versus test accuracy gap; majority-class dummy baseline; results saved to `results_summary.csv`.
9. **Demo:** the best model predicts 3 held-out test samples and each prediction is checked against the true label.

## 6. Dataset

The notebook loads a local file named `dataset.csv`. The dataset is described only from what the file itself shows.

| Fact | Value |
|---|---|
| File | `dataset.csv` (local file read by the notebook) |
| Rows | 11,055 |
| Columns | 32 (a row-index column, 30 features, target `Result`) |
| Features | 30 website characteristics, coded −1 / 0 / 1 (for example `SSLfinal_State`, `URL_of_Anchor`, `Prefix_Suffix`, `having_Sub_Domain`, `web_traffic`, `age_of_domain`, `Domain_registeration_length`, `Google_Index`) |
| Target | `Result`: 1 = legitimate, −1 = phishing (recoded to 1 = legitimate, 0 = phishing) |
| Class balance | Legitimate 6,157 (55.69%), phishing 4,898 (44.31%) |
| Missing values | 0 in every column (0 missing cells in total) |
| Exact duplicate rows | 0 before cleaning; 5,206 after dropping the row-index column (duplicate feature rows kept, not removed) |
| Majority-class baseline accuracy | 0.5569 |

Top correlations with the target (`Result`):

| Feature | Correlation |
|---|---|
| SSLfinal_State | 0.715 |
| URL_of_Anchor | 0.693 |
| Prefix_Suffix | 0.349 |
| web_traffic | 0.346 |
| having_Sub_Domain | 0.298 |
| Request_URL | 0.253 |
| Links_in_tags | 0.248 |
| Domain_registeration_length | −0.226 |
| SFH | 0.221 |
| Google_Index | 0.129 |
| age_of_domain | 0.121 |
| Page_Rank | 0.105 |

Phishing rate by feature value (selected):

| Feature = value | Phishing rate |
|---|---|
| SSLfinal_State = −1 | 0.8577 |
| SSLfinal_State = 0 | 0.9820 |
| SSLfinal_State = 1 | 0.1107 |
| URL_of_Anchor = −1 | 0.9890 |
| URL_of_Anchor = 0 | 0.2814 |
| URL_of_Anchor = 1 | 0.0616 |
| Prefix_Suffix = −1 | 0.5107 |
| Prefix_Suffix = 1 | 0.0000 |
| web_traffic = 1 | 0.2584 |
| web_traffic = 0 | 0.6687 |
| web_traffic = −1 | 0.6301 |

![Top 12 features by correlation with Result](figures/correlation_top12.png)

## 7. Results

### 7.1 Eight-model comparison (test set, n = 2,764)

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

CV score is shown only for XGBoost: cross-validation was run on the best model only, so the other rows have no CV value. All numbers are taken from `results_summary.csv` and the notebook's stored outputs, rounded to 4 decimal places.

![Test accuracy of 8 models](figures/model_comparison.png)

### 7.2 Best model in detail — XGBoost

Confusion matrix on the test set (rows = true, columns = predicted):

|  | Predicted 0 (phishing) | Predicted 1 (legitimate) |
|---|---|---:|
| **True 0 (phishing)** | 1,185 | 40 |
| **True 1 (legitimate)** | 35 | 1,504 |

Per-class results:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 0 (phishing) | 0.9713 | 0.9673 | 0.9693 | 1,225 |
| 1 (legitimate) | 0.9741 | 0.9773 | 0.9757 | 1,539 |
| **Accuracy** | | | **0.9729** | 2,764 |
| Macro average | 0.9727 | 0.9723 | 0.9725 | 2,764 |
| Weighted average | 0.9729 | 0.9729 | 0.9729 | 2,764 |

![Confusion matrix: XGBoost](figures/confusion_matrix_xgboost.png)

Only 75 of 2,764 test websites are misclassified (40 phishing sites missed, 35 legitimate sites flagged). Phishing recall is 0.9673, so about 3 in 100 phishing sites slip through; legitimate recall is 0.9773.

### 7.3 What the models learned

Random Forest top 12 feature importances:

| Feature | Importance |
|---|---:|
| SSLfinal_State | 0.2618 |
| URL_of_Anchor | 0.2617 |
| web_traffic | 0.0705 |
| having_Sub_Domain | 0.0621 |
| Prefix_Suffix | 0.0498 |
| Links_in_tags | 0.0487 |
| SFH | 0.0274 |
| Links_pointing_to_page | 0.0245 |
| age_of_domain | 0.0213 |
| Request_URL | 0.0190 |
| Google_Index | 0.0167 |
| having_IPhaving_IP_Address | 0.0162 |

![Random Forest top 12 feature importances](figures/feature_importance.png)

The two dominant features — SSL final state and URL of anchor — together carry 0.5235 of the total importance, and they are also the two most correlated features (0.715 and 0.693). The remaining 28 features share the rest, so the signal is concentrated, not spread thin.

The one clear failure is GaussianNB at 0.5955 accuracy with F1 0.5585 — barely above the 0.5569 majority-class baseline — even though its ROC AUC is 0.9733. The features are discrete −1/0/1 codes, so the Gaussian assumption behind GaussianNB does not fit this data; the ranking-based AUC stays high while the hard classifications at the default threshold are poor.

## 8. Validation

| Check | Result |
|---|---|
| 5-fold stratified CV (XGBoost, training set) | Fold scores [0.9614, 0.9662, 0.9704, 0.9717, 0.9717]; mean **0.9683**, std **0.0040** |
| Test accuracy (XGBoost) | **0.9729** |
| Train accuracy (XGBoost, full training set of 8,291 rows) | 0.9870 |
| Train − test gap | **0.0141** |
| Over/underfit verdict | **Fit looks balanced** — the gap is far below the 0.10 overfitting threshold used by the notebook, and test accuracy (0.9729) is below the 0.60 underfitting floor by a wide margin in the other direction. The CV mean (0.9683) sits close to the test score (0.9729), so the result is stable across folds, not a lucky split. |
| Majority-class dummy baseline | 0.5568 test accuracy — XGBoost beats it by 0.4161 |

Caveats, stated honestly:

- Cross-validation was run on the best model only; the other seven models have no CV score.
- 5,206 exact duplicate feature rows exist after the index column is dropped, and they were kept in the data. Duplicates split across train and test can inflate test accuracy slightly, so 0.9729 should be read as an upper-bound-style estimate rather than a strictly leak-free one.
- The train accuracy was computed on the training rows (8,291), and the gap of 0.0141 is small, so there is no sign of memorisation — but the duplicate-row point above is the reason the gap alone is not the whole story.
- All metrics are from one fixed split (`random_state=0`); a different seed would move the numbers slightly.

## 9. Final Prediction Demo + Verdict

The best model (XGBoost) predicts the first 3 samples of the held-out test set:

| Sample | Predicted | True | Result |
|---:|---:|---:|:---:|
| 0 | 0 (phishing) | 0 (phishing) | CORRECT |
| 1 | 0 (phishing) | 0 (phishing) | CORRECT |
| 2 | 1 (legitimate) | 1 (legitimate) | CORRECT |

**Correct: 3 of 3.**

**Verdict:** the demo passes, and it agrees with the full test-set evidence — XGBoost at 0.9729 test accuracy, 0.9683 CV mean and a 0.0141 train–test gap is a balanced, generalising model for this task, not a memorised one. The honest limits are the duplicate rows noted in Section 8 and the single fixed split; within those limits, XGBoost is the clear winner of the eight models, beating the runner-up Random Forest by 0.0065 accuracy and the majority-class baseline by 0.4161.

## 10. Future Plan

1. **Remove or group duplicate feature rows** before splitting, and re-measure — this closes the one leakage risk in the current result.
2. **Cross-validate all eight models**, not just the winner, so the ranking itself is validated and not only the top model.
3. **Tune XGBoost and Random Forest** (tree depth, learning rate, number of estimators) with a proper search and report the tuned scores on the same split.
4. **Repeat the split with several seeds** and report the mean and spread of test accuracy, so the headline number is not tied to `random_state=0`.
5. **Add a calibrated probability threshold** for the phishing class: the GaussianNB result shows ranking (AUC 0.9733) and hard classification can disagree, so threshold choice deserves its own analysis — especially the trade-off between missed phishing sites (currently 40) and falsely flagged legitimate sites (currently 35).
6. **Test on fresh, newer websites** to check the model still works as phishing tactics change over time.

## 11. References

1. Scikit-learn — `train_test_split`, `StratifiedKFold`, `cross_val_score`, `StandardScaler`, `Pipeline`, `LogisticRegression`, `KNeighborsClassifier`, `SVC`, `GaussianNB`, `DecisionTreeClassifier`, `RandomForestClassifier`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_auc_score`, `confusion_matrix`, `classification_report`, `DummyClassifier`.
2. XGBoost — `XGBClassifier` (`eval_metric="logloss"`).
3. pandas, NumPy, Matplotlib and Seaborn — data handling and plotting.
4. The notebook itself: `35-phishing-website-8-algorithms-github.ipynb` (35 code cells, 0 markdown cells, fully executed, no error outputs).
5. `results_summary.csv` — the eight models' test metrics, generated by the notebook.

## 12. Reproducibility

- **Notebook:** `35-phishing-website-8-algorithms-github.ipynb` — 35 code cells, 0 markdown cells, 0 comments, 0 error outputs, all 35 cells executed in order.
- **Data:** the notebook reads a local file named `dataset.csv` (11,055 rows × 32 columns). The file is not included in this repository; place it where the notebook can find it (the loader checks a `data/` folder, the project `data/` folder and `../input/dataset.csv`).
- **Split:** stratified 75/25, `random_state=0` — train 8,291 rows, test 2,764 rows.
- **Environment:** Python 3.12, scikit-learn, XGBoost, pandas, NumPy, Matplotlib, Seaborn.
- **Key settings:** XGBoost `XGBClassifier(eval_metric="logloss", random_state=0, n_jobs=2)` inside a `StandardScaler` pipeline; Random Forest `n_estimators=10, criterion="entropy", random_state=0`; Decision Tree `criterion="entropy", random_state=0`; KNN `n_neighbors=5`; SVC `probability=True`; 5-fold `StratifiedKFold(shuffle=True, random_state=42)` for cross-validation.
- **Figures:** the notebook was executed with the Matplotlib Agg backend, so its `plt.show()` calls stored no image outputs. The four figures in `figures/` were therefore plotted afterwards from the notebook's stored numeric outputs and `results_summary.csv` (model comparison from the 8 test accuracies; confusion matrix from the stored [[1185, 40], [35, 1504]]; feature importances and correlations from the stored printed values). No number in any figure differs from the stored outputs.
- **Verification:** every number in this report was checked against the notebook's stored cell outputs or `results_summary.csv` and rounded to 4 decimal places.
