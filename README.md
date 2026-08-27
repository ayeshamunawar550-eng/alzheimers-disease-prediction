# Alzheimer's Disease Prediction using Machine Learning

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-orange)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/xgboost-3.4.1-green)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Predicting whether a patient is likely to be diagnosed with Alzheimer's
Disease (AD) from demographic info, lifestyle habits, medical history,
clinical vitals, and cognitive/functional assessment scores, using an
ensemble-learning pipeline built end to end with proper train/test
separation.

## What's in here

The notebook covers exploratory data analysis, a data-quality pass,
leakage-safe preprocessing (train/test split first, `RobustScaler` fit only
on the training fold), a comparison of eight classifiers (Logistic
Regression, Decision Tree, and six ensemble methods: Random Forest, Bagging,
AdaBoost, Gradient Boosting, XGBoost, and a soft Voting ensemble) under
stratified cross-validation, hyperparameter tuning for the best-performing
model, evaluation on a held-out test set, and feature importance analysis.

## Results

The dataset has 2,149 patients and 35 columns, with no missing values and
no duplicate patient records. Diagnosis is moderately imbalanced: 1,389
patients (64.6%) without AD and 760 (35.4%) with AD.

Eight models were compared with 5-fold stratified cross-validation on the
training set (1,719 patients), scored on ROC-AUC:

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Voting Ensemble (RF+GB+XGB) | 0.953 | 0.950 | 0.916 | 0.932 | 0.957 |
| XGBoost | 0.951 | 0.949 | 0.910 | 0.929 | 0.957 |
| Random Forest (bagging) | 0.939 | 0.959 | 0.865 | 0.909 | 0.956 |
| Gradient Boosting | 0.948 | 0.937 | 0.915 | 0.925 | 0.955 |
| Bagging Classifier | 0.949 | 0.940 | 0.915 | 0.927 | 0.953 |
| AdaBoost | 0.937 | 0.910 | 0.913 | 0.911 | 0.947 |
| Logistic Regression | 0.840 | 0.800 | 0.737 | 0.765 | 0.904 |
| Decision Tree | 0.900 | 0.856 | 0.863 | 0.859 | 0.892 |

The Voting Ensemble edges out XGBoost by less than 0.0001 ROC-AUC in the
table above, but it's a soft-voting combination of the RF/GB/XGB models
already listed, not an independently tunable estimator, so hyperparameter
search targets the strongest standalone model instead. XGBoost was tuned
with `RandomizedSearchCV` (25 candidates, same 5-fold setup, scored on
ROC-AUC), reaching a best cross-validated ROC-AUC of 0.959.

On the held-out test set (430 patients, untouched until this final step)
the tuned model scored:

| Metric | Test set |
|---|:---:|
| Accuracy | 0.944 |
| Precision | 0.927 |
| Recall | 0.915 |
| F1-score | 0.921 |
| ROC-AUC | 0.942 |

Test performance tracks the cross-validated training performance closely,
which is what you want to see: no big drop-off that would suggest the
pipeline leaked information or overfit to the training folds.

By feature importance, `MemoryComplaints`, `BehavioralProblems`, `ADL`
(Activities of Daily Living), `FunctionalAssessment`, and `MMSE` (a
standard cognitive screening test) are the dominant predictors, in that
order. All five are directly tied to how AD is actually screened for
clinically, which is a reassuring sign the model is picking up real
signal rather than fitting noise on a spurious demographic field.

## Scientific review

| Aspect | Assessment | Notes |
|---|---|---|
| Sample size | Weak point | 2,149 patients from a single public Kaggle dataset is moderate by modern ML standards. Cross-validation is reported alongside the held-out test set specifically so a single 80/20 split isn't over-interpreted. |
| Data cleaning | Strong point | Verified directly: zero missing values, zero duplicate rows, zero duplicate `PatientID` values. The non-informative `PatientID` and constant `DoctorInCharge` columns are dropped before modeling so they can't leak into the model. |
| Class balance | Strong point | About 65% no-AD / 35% AD. Not extreme, but handled with stratified splitting and cross-validation throughout, and precision, recall, F1, and ROC-AUC are all tracked rather than leaning on accuracy alone. |
| Preprocessing / leakage | Strong point | The train/test split happens before any scaling. `RobustScaler` is fit only on the training fold and only ever applied (never re-fit) to the test fold, so no test-set information leaks into training. |
| Model comparison | Strong point | Eight algorithms, two baselines and six ensembles, are screened with the same stratified 5-fold cross-validation and the same scoring metric before any tuning happens. |
| Hyperparameter tuning | Reasonable | The strongest ensemble (XGBoost) goes through a 25-candidate randomized search under the same cross-validation scheme as the initial screening. |
| Model selection | Strong point | The model to tune is picked by cross-validated ROC-AUC rather than by peeking at the test set, and the test set is touched exactly once, for final reporting only. |
| Feature importance | Reasonable | Impurity-based `feature_importances_` from the tuned XGBoost model is reported. This is a single, potentially biased importance method; a permutation-importance cross-check would strengthen this further. |
| Reproducibility | Strong point | `random_state` is fixed everywhere a split or model is created, and `requirements.txt` pins exact package versions. |
| Clinical framing | Strong point | The write-up is explicit that this is a benchmark exercise on one public dataset, not a validated diagnostic tool, and repeats that in the Limitations section. |

## Data

`alzheimers_disease_data.csv` is the **"Alzheimer's Disease Dataset"** by
Rabie El Kharoua on Kaggle
(`rabieelkharoua/alzheimers-disease-dataset`, DOI:
10.34740/KAGGLE/DSV/8668279). 2,149 rows, 35 columns covering demographics,
lifestyle, medical history, clinical measurements, cognitive/functional
assessments, and symptoms, plus a binary `Diagnosis` target (1 = AD, 0 = no
AD).

The notebook first tries to pull the dataset directly from Kaggle via
`kagglehub` (what you'd get locally with Kaggle API credentials set up);
if that's not reachable, it falls back to the bundled local CSV so the
notebook still runs top to bottom without breaking.

## Getting started

```bash
git clone https://github.com/ayeshamunawar550-eng/alzheimers-disease-prediction.git
cd alzheimers-disease-prediction
pip install -r requirements.txt
jupyter notebook alzheimers_disease_prediction.ipynb
```

Then run all cells top to bottom (Kernel → Restart & Run All). The full
notebook, including the randomized hyperparameter search, takes about a
minute and a half on a laptop.

## Repository structure

```
.
├── alzheimers_disease_prediction.ipynb   # main analysis notebook
├── alzheimers_disease_data.csv           # dataset
├── requirements.txt                      # pinned Python dependencies
├── LICENSE                               # MIT license
├── .gitignore
└── README.md
```

## Limitations

This is a benchmark/educational classification exercise, not a validated
diagnostic tool. The dataset is a single public sample of 2,149 patients;
using anything like these models in an actual clinical setting would
require external validation on independent patient populations first.
`MMSE` and the functional-assessment scores used as inputs here are
already the *output* of a clinical process rather than raw sensor data,
so the model is learning to combine existing clinical signals, not
replacing the clinicians who produced them.

## License / attribution

Code in this repository is released under the [MIT License](LICENSE).

Dataset: El Kharoua, R. (2024). Alzheimer's Disease Dataset. Kaggle.
DOI: 10.34740/KAGGLE/DSV/8668279. Used here for educational/benchmark
purposes.
