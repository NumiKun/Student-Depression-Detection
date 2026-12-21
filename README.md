# Student Depression Risk Screening

An end-to-end machine learning project that estimates the probability of depression among university students from social, economic, and academic attributes, and maps each score into three actionable screening tiers (**Low**, **Medium**, and **High** risk).

> **Ethical Disclaimer:** This model is built strictly as an early-warning triage and prioritization aid to help counselors decide who should receive follow-up first. It is **not** a clinical diagnostic instrument and must not replace professional mental health assessment.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset and Source](#dataset-and-source)
3. [Critical Finding: Target Leakage Audit](#critical-finding-target-leakage-audit)
4. [Methodology and Pipeline](#methodology-and-pipeline)
5. [Model Performance and Results](#model-performance-and-results)
6. [Model Explainability (SHAP)](#model-explainability-shap)
7. [Fairness Audit and Limitations](#fairness-audit-and-limitations)
8. [Repository Structure](#repository-structure)
9. [Getting Started and Inference Usage](#getting-started-and-inference-usage)
10. [License and Attribution](#license-and-attribution)

---

## Project Overview

Mental health screening presents an asymmetric cost problem: missing a student who is genuinely struggling (a **false negative**) carries much higher real-world harm than offering a follow-up check-in to a student who turns out to be fine (a **false positive**).

Because of this, the project avoids optimizing for plain accuracy and instead focuses on:

- **Honest early-warning features:** Auditing and removing proxy variables that leak the target label.
- **Imbalance-aware evaluation:** Prioritizing **PR-AUC**, **ROC-AUC**, **Recall**, and **F2-score** over accuracy.
- **Calibrated risk scoring:** Converting raw model outputs into calibrated probabilities via Platt scaling, then grouping students into **Low**, **Medium**, and **High** risk tiers.
- **Transparency and accountability:** Providing exact **SHAP** explanations (global and per-student) and a **fairness audit** across demographic and socioeconomic subgroups.
- **Full reproducibility:** Fixing `SEED = 42` across splits, samplers, and tree training so every run produces identical metrics, plots, and saved artifacts.

### Summary at a Glance

| Item | Details |
| :--- | :--- |
| **Task** | Binary classification with calibrated risk scoring (Low / Medium / High) |
| **Selected Algorithm** | Tuned CatBoostClassifier with Platt Scaling |
| **Dataset Size** | 4,464 students (3,571 train / 893 held-out test, stratified 80/20) |
| **Target Prevalence** | 26.9% depressed (`Yes`) / 73.1% not depressed (`No`) |
| **Held-Out Test ROC-AUC** | 0.719 (95% bootstrap CI: 0.684 to 0.757) |
| **Held-Out Test PR-AUC** | 0.477 (95% bootstrap CI: 0.416 to 0.547; baseline prevalence: 0.269) |
| **Screening Recall / Precision** | 83.3% Recall / 34.4% Precision at threshold 0.2006 (65.1% cohort flagged) |
| **Reproducibility Seed** | `42` |

---

## Dataset and Source

- **Source:** [Student Depression Detection Dataset on Kaggle](https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset)
- **Local File:** `Dataset/Student_Depression_Dataset.csv`
- **Data Quality:** 4,464 rows, 13 columns, **0 missing values**, **0 exact duplicate rows**, and all numeric fields fall within valid domain bounds.

### Feature Dictionary

| Column | Type | Description / Observed Values |
| :--- | :--- | :--- |
| `Gender` | Categorical | Female (2,462), Male (2,002) |
| `Age` | Numeric | Student age ranging from 17 to 28 years |
| `Family_background` | Categorical | Lower Middle class (1,151), Middle class (2,642), Rich class (671) |
| `Relationship_status` | Categorical | Single (2,803), In a Relationship (1,457), Complicated (204) |
| `Marital_status` | Categorical | Unmarried (3,619), Married (725), Separated (120) |
| `Living_style` | Categorical | Bachelor / away from family (2,449), Family (2,015) |
| `Current_semester` | Numeric | Current academic semester from 0 to 13 (42 records equal 0, preserved and flagged) |
| `CGPA` | Numeric | Cumulative Grade Point Average from 2.25 to 4.00 (mean 3.41) |
| `friend_circle` | Categorical | Whether the student has a friend circle: Yes (3,215), No (1,249) |
| `Health_condition` | Categorical | Good (1,162), Normal (1,787), Abnormal (881), Critical (634) — **excluded from primary model** |
| `Cost_without_study` | Numeric | Monthly living cost excluding tuition from 0 to 32,000 (2 records equal 0, preserved and flagged) |
| `Home_division` | Categorical | Geographic home division in Bangladesh (8 divisions: Dhaka, Khulna, Rajshahi, Sylhet, Chittagong, Rangpur, Barisal, Mymensingh) |
| `Depression` | Binary Target | `No` (3,263 / 73.1%) vs. `Yes` (1,201 / 26.9%) |

---

## Critical Finding: Target Leakage Audit

Before training any model, exploratory association analysis revealed that `Health_condition` has an unusually strong association with `Depression` (Cramer's V = **0.813**, compared to **0.264** for the next strongest feature, `Relationship_status`).

| `Health_condition` | Not Depressed (`No`) | Depressed (`Yes`) | Total Students | Observed Depression Rate |
| :--- | ---: | ---: | ---: | ---: |
| `Critical` | 0 | 634 | 634 | **100.0%** |
| `Abnormal` | 397 | 484 | 881 | 54.9% |
| `Normal` | 1,704 | 83 | 1,787 | 4.6% |
| `Good` | 1,162 | 0 | 1,162 | **0.0%** |

Every student marked `Critical` is labeled depressed and zero students marked `Good` are labeled depressed. In practice, `Health_condition` behaves as a near-deterministic proxy of the label rather than an independent early-warning signal.

- Keeping `Health_condition` inflates test ROC-AUC to **0.999** and PR-AUC to **0.998**, creating an illusion of near-perfect prediction while offering little real early-screening value.
- Therefore, the **primary screening model intentionally excludes `Health_condition`** and relies strictly on social, economic, and academic signals. A reference model that includes `Health_condition` is trained solely as an ablation benchmark to document the impact transparently.

---

## Methodology and Pipeline

All stages are implemented and executed end to end in `Model/Student_Depression_Risk_Model.ipynb`:

1. **Data Cleaning and Validation:** Normalized column names and string whitespace, verified absence of missing values and duplicates, checked numeric domain ranges, and retained minor edge cases (`Current_semester == 0`, `Cost_without_study == 0`) with explicit indicator flags instead of silently dropping students.
2. **Stateless Feature Engineering:** Derived six leak-free domain features before splitting:
   - `Semester_Zero_Flag` and `Cost_Zero_Flag` (markers for zero-valued records)
   - `Low_CGPA_Flag` (`CGPA < 3.0`)
   - `Isolated_Bachelor` (`friend_circle == "No"` and `Living_style == "Bachelor"`)
   - `Cost_per_Semester` (`Cost_without_study / (Current_semester + 1)`)
   - `Age_Group` (`<=20`, `21-22`, `23-24`, `25+`)
3. **Train / Test Split:** Stratified 80/20 split (`3,571` training rows, `893` held-out test rows) preserving the 26.9% positive class rate.
4. **Cross-Validation Benchmarking:** Compared four model families (**Logistic Regression**, **Random Forest**, **LightGBM**, and **CatBoost**) using 5-fold stratified out-of-fold (OOF) predictions on the training set only.
5. **Algorithm Selection and Tuning:** Selected **CatBoostClassifier** for its native categorical handling without one-hot expansion, strong calibration quality, and exact tree SHAP computation. Tuned via seeded random search (14 configurations, 5-fold OOF PR-AUC). Best parameters: `depth=6`, `learning_rate=0.05`, `l2_leaf_reg=10`, `iterations=300`, `random_strength=0.5`, `border_count=128`.
6. **Calibration and Risk Tier Thresholds:** Learned strictly from OOF training predictions (never from the test set):
   - **Platt Scaling:** Logistic regression fitted on raw OOF log-odds to ensure well-calibrated probabilities.
   - **Screening Threshold (`0.2006`):** Highest calibrated probability threshold that maintains at least **85% recall** on OOF data. Maximizing F2 alone was intentionally avoided because at 26.9% prevalence it degenerates into flagging over 83% of the entire student body.
   - **High-Risk Threshold (`0.2873`):** F1-optimal threshold on OOF data, providing a balanced precision/recall profile for urgent prioritization.
   - **Risk Tiers:**
     - **Low Risk:** `probability < 0.2006`
     - **Medium Risk:** `0.2006 <= probability < 0.2873`
     - **High Risk:** `probability >= 0.2873`

---

## Model Performance and Results

### 5-Fold Cross-Validation Benchmark (Training Set, OOF)

| Feature Set | Model | ROC-AUC | PR-AUC | Best F2 | Brier Score |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Screening (without `Health_condition`) | Logistic Regression | 0.7268 | 0.4605 | 0.6928 | 0.2123 |
| Screening (without `Health_condition`) | Random Forest | 0.7554 | 0.5023 | 0.6981 | 0.1822 |
| Screening (without `Health_condition`) | LightGBM | 0.7499 | 0.5094 | 0.6953 | 0.1672 |
| Screening (without `Health_condition`) | CatBoost (default) | 0.7456 | 0.4992 | 0.6973 | 0.1678 |
| Reference (with `Health_condition`) | Logistic Regression | 0.9906 | 0.9811 | 0.9484 | 0.0331 |
| Reference (with `Health_condition`) | Random Forest | 0.9987 | 0.9969 | 0.9760 | 0.0167 |
| Reference (with `Health_condition`) | LightGBM | 0.9989 | 0.9975 | 0.9807 | 0.0086 |
| Reference (with `Health_condition`) | CatBoost | 0.9989 | 0.9977 | 0.9832 | 0.0077 |

Tuning CatBoost improved OOF PR-AUC from `0.4992` to `0.5049` and reduced Brier score to `0.1673` after Platt calibration.

### Held-Out Test Set Evaluation (893 Students, 240 Depressed)

| Model | Test ROC-AUC | Test PR-AUC |
| :--- | ---: | ---: |
| Logistic Regression Baseline (screening features) | 0.6876 | 0.4402 |
| **Tuned CatBoost (screening features, final model)** | **0.7192** | **0.4770** |
| CatBoost Reference (with `Health_condition`, ablation only) | 0.9993 | 0.9985 |

At the screening threshold (`0.2006`), the final model identifies **200 of 240 depressed students (83.3% recall)** with **34.4% precision** (`F1 = 0.487`, `F2 = 0.649`, `Brier = 0.1734`), flagging **65.1%** of the cohort for follow-up.

![Test Set Evaluation](Model/Model_Artifacts/figures/08_test_evaluation.png)

### Risk Tier Stratification and Cumulative Gains (Test Set)

The calibrated probability cleanly separates students into three monotonically ordered risk groups:

| Risk Level | Students | Share of Cohort | Observed Depressed | Observed Depression Rate | Share of All Depressed Cases |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Low** | 312 | 34.9% | 40 | **12.8%** | 16.7% |
| **Medium** | 178 | 19.9% | 38 | **21.3%** | 15.8% |
| **High** | 403 | 45.1% | 162 | **40.2%** | **67.5%** |

From cumulative gains analysis, prioritizing just the **top 10%** highest-risk students captures **21.3%** of all depression cases (**2.13x lift** over random selection), and prioritizing the **top 30%** captures **52.5%** of all cases (**1.75x lift**).

![Risk Levels and Cumulative Gains](Model/Model_Artifacts/figures/09_risk_levels_and_gains.png)

---

## Model Explainability (SHAP)

Exact tree SHAP values were computed on the held-out test set in log-odds units to understand which factors drive predicted risk:

| Rank | Feature | Mean Absolute SHAP | Share of Total Attribution |
| :---: | :--- | ---: | ---: |
| 1 | `Relationship_status` | 0.7677 | 31.5% |
| 2 | `Gender` | 0.2458 | 10.1% |
| 3 | `CGPA` | 0.2173 | 8.9% |
| 4 | `Marital_status` | 0.2098 | 8.6% |
| 5 | `Cost_without_study` | 0.2059 | 8.4% |
| 6 | `Family_background` | 0.1655 | 6.8% |
| 7 | `Home_division` | 0.1373 | 5.6% |
| 8 | `friend_circle` | 0.1294 | 5.3% |

**Key directional patterns observed in the data:**

- **Higher predicted risk:** Being `Single` (+0.61 mean SHAP), having no `friend_circle` (+0.24), coming from a `Lower Middle class` background (+0.19), and `Unmarried` status (+0.13).
- **Lower predicted risk:** Being `In a Relationship` (-1.05), `Married` (-0.66), coming from a `Rich class` background (-0.36), residing from `Dhaka` (-0.19), and having a `friend_circle` (-0.09).
- **Zero-value flags:** `Semester_Zero_Flag` and `Cost_Zero_Flag` contribute virtually zero SHAP attribution (~0.0003), confirming that retaining these records did not distort predictions.

> Note: SHAP values measure statistical associations learned from this survey dataset, not causal mechanisms.

![Global SHAP Importance](Model/Model_Artifacts/figures/10_shap_global_importance.png)

---

## Fairness Audit and Limitations

To verify whether the screening tool treats student subgroups equitably at the `0.2006` threshold, recall, false positive rate, and selection rate were evaluated across `Gender`, `Family_background`, `Living_style`, and `Home_division`:

| Attribute | Subgroup Highlights (Test Set) | Recall Gap |
| :--- | :--- | ---: |
| **Gender** | Male recall: **96.4%** (selection rate 75.7%) vs. Female recall: **72.1%** (selection rate 56.3%), despite nearly identical prevalence (27.5% vs. 26.3%) | 0.243 |
| **Family_background** | Lower Middle: **89.7%**, Middle: **86.3%**, Rich: **50.0%** (Rich group has lower base prevalence at 18.4%) | 0.397 |
| **Living_style** | Bachelor: **83.8%** vs. Family: **82.7%** (well-balanced recall, though higher FPR for Bachelors: 67.0% vs. 48.0%) | 0.011 |
| **Home_division** | Ranges from **72.2%** (Sylhet) to **100.0%** (Chittagong), though small sample sizes (60 to 286 students per division) introduce variance | 0.278 |

![Fairness by Group](Model/Model_Artifacts/figures/13_fairness_by_group.png)

### Known Limitations and Recommended Next Steps

1. **Subgroup Recall Disparities:** Before real-world deployment, group-specific thresholds or fairness-constrained calibration should be explored—especially to close the 24.3 percentage-point recall gap between female and male students.
2. **Moderate Predictive Ceiling:** Demographic, financial, and academic variables alone provide useful triage signal (`ROC-AUC 0.719`), but lack behavioral, sleep, stress, or validated clinical questionnaire signals (such as PHQ-9).
3. **Geographic and Survey Scope:** The dataset reflects self-reported responses from a single country (Bangladesh) at a single point in time. Local validation is required before applying the model to other student populations.

---

## Repository Structure

```text
Student Depression Detection/
|-- Dataset/
|   `-- Student_Depression_Dataset.csv        # Raw dataset (4,464 rows, 13 columns)
|-- Model/
|   |-- Student_Depression_Risk_Model.ipynb   # Full reproducible modelling & evaluation notebook
|   `-- Model_Artifacts/
|       |-- catboost_depression_model.cbm     # Serialized tuned CatBoost model
|       |-- calibrator.joblib                 # Fitted Platt scaling calibrator
|       |-- model_config.json                 # Features, hyperparameters, seed, and thresholds
|       |-- inference.py                      # Standalone prediction module (predict_risk)
|       |-- model_card.md                     # Structured model documentation card
|       |-- evaluation_metrics.json           # Test metrics, bootstrap CIs, risk tiers, fairness gaps
|       |-- cv_benchmark.csv                  # 5-fold OOF benchmark results across 4 algorithms
|       |-- hyperparameter_search.csv         # Random search results for CatBoost
|       |-- shap_global_importance.csv        # Global mean absolute SHAP rankings
|       |-- shap_categorical_effects.csv      # Directional SHAP values by category level
|       |-- fairness_by_group.csv             # Subgroup recall, FPR, precision, and selection rates
|       |-- gains_table.csv                   # Cumulative gains and lift table
|       |-- oof_threshold_table.csv           # Full OOF precision/recall/F1/F2 threshold curve
|       |-- test_predictions.csv              # Test set records with calibrated risk scores and tiers
|       `-- figures/                          # 13 exported publication-ready figures (01 to 13)
|-- .gitignore
|-- LICENSE
`-- README.md
```

---

## Getting Started and Inference Usage

### 1. Clone the Repository and Install Dependencies

```bash
git clone https://github.com/NumiKun/Student-Depression-Detection.git
cd Student-Depression-Detection
pip install pandas numpy scikit-learn catboost lightgbm shap matplotlib seaborn joblib jupyter
```

### 2. Reproduce the Full Pipeline

Open and run all cells in `Model/Student_Depression_Risk_Model.ipynb`. Because all random generators are seeded with `SEED = 42`, re-running the notebook regenerates the exact metrics, artifacts, and figures stored in `Model/Model_Artifacts/`.

### 3. Run Standalone Predictions on New Student Data

You can score new records directly without opening the notebook by importing `predict_risk` from `Model/Model_Artifacts/inference.py` (pass the original dataset columns without `Depression` and `Health_condition`):

```python
import sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path("Model/Model_Artifacts")))
from inference import predict_risk

sample_students = pd.DataFrame([
    {
        "Gender": "Male",
        "Age": 22,
        "Family_background": "Lower Middle class",
        "Relationship_status": "Single",
        "Marital_status": "Unmarried",
        "Living_style": "Bachelor",
        "Current_semester": 8,
        "CGPA": 2.80,
        "friend_circle": "No",
        "Cost_without_study": 15000,
        "Home_division": "Rangpur",
    },
    {
        "Gender": "Female",
        "Age": 22,
        "Family_background": "Rich class",
        "Relationship_status": "In a Relationship",
        "Marital_status": "Married",
        "Living_style": "Family",
        "Current_semester": 4,
        "CGPA": 3.75,
        "friend_circle": "Yes",
        "Cost_without_study": 12000,
        "Home_division": "Dhaka",
    },
])

results = predict_risk(sample_students)
print(results)
```

Output columns returned by `predict_risk`:

- `risk_probability`: Calibrated depression risk probability between `0.0` and `1.0`.
- `risk_level`: Risk tier (`Low`, `Medium`, or `High`).
- `flag_for_screening`: Boolean indicating whether the student meets or exceeds the screening threshold (`0.2006`).

---

## License and Attribution

- **Code License:** This repository is released under the [MIT License](LICENSE) (Copyright (c) 2026 NumiKun). Anyone using, copying, or modifying this code must include the original copyright and license notice.
- **Dataset Attribution:** Original dataset sourced from Kaggle: [Student Depression Detection Dataset by M Khoirul Mustaqim](https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset).
