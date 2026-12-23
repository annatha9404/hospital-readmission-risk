# Hospital 30-Day Readmission Risk & Cost-Impact Engine

An end-to-end clinical data science pipeline combining **normalized relational SQL feature engineering**, **patient-grouped validation**, **calibrated ML & PyTorch deep learning**, **SHAP explainability**, **subgroup equity auditing**, and **CMS HRRP cost-savings optimization** on **101,766 real U.S. hospital encounters**.

> **Clinical Problem:** Under the CMS Hospital Readmissions Reduction Program (HRRP), preventable 30-day inpatient readmissions cost hospitals ~$15,000 per episode plus reimbursement penalties. Because care-coordination nurses can only intervene on a fraction of discharges, hospitals need **well-calibrated risk probabilities**—not just raw classifier scores—to prioritize transitional care where net clinical and financial benefit is highest.

---

## Architecture & Pipeline

```text
UCI Raw CSVs (101,766 encounters, 130 US hospitals)
        │
        ▼
[1. Normalized Relational SQLite DB]  (sql/schema.sql, src/build_db.py)
   ├── patients (71,518)
   ├── encounters (101,766)
   ├── encounter_diagnoses (303,496 ICD-9 rows → 9 clinical groups)
   ├── encounter_medications (120,054 active antidiabetic prescriptions)
   └── dim_admission_type / dim_discharge_disposition / dim_admission_source
        │
        ▼
[2. Leakage-Free SQL Feature Engineering]  (sql/build_features.sql)
   ├── Excludes expired & hospice discharges (2,423 encounters removed → 99,343 eligible)
   ├── CTE + Window Functions (ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
   │     prior_encounter_count, prior_avg_los, prior_max_los, prior_readmit_30d_count, los_delta
   └── Clinical utilization ratios, comorbidity flags, and medication dose-change counts
        │
        ▼
[3. Patient-Grouped 70/15/15 Split]  (zero patient_nbr overlap across train/val/test)
   └── Race excluded from predictive features (retained strictly for post-hoc equity audit)
        │
        ▼
[4. Modeling & Validation-Fit Isotonic Calibration]  (src/models.py, src/train_and_evaluate.py)
   ├── Logistic Regression (interpretable linear baseline)
   ├── PyTorch Residual Tabular MLP (BatchNorm + SiLU + Dropout + AdamW + Early Stopping)
   └── LightGBM (native categorical splits + L1/L2 regularization + Early Stopping)
        │
        ▼
[5. Clinical Explainability, Equity Audit & CMS HRRP Cost Optimization]
```

---

## Key Results (Untouched Patient-Grouped Test Set: 14,851 Encounters / 10,499 Patients)

| Model (Isotonic Calibrated) | ROC-AUC | PR-AUC | Brier Score | ECE | Top-10% PPV | Top-10% Recall | Top-10% Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(Baseline)* | 0.6686 | 0.2114 | 0.0947 | 0.0050 | 26.3% | 23.6% | 2.36x |
| **PyTorch Residual MLP** *(Deep Learning)* | **0.6770** | 0.2255 | 0.0938 | 0.0059 | 27.9% | 25.1% | 2.51x |
| **LightGBM** *(Gradient Boosting)* | 0.6766 | **0.2311** | **0.0933** | 0.0065 | **28.0%** | **25.2%** | **2.52x** |

*Test-set 30-day readmission prevalence: **11.1%** (full eligible cohort: **11.39%** across 99,343 encounters).*

### 1. Model Discrimination (ROC & Precision-Recall)
Both **LightGBM** and the **PyTorch Residual MLP** outperform the linear baseline across ranking and precision-recall, capturing **25.2% of all 30-day readmissions within the top 10% highest-risk discharges** (2.52x lift over random selection).

![ROC and Precision-Recall Curves](reports/figures/model_roc_pr_curves.png)

### 2. Probability Calibration (Why Calibration Matters for Clinical Decisions)
Class-weighted models (`Logistic Regression` with `class_weight="balanced"` and `PyTorch MLP` with `pos_weight`) preserve ranking signal under class imbalance but severely over-predict raw probabilities (**Brier 0.2255 / ECE 0.3537** for Logistic Regression; **Brier 0.1452 / ECE 0.2050** for PyTorch MLP). Fitting **post-hoc Isotonic Calibration** strictly on the held-out validation fold snaps all models onto the reliability diagonal (**ECE < 0.007**, **Brier 0.0933–0.0947**), enabling valid cost-benefit cutoffs.

![Calibration Reliability Diagrams](reports/figures/calibration_curves.png)

### 3. Clinical Explainability (LightGBM SHAP)
SHAP analysis confirms clinically intuitive readmission drivers—including **discharge disposition** (home vs. skilled nursing/rehab/home health), **prior inpatient admissions**, **primary ICD-9 diagnosis group**, **payer mix**, and **SQL-engineered longitudinal patient history** (`prior_encounter_count` and `prior_avg_los`).

![Top 15 Clinical Drivers via SHAP](reports/figures/shap_feature_importance.png)

### 4. CMS HRRP Business Cost-Impact & Nurse Caseload Capacity
Using conservative AHRQ/CMS benchmarks (**$15,000** per acute 30-day readmission, **$1,000** per transitional-care intervention bundle, **25%** relative risk reduction):

* **Optimal Risk Cutoff:** Flagging discharges with **≥22.0% calibrated risk** (~4.2% of discharges; **38.6% PPV**) yields **$189,381 in projected net savings per 10,000 discharges**.
* **Capacity-Constrained Care Teams:** Enrolling the **top 5%** highest-risk discharges achieves **3.27x lift** (36.3% PPV, **$181,469** net savings per 10k), and the **top 10%** tier remains net-positive (**2.52x lift**, **$50,502** net savings per 10k), whereas expanding past 15% without lowering intervention cost erodes net ROI.

![Business Cost Impact and Capacity Curve](reports/figures/business_cost_impact.png)

### 5. Clinical Equity Audit (Race-Free Risk Model)
Following modern clinical AI governance practices, `race` is **excluded from model inputs** and audited post-hoc across protected and clinical subgroups. Performance remains consistent across **Female (0.679 AUC)** vs. **Male (0.675 AUC)** and **Caucasian (0.675 AUC)** vs. **African American (0.669 AUC)** cohorts, while highlighting slightly lower discrimination in **80+ elderly patients (0.644 AUC)** where baseline clinical complexity is highest—an important operational consideration for geriatric care teams.

![Subgroup Clinical Equity Audit](reports/figures/subgroup_fairness_audit.png)

---

## Methodological Safeguards (Avoiding Common Healthcare ML Pitfalls)

1. **Clinical Outcome Filtering:** Encounters ending in death or hospice (`discharge_disposition_id` in `{11, 13, 14, 19, 20, 21}`) are excluded via SQL dimension table flags since those patients cannot experience an acute hospital readmission.
2. **Zero Temporal/Target Leakage in SQL:** Longitudinal history features (`prior_encounter_count`, `prior_avg_los`, `prior_readmit_30d_count`) use strict SQL window bounds (`ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`) ordered by `encounter_id`.
3. **Zero Patient Leakage Across Splits:** All train/validation/test splits use `GroupShuffleSplit` on `patient_nbr`, verified by automated assertions and unit tests so the same patient never appears in both training and evaluation folds.

---

## Repository Structure

```text
├── sql/
│   ├── schema.sql               # Normalized 7-table relational schema + indexes
│   └── build_features.sql       # CTE + window-function SQL feature engineering
├── src/
│   ├── download_data.py         # Automated UCI dataset downloader
│   ├── build_db.py              # ETL loader & ICD-9 clinical grouping
│   ├── models.py                # PyTorch Residual MLP, calibration & evaluation helpers
│   └── train_and_evaluate.py    # End-to-end training, SHAP, equity & CMS HRRP cost analysis
├── tests/
│   └── test_pipeline.py         # Unit & leakage-integrity tests (pytest)
├── reports/
│   ├── metrics.json             # Full reproducible metrics artifact
│   ├── fairness_audit.csv       # Subgroup equity metrics table
│   └── figures/                 # Generated high-DPI charts
├── requirements.txt
└── pyproject.toml
```

---

## How to Run

```bash
# 1. Create environment and install dependencies
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. Download UCI dataset, build SQLite database, and run full modeling pipeline
python -m src.download_data
python -m src.build_db
python -m src.train_and_evaluate

# 3. Run automated data-integrity & leakage tests
pytest -v
```

---

## Data Source & Attribution

Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records*. BioMed Research International. Dataset hosted by the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008).
