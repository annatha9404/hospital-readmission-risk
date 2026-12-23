"""End-to-end training, calibration, SHAP explainability, fairness audit, and cost-impact analysis."""

from __future__ import annotations

import json
import pathlib
import warnings

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.build_db import DB_PATH, build_database, load_sql_features
from src.models import (
    evaluate_predictions,
    fit_isotonic_calibrator,
    predict_pytorch_proba,
    train_pytorch_mlp,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

# Clinical best practice: exclude 'race' from predictive features; retain for fairness auditing
NUMERIC_FEATURES = [
    "age_midpoint",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
    "total_prior_visits",
    "labs_per_day",
    "meds_per_day",
    "procedures_per_day",
    "prior_encounter_count",
    "prior_avg_los",
    "prior_max_los",
    "prior_readmit_30d_count",
    "los_delta_from_prev",
    "distinct_diag_groups",
    "active_diabetes_drug_count",
    "med_dose_up_count",
    "med_dose_down_count",
    "med_dose_adjusted_count",
]

BINARY_FEATURES = [
    "is_emergency_admit",
    "admitted_from_er",
    "discharged_home",
    "discharged_home_health",
    "discharged_snf_rehab",
    "left_ama",
    "had_prior_inpatient",
    "a1c_measured",
    "a1c_elevated",
    "glucose_elevated",
    "med_changed_flag",
    "on_diabetes_med_flag",
    "has_circulatory_dx",
    "has_respiratory_dx",
    "has_diabetes_dx",
    "has_genitourinary_dx",
    "has_neoplasm_dx",
]

CATEGORICAL_FEATURES = [
    "gender",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "payer_code",
    "medical_specialty",
    "max_glu_serum",
    "a1c_result",
    "diag_1_group",
    "diag_2_group",
    "diag_3_group",
    "insulin_status",
    "metformin_status",
]

ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# CMS HRRP / AHRQ clinical cost-impact assumptions
READMISSION_COST_USD = 15_000.0
INTERVENTION_COST_USD = 1_000.0
INTERVENTION_RRR = 0.25  # Conservative 25% relative risk reduction from transitional care


def prepare_patient_grouped_splits(
    df: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create 70/15/15 train/val/test splits strictly grouped by patient_nbr (zero leakage)."""
    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    train_val_idx, test_idx = next(gss_outer.split(df, df["readmitted_30d"], df["patient_nbr"]))
    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # 15% / 85% = 0.17647 of train_val -> 15% of full cohort
    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=seed + 1)
    train_idx, val_idx = next(
        gss_inner.split(train_val_df, train_val_df["readmitted_30d"], train_val_df["patient_nbr"])
    )
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    # Hard leakage guards
    train_p = set(train_df["patient_nbr"])
    val_p = set(val_df["patient_nbr"])
    test_p = set(test_df["patient_nbr"])
    assert train_p.isdisjoint(val_p), "Patient leakage detected between train and val!"
    assert train_p.isdisjoint(test_p), "Patient leakage detected between train and test!"
    assert val_p.isdisjoint(test_p), "Patient leakage detected between val and test!"

    return train_df, val_df, test_df


def prepare_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure consistent dtypes for numeric, binary, and categorical columns."""
    out = df[ALL_FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype(str)
    for col in NUMERIC_FEATURES + BINARY_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out


def build_preprocessor() -> ColumnTransformer:
    """Build scikit-learn preprocessor fit strictly on training data."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )


def compute_business_impact(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    readmit_cost: float = READMISSION_COST_USD,
    intervention_cost: float = INTERVENTION_COST_USD,
    rrr: float = INTERVENTION_RRR,
) -> dict[str, object]:
    """Evaluate expected net savings across probability thresholds and nurse caseload tiers."""
    thresholds = np.linspace(0.05, 0.50, 91)
    curve_rows = []
    scale_to_10k = 10_000.0 / len(y_true)

    for thr in thresholds:
        flagged = y_prob >= thr
        n_flagged = int(flagged.sum())
        if n_flagged == 0:
            curve_rows.append(
                {
                    "threshold": float(thr),
                    "flagged_pct": 0.0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "net_savings_per_10k": 0.0,
                }
            )
            continue

        tp = int((flagged & (y_true == 1)).sum())
        prevented = tp * rrr
        gross_savings = prevented * readmit_cost
        total_cost = n_flagged * intervention_cost
        net_savings = (gross_savings - total_cost) * scale_to_10k

        curve_rows.append(
            {
                "threshold": float(thr),
                "flagged_pct": float(n_flagged / len(y_true)),
                "precision": float(tp / n_flagged),
                "recall": float(tp / max(int(y_true.sum()), 1)),
                "net_savings_per_10k": float(net_savings),
            }
        )

    curve_df = pd.DataFrame(curve_rows)
    best_row = curve_df.loc[curve_df["net_savings_per_10k"].idxmax()].to_dict()

    # Capacity-constrained nurse case-management tiers
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    base_rate = float(np.mean(y_true))
    tier_rows = []
    for frac in [0.05, 0.10, 0.15, 0.20, 0.25]:
        k = max(1, int(round(len(y_true) * frac)))
        tp = int(y_sorted[:k].sum())
        prec = tp / k
        rec = tp / max(int(y_true.sum()), 1)
        lift = prec / max(base_rate, 1e-9)
        net_10k = ((tp * rrr * readmit_cost) - (k * intervention_cost)) * scale_to_10k
        tier_rows.append(
            {
                "capacity_pct": int(round(frac * 100)),
                "patients_per_10k": int(round(frac * 10_000)),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "lift": round(lift, 2),
                "net_savings_per_10k": round(net_10k, 0),
            }
        )

    return {
        "assumptions": {
            "readmission_cost_usd": readmit_cost,
            "intervention_cost_usd": intervention_cost,
            "relative_risk_reduction": rrr,
            "theoretical_breakeven_prob": round(intervention_cost / (readmit_cost * rrr), 4),
        },
        "optimal_threshold": {
            "threshold": round(best_row["threshold"], 3),
            "flagged_pct": round(best_row["flagged_pct"], 4),
            "precision": round(best_row["precision"], 4),
            "recall": round(best_row["recall"], 4),
            "net_savings_per_10k": round(best_row["net_savings_per_10k"], 0),
        },
        "capacity_tiers": tier_rows,
        "curve_df": curve_df,
    }


def run_fairness_audit(
    test_df: pd.DataFrame,
    y_prob: np.ndarray,
    top_frac: float = 0.15,
) -> pd.DataFrame:
    """Audit ROC-AUC, true readmission rate, and top-15% high-risk flag rate across subgroups."""
    audit_df = test_df[["race", "gender", "age_bracket", "readmitted_30d"]].copy()
    audit_df["prob"] = y_prob

    # Coarse age buckets for stable clinical subgroup reporting
    def bucket_age(bracket: str) -> str:
        if bracket in {"[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)"}:
            return "Under 50"
        if bracket in {"[50-60)", "[60-70)"}:
            return "50-69"
        if bracket == "[70-80)":
            return "70-79"
        return "80+"

    audit_df["age_group"] = audit_df["age_bracket"].map(bucket_age)
    threshold = float(np.quantile(y_prob, 1.0 - top_frac))
    audit_df["flagged"] = (audit_df["prob"] >= threshold).astype(int)

    rows = []
    for attr in ["age_group", "gender", "race"]:
        for group_val, grp in audit_df.groupby(attr):
            if len(grp) < 100 or grp["readmitted_30d"].nunique() < 2:
                continue
            auc = float(roc_auc_score(grp["readmitted_30d"], grp["prob"]))
            pos = grp[grp["readmitted_30d"] == 1]
            tpr = float(pos["flagged"].mean()) if len(pos) > 0 else 0.0
            rows.append(
                {
                    "attribute": attr,
                    "subgroup": str(group_val),
                    "n": int(len(grp)),
                    "readmit_rate": round(float(grp["readmitted_30d"].mean()), 4),
                    "roc_auc": round(auc, 4),
                    "recall_at_top15pct": round(tpr, 4),
                    "flag_rate": round(float(grp["flagged"].mean()), 4),
                }
            )
    return pd.DataFrame(rows)


def save_plots(
    y_test: np.ndarray,
    preds_raw: dict[str, np.ndarray],
    preds_cal: dict[str, np.ndarray],
    lgb_model: lgb.LGBMClassifier,
    X_test_df: pd.DataFrame,
    business_res: dict[str, object],
    fairness_df: pd.DataFrame,
) -> None:
    """Generate and save 5 high-resolution clinical ML visualizations."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    palette = {
        "Logistic Regression": "#64748B",
        "PyTorch Residual MLP": "#7C3AED",
        "LightGBM": "#0284C7",
    }

    # 1. ROC & Precision-Recall Curves
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=180)
    for name, probs in preds_cal.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", lw=2.2, color=palette[name])

        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap_val = evaluate_predictions(y_test, probs)["pr_auc"]
        axes[1].plot(rec, prec, label=f"{name} (AP = {ap_val:.3f})", lw=2.2, color=palette[name])

    axes[0].plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.2, label="Random (AUC = 0.500)")
    axes[0].set_title("ROC Curve (Untouched Patient-Grouped Test Set)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", frameon=True)

    base_rate = float(np.mean(y_test))
    axes[1].axhline(base_rate, ls="--", color="#94A3B8", lw=1.2, label=f"Prevalence ({base_rate:.1%})")
    axes[1].set_title("Precision-Recall Curve (30-Day Readmission)", fontweight="bold")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision (PPV)")
    axes[1].set_ylim(0, 0.65)
    axes[1].legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_roc_pr_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Calibration Curves (Raw vs. Isotonic Calibrated)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=180)
    for ax, title, pred_dict in [
        (axes[0], "Before Calibration (Raw Model Probabilities)", preds_raw),
        (axes[1], "After Isotonic Calibration (Validation-Fit)", preds_cal),
    ]:
        ax.plot([0, 0.7], [0, 0.7], "--", color="#64748B", lw=1.2, label="Perfect Calibration")
        for name, probs in pred_dict.items():
            frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=10, strategy="quantile")
            brier = evaluate_predictions(y_test, probs)["brier_score"]
            ax.plot(
                mean_pred,
                frac_pos,
                marker="o",
                lw=2.0,
                color=palette[name],
                label=f"{name} (Brier = {brier:.4f})",
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Mean Predicted 30-Day Readmission Risk")
        ax.set_ylabel("Observed 30-Day Readmission Rate")
        ax.set_xlim(0, 0.65)
        ax.set_ylim(0, 0.65)
        ax.legend(loc="upper left", frameon=True, fontsize=9)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 3. SHAP Global Clinical Feature Importance (LightGBM on sample of test set)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_test_df), size=min(2500, len(X_test_df)), replace=False)
    X_shap = X_test_df.iloc[sample_idx]
    explainer = shap.TreeExplainer(lgb_model)
    shap_values = explainer.shap_values(X_shap)
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]
    elif shap_values.ndim == 3:
        shap_vals = shap_values[:, :, 1]
    else:
        shap_vals = shap_values

    mean_abs_shap = pd.Series(np.abs(shap_vals).mean(axis=0), index=X_shap.columns).sort_values(
        ascending=True
    )
    top15 = mean_abs_shap.tail(15)

    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=180)
    colors = ["#0284C7" if i >= 10 else "#38BDF8" for i in range(len(top15))]
    ax.barh(top15.index, top15.values, color=colors, edgecolor="none")
    ax.set_title("Top 15 Clinical Drivers of 30-Day Readmission (LightGBM Mean |SHAP|)", fontweight="bold")
    ax.set_xlabel("Mean |SHAP Value| (Impact on Log-Odds of 30-Day Readmission)")
    ax.set_ylabel("")
    for idx, val in enumerate(top15.values):
        ax.text(val + 0.002, idx, f"{val:.3f}", va="center", fontsize=8.5, color="#1E293B")
    ax.set_xlim(0, top15.max() * 1.15)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Business Cost-Impact & Nurse Caseload Capacity Curve
    curve_df: pd.DataFrame = business_res["curve_df"]  # type: ignore[assignment]
    tiers_df = pd.DataFrame(business_res["capacity_tiers"])  # type: ignore[arg-type]
    opt = business_res["optimal_threshold"]  # type: ignore[assignment]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=180)
    axes[0].plot(
        curve_df["threshold"] * 100,
        curve_df["net_savings_per_10k"] / 1_000.0,
        color="#0F766E",
        lw=2.4,
    )
    axes[0].axhline(0, ls="--", color="#94A3B8", lw=1.2)
    axes[0].axvline(
        opt["threshold"] * 100,  # type: ignore[index]
        ls=":",
        color="#DC2626",
        lw=1.8,
        label=(
            f"Optimal Cutoff = {opt['threshold']:.1%}\n"  # type: ignore[index]
            f"Net Savings = ${opt['net_savings_per_10k']:,.0f} / 10k discharges"  # type: ignore[index]
        ),
    )
    axes[0].set_title("Projected Net Savings vs. Risk Cutoff (CMS HRRP Model)", fontweight="bold")
    axes[0].set_xlabel("Calibrated 30-Day Readmission Risk Threshold (%)")
    axes[0].set_ylabel("Projected Net Savings per 10,000 Discharges ($K)")
    axes[0].legend(loc="lower right", frameon=True)

    x_pos = np.arange(len(tiers_df))
    bars = axes[1].bar(
        x_pos,
        tiers_df["net_savings_per_10k"] / 1_000.0,
        color=["#0284C7" if v > 0 else "#94A3B8" for v in tiers_df["net_savings_per_10k"]],
        width=0.58,
    )
    axes[1].axhline(0, ls="--", color="#64748B", lw=1.1)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([f"Top {p}%" for p in tiers_df["capacity_pct"]])
    axes[1].set_title("Net Savings & Lift by Nurse Caseload Capacity", fontweight="bold")
    axes[1].set_xlabel("Highest-Risk Discharge Tier Enrolled in Transitional Care")
    axes[1].set_ylabel("Projected Net Savings per 10,000 Discharges ($K)")
    for bar, lift_v, prec_v in zip(bars, tiers_df["lift"], tiers_df["precision"]):
        y_val = bar.get_height()
        offset = 8 if y_val >= 0 else -18
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            y_val + offset,
            f"{lift_v:.2f}x lift\n({prec_v:.0%} PPV)",
            ha="center",
            va="bottom" if y_val >= 0 else "top",
            fontsize=8.2,
            color="#0F172A",
        )
    ymin, ymax = axes[1].get_ylim()
    axes[1].set_ylim(ymin - 85, ymax + 55)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "business_cost_impact.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Subgroup Fairness / Equity Audit
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=180)
    attr_titles = [
        ("age_group", "By Age Group"),
        ("gender", "By Gender"),
        ("race", "By Race (Excluded from Model Inputs)"),
    ]
    overall_auc = float(roc_auc_score(y_test, preds_cal["LightGBM"]))

    for ax, (attr, title) in zip(axes, attr_titles):
        sub = fairness_df[fairness_df["attribute"] == attr].sort_values("roc_auc", ascending=True)
        y_idx = np.arange(len(sub))
        ax.barh(y_idx, sub["roc_auc"], color="#0284C7", alpha=0.88, height=0.55)
        ax.set_yticks(y_idx)
        ax.set_yticklabels(sub["subgroup"])
        ax.axvline(overall_auc, ls="--", color="#DC2626", lw=1.4, label=f"Overall ({overall_auc:.3f})")
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.set_xlabel("Test ROC-AUC")
        ax.set_xlim(0.50, 0.93)
        for idx, (val, n_val) in enumerate(zip(sub["roc_auc"], sub["n"])):
            ax.text(val + 0.008, idx, f"{val:.3f} (n={n_val:,})", va="center", fontsize=8.5)
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Clinical Equity Audit: Race-Free LightGBM Performance Across Patient Subgroups",
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "subgroup_fairness_audit.png", bbox_inches="tight")
    plt.close(fig)


def run_pipeline() -> dict[str, object]:
    """Execute the full SQL -> ML/PyTorch -> Calibration -> SHAP -> Business Impact pipeline."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not DB_PATH.exists():
        build_database()

    print("1. Loading leakage-free SQL feature matrix from SQLite...")
    df = load_sql_features(DB_PATH)
    train_df, val_df, test_df = prepare_patient_grouped_splits(df, seed=42)
    print(
        f"   Cohort: {len(df):,} eligible encounters ({df['patient_nbr'].nunique():,} patients) | "
        f"Train={len(train_df):,}, Val={len(val_df):,}, Test={len(test_df):,}"
    )

    X_train_raw = prepare_feature_frame(train_df)
    X_val_raw = prepare_feature_frame(val_df)
    X_test_raw = prepare_feature_frame(test_df)

    y_train = train_df["readmitted_30d"].to_numpy(dtype=int)
    y_val = val_df["readmitted_30d"].to_numpy(dtype=int)
    y_test = test_df["readmitted_30d"].to_numpy(dtype=int)

    # Fit dense preprocessor strictly on train fold
    preprocessor = build_preprocessor()
    X_train_mat = preprocessor.fit_transform(X_train_raw).astype(np.float32)
    X_val_mat = preprocessor.transform(X_val_raw).astype(np.float32)
    X_test_mat = preprocessor.transform(X_test_raw).astype(np.float32)
    print(f"   Encoded feature matrix shape: {X_train_mat.shape}")

    # --- Model 1: Logistic Regression ---
    print("2. Training Logistic Regression baseline...")
    lr = LogisticRegression(C=0.3, max_iter=1000, class_weight="balanced", random_state=42)
    lr.fit(X_train_mat, y_train)
    lr_val_raw = lr.predict_proba(X_val_mat)[:, 1]
    lr_test_raw = lr.predict_proba(X_test_mat)[:, 1]
    lr_cal = fit_isotonic_calibrator(lr_val_raw, y_val)
    lr_test_cal = lr_cal.transform(lr_test_raw)

    # --- Model 2: LightGBM (native categorical handling) ---
    print("3. Training LightGBM classifier with early stopping...")
    X_train_lgb = X_train_raw.copy()
    X_val_lgb = X_val_raw.copy()
    X_test_lgb = X_test_raw.copy()
    for col in CATEGORICAL_FEATURES:
        cats = pd.Categorical(X_train_lgb[col]).categories
        X_train_lgb[col] = pd.Categorical(X_train_lgb[col], categories=cats)
        X_val_lgb[col] = pd.Categorical(X_val_lgb[col], categories=cats)
        X_test_lgb[col] = pd.Categorical(X_test_lgb[col], categories=cats)

    lgb_model = lgb.LGBMClassifier(
        n_estimators=1200,
        learning_rate=0.025,
        num_leaves=31,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.5,
        reg_lambda=3.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_model.fit(
        X_train_lgb,
        y_train,
        eval_set=[(X_val_lgb, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    lgb_val_raw = lgb_model.predict_proba(X_val_lgb)[:, 1]
    lgb_test_raw = lgb_model.predict_proba(X_test_lgb)[:, 1]
    lgb_cal = fit_isotonic_calibrator(lgb_val_raw, y_val)
    lgb_test_cal = lgb_cal.transform(lgb_test_raw)

    # --- Model 3: PyTorch Residual MLP ---
    print("4. Training PyTorch Tabular Residual MLP...")
    pt_result = train_pytorch_mlp(
        X_train_mat,
        y_train,
        X_val_mat,
        y_val,
        epochs=30,
        batch_size=512,
        lr=1e-3,
        weight_decay=1e-3,
        patience=6,
        seed=42,
    )
    pt_val_raw = predict_pytorch_proba(pt_result.model, X_val_mat)
    pt_test_raw = predict_pytorch_proba(pt_result.model, X_test_mat)
    pt_cal = fit_isotonic_calibrator(pt_val_raw, y_val)
    pt_test_cal = pt_cal.transform(pt_test_raw)
    torch.save(pt_result.model.state_dict(), MODELS_DIR / "pytorch_readmission_mlp.pt")

    preds_raw = {
        "Logistic Regression": lr_test_raw,
        "PyTorch Residual MLP": pt_test_raw,
        "LightGBM": lgb_test_raw,
    }
    preds_cal = {
        "Logistic Regression": lr_test_cal,
        "PyTorch Residual MLP": pt_test_cal,
        "LightGBM": lgb_test_cal,
    }

    metrics_raw = {name: evaluate_predictions(y_test, p) for name, p in preds_raw.items()}
    metrics_cal = {name: evaluate_predictions(y_test, p) for name, p in preds_cal.items()}

    # --- Business Impact & Fairness Audit on Best Model (Calibrated LightGBM) ---
    print("5. Running SHAP explainability, business cost-impact, and clinical fairness audit...")
    business_res = compute_business_impact(y_test, lgb_test_cal)
    fairness_df = run_fairness_audit(test_df, lgb_test_cal, top_frac=0.15)
    fairness_df.to_csv(REPORTS_DIR / "fairness_audit.csv", index=False)

    save_plots(
        y_test=y_test,
        preds_raw=preds_raw,
        preds_cal=preds_cal,
        lgb_model=lgb_model,
        X_test_df=X_test_lgb,
        business_res=business_res,
        fairness_df=fairness_df,
    )

    summary = {
        "cohort": {
            "eligible_encounters": int(len(df)),
            "unique_patients": int(df["patient_nbr"].nunique()),
            "readmission_30d_rate": round(float(df["readmitted_30d"].mean()), 4),
            "train_encounters": int(len(train_df)),
            "val_encounters": int(len(val_df)),
            "test_encounters": int(len(test_df)),
            "test_patients": int(test_df["patient_nbr"].nunique()),
            "encoded_feature_dim": int(X_train_mat.shape[1]),
        },
        "pytorch_training": {
            "best_epoch": pt_result.best_epoch,
            "best_val_auc": round(pt_result.best_val_auc, 4),
        },
        "lightgbm_training": {
            "best_iteration": int(lgb_model.best_iteration_),
        },
        "test_metrics_raw": metrics_raw,
        "test_metrics_calibrated": metrics_cal,
        "business_impact": {
            "assumptions": business_res["assumptions"],
            "optimal_threshold": business_res["optimal_threshold"],
            "capacity_tiers": business_res["capacity_tiers"],
        },
        "fairness_audit": fairness_df.to_dict(orient="records"),
    }

    (REPORTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Untouched Test Set Results (Calibrated) ===")
    for name, m in metrics_cal.items():
        print(
            f"  {name:22s} | ROC-AUC: {m['roc_auc']:.4f} | PR-AUC: {m['pr_auc']:.4f} | "
            f"Brier: {m['brier_score']:.4f} | ECE: {m['ece']:.4f} | "
            f"Top-10% Lift: {m['lift_at_10pct']:.2f}x (PPV={m['precision_at_10pct']:.1%})"
        )
    opt = business_res["optimal_threshold"]
    print(
        f"\nOptimal CMS HRRP Threshold (LightGBM): {opt['threshold']:.1%} "
        f"({opt['flagged_pct']:.1%} flagged) -> Projected Net Savings: "
        f"${opt['net_savings_per_10k']:,.0f} per 10,000 discharges"
    )
    return summary


if __name__ == "__main__":
    run_pipeline()
