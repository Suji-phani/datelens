"""Leak-free real-dataset ingestion and benchmarks reading cleaned Columbia & Stanford HCMST CSVs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight

from ml.clean_data import (
    CLEAN_COLUMBIA_PATH,
    CLEAN_HCMST_PATH,
    CLEANING_REPORT_PATH,
    RAW_COLUMBIA_PATH,
    RAW_HCMST_PATH,
    clean_columbia,
    clean_stanford_hcmst,
)


def _compute_ece_simple(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(np.mean(y_prob[mask])) - float(np.mean(y_true[mask])))
    return float(ece)


def _harrell_c_index(durations: np.ndarray, events: np.ndarray, risk_scores: np.ndarray) -> float:
    dur = np.asarray(durations, dtype=float)
    ev = np.asarray(events, dtype=int)
    risk = np.asarray(risk_scores, dtype=float)
    concordant = 0.0
    permissible = 0.0
    for i in np.where(ev == 1)[0]:
        comparable = (dur > dur[i]) | ((dur == dur[i]) & (ev == 0))
        comparable[i] = False
        if not np.any(comparable):
            continue
        r_j = risk[comparable]
        permissible += len(r_j)
        concordant += float(np.sum(risk[i] > r_j)) + 0.5 * float(np.sum(risk[i] == r_j))
    return float(concordant / permissible) if permissible > 0 else 0.5


def load_columbia_clean(path: Path = CLEAN_COLUMBIA_PATH) -> pd.DataFrame | None:
    """Load cleaned 21-column Columbia dataset (auto-runs clean_columbia if raw file exists)."""
    if not path.exists():
        if RAW_COLUMBIA_PATH.exists():
            clean_columbia(RAW_COLUMBIA_PATH, path)
        else:
            return None
    return pd.read_csv(path)


def load_stanford_hcmst_clean(path: Path = CLEAN_HCMST_PATH) -> pd.DataFrame | None:
    """Load cleaned 10-column Stanford HCMST dataset (auto-runs clean_stanford_hcmst if raw file exists)."""
    if not path.exists():
        if RAW_HCMST_PATH.exists():
            clean_stanford_hcmst(RAW_HCMST_PATH, path)
        else:
            return None
    df = pd.read_csv(path)
    df["log_prior_years"] = np.log1p(np.maximum(0.0, df["how_long_relationship"]))
    return df


def _load_cleaning_report() -> dict[str, Any]:
    if CLEANING_REPORT_PATH.exists():
        try:
            return json.loads(CLEANING_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _add_mutual_interaction_features(
    X_imputed: np.ndarray,
    col_names: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Derive reciprocity_gap, mutual_like, mutual_shar strictly AFTER train-only imputation."""
    idx = {name: i for i, name in enumerate(col_names)}
    if "like" not in idx or "like_o" not in idx or "shar" not in idx or "shar_o" not in idx:
        return X_imputed, list(col_names)
    recip_gap = np.abs(X_imputed[:, idx["like"]] - X_imputed[:, idx["like_o"]])[:, None]
    mutual_like = (0.5 * (X_imputed[:, idx["like"]] + X_imputed[:, idx["like_o"]]))[:, None]
    mutual_shar = (0.5 * (X_imputed[:, idx["shar"]] + X_imputed[:, idx["shar_o"]]))[:, None]
    return (
        np.hstack([X_imputed, recip_gap, mutual_like, mutual_shar]),
        list(col_names) + ["reciprocity_gap", "mutual_like", "mutual_shar"],
    )


def evaluate_columbia_benchmark(path: Path = CLEAN_COLUMBIA_PATH) -> dict[str, Any]:
    """Evaluate DateLens classifier on cleaned Columbia Speed Dating with wave-grouped, leak-free splits."""
    df = load_columbia_clean(path)
    if df is None or len(df) < 500:
        return {"available": False, "source": "Columbia Speed Dating (not available)"}

    # Split strictly by speed-dating event wave (21 waves) -> zero Person A or Person B dyadic leakage
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(gss.split(df, df["match"], groups=df["wave"]))

    mutual_base_cols = [
        "attr",
        "sinc",
        "intel",
        "fun",
        "amb",
        "shar",
        "like",
        "prob",
        "int_corr",
        "attr_o",
        "sinc_o",
        "fun_o",
        "amb_o",
        "shar_o",
        "like_o",
        "prob_o",
    ]
    self_base_cols = ["attr", "sinc", "intel", "fun", "amb", "shar", "like", "prob", "int_corr"]

    def _fit_eval(feat_cols: list[str], target_col: str, add_mutual: bool) -> dict[str, Any]:
        # Fit SimpleImputer strictly on train fold
        imputer = SimpleImputer(strategy="median")
        X_tr_imp = imputer.fit_transform(df.iloc[tr_idx][feat_cols])
        X_te_imp = imputer.transform(df.iloc[te_idx][feat_cols])

        if add_mutual:
            X_tr_aug, full_names = _add_mutual_interaction_features(X_tr_imp, feat_cols)
            X_te_aug, _ = _add_mutual_interaction_features(X_te_imp, feat_cols)
        else:
            X_tr_aug, X_te_aug, full_names = X_tr_imp, X_te_imp, list(feat_cols)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr_aug)
        X_te = scaler.transform(X_te_aug)
        y_tr = df.iloc[tr_idx][target_col].to_numpy(dtype=int)
        y_te = df.iloc[te_idx][target_col].to_numpy(dtype=int)

        gbdt = CalibratedClassifierCV(
            HistGradientBoostingClassifier(
                max_depth=4,
                max_iter=120,
                learning_rate=0.06,
                min_samples_leaf=24,
                random_state=42,
            ),
            cv=3,
            method="sigmoid",
        ).fit(X_tr, y_tr)
        lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(X_tr, y_tr)
        p_te = np.clip(
            0.65 * gbdt.predict_proba(X_te)[:, 1] + 0.35 * lr.predict_proba(X_te)[:, 1],
            1e-6,
            1 - 1e-6,
        )

        coefs = sorted(
            [{"feature": f, "lr_coef": round(float(c), 4)} for f, c in zip(full_names, lr.coef_[0])],
            key=lambda item: -abs(item["lr_coef"]),
        )
        return {
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "n_features": len(full_names),
            "positive_rate": round(float(np.mean(y_te)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, p_te)), 4),
            "pr_auc": round(float(average_precision_score(y_te, p_te)), 4),
            "brier_score": round(float(brier_score_loss(y_te, p_te)), 4),
            "ece": round(_compute_ece_simple(y_te, p_te), 4),
            "top_drivers": coefs[:6],
        }

    report = _load_cleaning_report().get("columbia_speed_dating", {})
    return {
        "available": True,
        "dataset_name": "Columbia Business School Speed Dating Experiment (Fisman et al.)",
        "file": "data/processed/columbia_clean.csv",
        "raw_shape": report.get("raw_shape", [8378, 195]),
        "clean_shape": [int(df.shape[0]), int(df.shape[1])],
        "n_interactions": int(len(df)),
        "n_unique_participants": int(df["iid"].nunique()),
        "n_waves": int(df["wave"].nunique()),
        "split_strategy": "GroupShuffleSplit by event wave (zero dyadic person leakage) + train-only SimpleImputer/StandardScaler",
        "mutual_match_task": _fit_eval(mutual_base_cols, "match", add_mutual=True),
        "self_decision_task": _fit_eval(self_base_cols, "dec", add_mutual=False),
    }


def evaluate_stanford_hcmst_benchmark(path: Path = CLEAN_HCMST_PATH) -> dict[str, Any]:
    """Evaluate Cox PH survival strictly on cleaned Stanford HCMST (no parental_approval, train-only imputer)."""
    df = load_stanford_hcmst_clean(path)
    if df is None or len(df) < 300:
        return {"available": False, "source": "Stanford HCMST (not available)"}

    h_feats = [
        "relationship_quality",
        "log_prior_years",
        "married",
        "coresident",
        "met_online",
        "same_party",
        "same_religion",
    ]
    h_tr, h_te = train_test_split(
        df,
        test_size=0.25,
        random_state=42,
        stratify=df["event_ended"],
    )
    prep_all = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    X_tr = prep_all.fit_transform(h_tr[h_feats])
    X_te = prep_all.transform(h_te[h_feats])

    ph = PHReg(
        h_tr["followup_days"].to_numpy(dtype=float),
        X_tr,
        status=h_tr["event_ended"].to_numpy(dtype=int),
        ties="breslow",
    ).fit()
    c_index_all = _harrell_c_index(
        h_te["followup_days"].to_numpy(dtype=float),
        h_te["event_ended"].to_numpy(dtype=int),
        X_te @ ph.params,
    )

    # Unmarried dating cohort (closest analog to DateLens users)
    unmar = df[df["married"] == 0].reset_index(drop=True)
    u_feats = [f for f in h_feats if f != "married"]
    u_tr, u_te = train_test_split(
        unmar,
        test_size=0.25,
        random_state=42,
        stratify=unmar["event_ended"],
    )
    prep_u = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    Xu_tr = prep_u.fit_transform(u_tr[u_feats])
    Xu_te = prep_u.transform(u_te[u_feats])

    ph_u = PHReg(
        u_tr["followup_days"].to_numpy(dtype=float),
        Xu_tr,
        status=u_tr["event_ended"].to_numpy(dtype=int),
        ties="breslow",
    ).fit()
    c_index_unmar = _harrell_c_index(
        u_te["followup_days"].to_numpy(dtype=float),
        u_te["event_ended"].to_numpy(dtype=int),
        Xu_te @ ph_u.params,
    )

    def _km_1y_2y(sub: pd.DataFrame) -> tuple[float, float]:
        sf = SurvfuncRight(sub["followup_days"].to_numpy(dtype=float), sub["event_ended"].to_numpy(dtype=int))
        times = np.concatenate([[0.0], sf.surv_times])
        probs = np.concatenate([[1.0], sf.surv_prob])
        return (
            round(float(np.interp(365.0, times, probs)), 4),
            round(float(np.interp(730.0, times, probs)), 4),
        )

    km_unmar_1y, km_unmar_2y = _km_1y_2y(unmar)
    early_unmar = unmar[unmar["how_long_relationship"] <= 2.0]
    km_early_1y, km_early_2y = _km_1y_2y(early_unmar)

    hazard_ratios = [
        {
            "feature": f,
            "coef": round(float(b), 4),
            "hazard_ratio": round(float(np.exp(b)), 3),
        }
        for f, b in zip(h_feats, ph.params)
    ]

    report = _load_cleaning_report().get("stanford_hcmst", {})
    return {
        "available": True,
        "dataset_name": "Stanford How Couples Meet and Stay Together (HCMST Waves 1–3, Rosenfeld et al.)",
        "file": "data/processed/hcmst_clean.csv",
        "raw_shape": report.get("raw_shape", [4002, 387]),
        "clean_shape": [int(df.shape[0]), 10],
        "split_strategy": "Stratified 75/25 split + train-only SimpleImputer/StandardScaler (parental_approval dropped)",
        "n_couples_followed": int(len(df)),
        "n_breakups": int(df["event_ended"].sum()),
        "all_couples_c_index": round(c_index_all, 4),
        "unmarried_cohort": {
            "n_couples": int(len(unmar)),
            "n_breakups": int(unmar["event_ended"].sum()),
            "c_index": round(c_index_unmar, 4),
            "km_survival_1y": km_unmar_1y,
            "km_survival_2y": km_unmar_2y,
        },
        "early_dating_cohort_under_2y": {
            "n_couples": int(len(early_unmar)),
            "n_breakups": int(early_unmar["event_ended"].sum()),
            "km_survival_1y": km_early_1y,
            "km_survival_2y": km_early_2y,
        },
        "cox_hazard_ratios": hazard_ratios,
    }


def extract_real_empirical_priors(
    columbia_path: Path = CLEAN_COLUMBIA_PATH,
    hcmst_path: Path = CLEAN_HCMST_PATH,
) -> dict[str, Any]:
    """Extract empirical survival & behavioral covariance priors from cleaned processed datasets."""
    priors: dict[str, Any] = {
        "has_columbia": False,
        "has_hcmst": False,
        "hcmst_quality_log_hr": -0.55,
        "hcmst_early_surv_1y": 0.62,
        "hcmst_early_surv_2y": 0.48,
        "columbia_scaled_df": None,
    }

    hcm = load_stanford_hcmst_clean(hcmst_path)
    if hcm is not None and len(hcm) >= 300:
        unmar = hcm[hcm["married"] == 0]
        early = unmar[unmar["how_long_relationship"] <= 2.0]
        if len(early) >= 50:
            sf = SurvfuncRight(early["followup_days"].to_numpy(float), early["event_ended"].to_numpy(int))
            times = np.concatenate([[0.0], sf.surv_times])
            probs = np.concatenate([[1.0], sf.surv_prob])
            priors["hcmst_early_surv_1y"] = float(np.interp(365.0, times, probs))
            priors["hcmst_early_surv_2y"] = float(np.interp(730.0, times, probs))

        rq_std = (unmar["relationship_quality"] - unmar["relationship_quality"].mean()) / max(
            1e-6, unmar["relationship_quality"].std()
        )
        ph_q = PHReg(
            unmar["followup_days"].to_numpy(float),
            rq_std.to_numpy(float)[:, None],
            status=unmar["event_ended"].to_numpy(int),
            ties="breslow",
        ).fit()
        priors["hcmst_quality_log_hr"] = float(np.clip(ph_q.params[0], -1.2, -0.2))
        priors["has_hcmst"] = True

    col = load_columbia_clean(columbia_path)
    if col is not None and len(col) >= 500:
        # Use only complete rows for empirical trait sampling (no global imputation needed)
        complete = col.dropna(subset=["attr", "sinc", "like", "fun", "shar", "int_corr", "like_o"])

        def _to_5(s: pd.Series) -> pd.Series:
            return (1.0 + 4.0 * np.clip(s / 10.0, 0.0, 1.0)).astype(float)

        recip_gap = (complete["like"] - complete["like_o"]).abs()
        scaled = pd.DataFrame(
            {
                "mean_spark": _to_5(complete["attr"]),
                "mean_safety": _to_5(complete["sinc"]),
                "mean_energy": _to_5(0.55 * complete["like"] + 0.45 * complete["fun"]),
                "values_alignment": _to_5(
                    0.75 * complete["shar"] + 0.25 * (5.0 + 5.0 * np.clip(complete["int_corr"], -1.0, 1.0))
                ),
                "reciprocity_ratio": np.clip(1.0 - (recip_gap / 7.0), 0.05, 0.98).astype(float),
                "columbia_match": complete["match"].astype(int),
                "columbia_dec": complete["dec"].astype(int),
            }
        ).reset_index(drop=True)
        priors["columbia_scaled_df"] = scaled
        priors["has_columbia"] = True

    return priors
