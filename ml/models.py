"""Global ML models: calibrated Health/Fit ensemble with exact Shapley attributions + Cox PH survival."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.duration.hazard_regression import PHReg

from ml.schema import CENSOR_HORIZON_DAYS, FEATURE_NAMES, FEATURE_SPEC_MAP, SURVIVAL_HORIZONS_DAYS, clamp_features


def _to_feature_matrix(X: pd.DataFrame | np.ndarray | Sequence[Mapping[str, float]]) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        return X[list(FEATURE_NAMES)].to_numpy(dtype=float)
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _logit(p: np.ndarray | float) -> np.ndarray | float:
    clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


class HealthFitModel:
    """Blended calibrated HGB + Logistic Regression classifier with exact Shapley explanations."""

    def __init__(self, gbdt_weight: float = 0.65, random_state: int = 42) -> None:
        self.gbdt_weight = gbdt_weight
        self.lr_weight = 1.0 - gbdt_weight
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.gbdt = CalibratedClassifierCV(
            HistGradientBoostingClassifier(
                max_depth=4,
                max_iter=120,
                learning_rate=0.07,
                min_samples_leaf=24,
                l2_regularization=1.0,
                random_state=random_state,
            ),
            cv=3,
            method="sigmoid",
        )
        # Drop exact linear combination column for LR stability while keeping it for GBDT
        self._gap_idx = FEATURE_NAMES.index("spark_vs_safety_gap")
        self._lr_mask = np.array([i != self._gap_idx for i in range(len(FEATURE_NAMES))])
        self.lr = LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)
        self.background_std: np.ndarray | None = None
        self.base_logit: float = 0.0

    def fit(self, X: pd.DataFrame | np.ndarray, y: np.ndarray) -> "HealthFitModel":
        X_mat = _to_feature_matrix(X)
        y_arr = np.asarray(y, dtype=int)
        X_std = self.scaler.fit_transform(X_mat)
        self.gbdt.fit(X_std, y_arr)
        self.lr.fit(X_std[:, self._lr_mask], y_arr)

        # Deterministic background sample of 8 representative records for fast exact Shapley
        rng = np.random.default_rng(self.random_state)
        pos_idx = np.where(y_arr == 1)[0]
        neg_idx = np.where(y_arr == 0)[0]
        n_pos = min(4, len(pos_idx))
        n_neg = min(4, len(neg_idx))
        chosen = np.concatenate(
            [
                rng.choice(pos_idx, size=n_pos, replace=False),
                rng.choice(neg_idx, size=n_neg, replace=False),
            ]
        )
        self.background_std = X_std[chosen].copy()
        bg_logits = _logit(self._predict_proba_from_std(self.background_std))
        self.base_logit = float(np.mean(bg_logits))
        return self

    def transform_std(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.scaler.transform(_to_feature_matrix(X))

    def _predict_proba_from_std(self, X_std: np.ndarray) -> np.ndarray:
        p_gbdt = self.gbdt.predict_proba(X_std)[:, 1]
        p_lr = self.lr.predict_proba(X_std[:, self._lr_mask])[:, 1]
        p = self.gbdt_weight * p_gbdt + self.lr_weight * p_lr
        return np.clip(p, 1e-6, 1.0 - 1e-6)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_std = self.transform_std(X)
        return self._predict_proba_from_std(X_std)

    def predict_logit(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return np.asarray(_logit(self.predict_proba(X)), dtype=float)

    def explain(self, x_features: Mapping[str, float], n_antithetic_pairs: int = 2) -> dict[str, Any]:
        """Compute batched antithetic Shapley values in log-odds space summing exactly to logit - base_logit."""
        assert self.background_std is not None, "Model must be fitted before calling explain()"
        clamped = clamp_features(x_features)
        x_raw = np.array([[clamped[name] for name in FEATURE_NAMES]], dtype=float)
        x_std = self.scaler.transform(x_raw)[0]
        d = len(FEATURE_NAMES)
        bg = self.background_std
        k_bg = bg.shape[0]

        rng = np.random.default_rng(12345)
        orders: list[np.ndarray] = []
        for _ in range(n_antithetic_pairs):
            perm = rng.permutation(d)
            orders.append(perm)
            orders.append(perm[::-1])

        n_orders = len(orders)
        # Build all coalition transitions in one batch: n_orders * k_bg * (d + 1)
        batch_rows = np.empty((n_orders * k_bg * (d + 1), d), dtype=float)
        cursor = 0
        for perm in orders:
            for b_idx in range(k_bg):
                cur = bg[b_idx].copy()
                batch_rows[cursor] = cur
                cursor += 1
                for feat_idx in perm:
                    cur = cur.copy()
                    cur[feat_idx] = x_std[feat_idx]
                    batch_rows[cursor] = cur
                    cursor += 1

        logits = np.asarray(_logit(self._predict_proba_from_std(batch_rows)), dtype=float)
        logits = logits.reshape(n_orders, k_bg, d + 1)

        phi = np.zeros(d, dtype=float)
        for o_idx, perm in enumerate(orders):
            diffs = logits[o_idx, :, 1:] - logits[o_idx, :, :-1]  # shape (k_bg, d)
            mean_diffs = diffs.mean(axis=0)
            for step, feat_idx in enumerate(perm):
                phi[feat_idx] += mean_diffs[step]
        phi /= float(n_orders)

        pred_prob = float(self._predict_proba_from_std(x_std.reshape(1, -1))[0])
        pred_logit = float(_logit(pred_prob))

        return {
            "probability": pred_prob,
            "logit": pred_logit,
            "base_logit": self.base_logit,
            "shap_values": {FEATURE_NAMES[i]: float(phi[i]) for i in range(d)},
        }

    def global_importance(self, X_sample: pd.DataFrame, max_rows: int = 80) -> list[dict[str, Any]]:
        subset = X_sample.iloc[: min(max_rows, len(X_sample))]
        totals = np.zeros(len(FEATURE_NAMES), dtype=float)
        for _, row in subset.iterrows():
            exp = self.explain(row.to_dict(), n_antithetic_pairs=1)
            for i, name in enumerate(FEATURE_NAMES):
                totals[i] += abs(exp["shap_values"][name])
        totals /= max(1, len(subset))
        ranked = sorted(
            [
                {
                    "feature": FEATURE_NAMES[i],
                    "label": FEATURE_SPEC_MAP[FEATURE_NAMES[i]].label,
                    "mean_abs_shap": round(float(totals[i]), 4),
                }
                for i in range(len(FEATURE_NAMES))
            ],
            key=lambda item: -item["mean_abs_shap"],
        )
        return ranked


class SustainabilitySurvivalModel:
    """Cox Proportional Hazards survival model predicting relationship longevity & hazard drivers."""

    # Exclude exact linear combination `spark_vs_safety_gap`; add nonlinear excess gap term instead
    BASE_COLS: tuple[str, ...] = tuple(
        name for name in FEATURE_NAMES if name != "spark_vs_safety_gap"
    )

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.params: np.ndarray = np.zeros(len(self.BASE_COLS) + 1)
        self.cov: np.ndarray = np.eye(len(self.BASE_COLS) + 1) * 0.05
        self.base_times: np.ndarray = np.array([0.0, 730.0])
        self.base_cum_haz: np.ndarray = np.array([0.0, 1.4])
        self.design_names: tuple[str, ...] = self.BASE_COLS + ("excess_spark_gap",)

    def _build_design(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        mat = _to_feature_matrix(X)
        idx_map = {name: i for i, name in enumerate(FEATURE_NAMES)}
        base_idx = [idx_map[name] for name in self.BASE_COLS]
        base_mat = mat[:, base_idx]
        gap = mat[:, idx_map["spark_vs_safety_gap"]]
        excess_gap = np.maximum(0.0, gap).reshape(-1, 1)
        return np.hstack([base_mat, excess_gap])

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        durations: np.ndarray,
        events: np.ndarray,
    ) -> "SustainabilitySurvivalModel":
        design = self._build_design(X)
        design_std = self.scaler.fit_transform(design)
        dur = np.asarray(durations, dtype=float)
        ev = np.asarray(events, dtype=int)

        res = PHReg(dur, design_std, status=ev, ties="breslow").fit()
        self.params = np.asarray(res.params, dtype=float)
        try:
            cov = np.asarray(res.cov_params(), dtype=float)
            if not np.all(np.isfinite(cov)):
                cov = np.eye(len(self.params)) * 0.04
        except Exception:
            cov = np.eye(len(self.params)) * 0.04
        self.cov = cov

        times, cum_haz, _ = res.baseline_cumulative_hazard[0]
        self.base_times = np.concatenate([[0.0], np.asarray(times, dtype=float)])
        self.base_cum_haz = np.concatenate([[0.0], np.asarray(cum_haz, dtype=float)])
        return self

    def _baseline_h0(self, t_days: np.ndarray | float) -> np.ndarray | float:
        return np.interp(t_days, self.base_times, self.base_cum_haz, left=0.0)

    def predict_risk_score(
        self,
        X: pd.DataFrame | np.ndarray,
        personal_hazard_shift: float = 0.0,
    ) -> np.ndarray:
        """Higher risk score = higher hazard = shorter expected duration."""
        design_std = self.scaler.transform(self._build_design(X))
        return design_std @ self.params + personal_hazard_shift

    def predict_survival_at_horizons(
        self,
        X: pd.DataFrame | np.ndarray,
        horizons: Sequence[int] = SURVIVAL_HORIZONS_DAYS,
        personal_hazard_shift: float = 0.0,
    ) -> np.ndarray:
        eta = self.predict_risk_score(X, personal_hazard_shift=personal_hazard_shift)
        exp_eta = np.exp(np.clip(eta, -8.0, 8.0))[:, None]
        h0 = np.asarray(self._baseline_h0(np.asarray(horizons, dtype=float)))[None, :]
        surv = np.exp(-h0 * exp_eta)
        return np.clip(surv, 0.01, 0.99)

    def predict_detail(
        self,
        x_features: Mapping[str, float],
        personal_hazard_shift: float = 0.0,
        date_count: int = 3,
    ) -> dict[str, Any]:
        clamped = clamp_features(x_features)
        x_row = np.array([[clamped[name] for name in FEATURE_NAMES]], dtype=float)
        design_std = self.scaler.transform(self._build_design(x_row))[0]

        eta = float(np.dot(design_std, self.params) + personal_hazard_shift)
        exp_eta = float(np.exp(np.clip(eta, -8.0, 8.0)))

        # Combined parameter variance + finite-date epistemic uncertainty
        param_var = float(max(0.0, design_std @ self.cov @ design_std))
        finite_se = 0.26 / np.sqrt(max(1, date_count))
        total_se = float(np.sqrt(param_var + finite_se ** 2))
        z_80 = 1.2816

        exp_low_surv = float(np.exp(np.clip(eta + z_80 * total_se, -8.0, 8.0)))
        exp_high_surv = float(np.exp(np.clip(eta - z_80 * total_se, -8.0, 8.0)))

        curve: list[dict[str, Any]] = []
        for day in SURVIVAL_HORIZONS_DAYS:
            h0 = float(self._baseline_h0(float(day)))
            prob = float(np.clip(np.exp(-h0 * exp_eta), 0.01, 0.99))
            ci_low = float(np.clip(np.exp(-h0 * exp_low_surv), 0.01, prob))
            ci_high = float(np.clip(np.exp(-h0 * exp_high_surv), prob, 0.99))
            months = round(day / 30.4, 1)
            label = f"{int(round(day / 30.0))}m" if day < 365 else ("1y" if day == 365 else ("1.5y" if day == 540 else "2y"))
            curve.append(
                {
                    "days": int(day),
                    "months": months,
                    "label": label,
                    "survival_prob": round(prob, 4),
                    "ci_low": round(ci_low, 4),
                    "ci_high": round(ci_high, 4),
                }
            )

        # Estimate median survival horizon on dense day grid
        grid_days = np.linspace(5.0, float(CENSOR_HORIZON_DAYS), 200)
        grid_surv = np.exp(-self._baseline_h0(grid_days) * exp_eta)
        below = np.where(grid_surv <= 0.5)[0]
        if len(below) > 0:
            median_days = float(grid_days[int(below[0])])
            median_capped = False
        else:
            median_days = float(CENSOR_HORIZON_DAYS)
            median_capped = True

        # Per-feature sustainability contributions (negative beta_j * x_j > 0 means protective / extends longevity)
        drivers: list[dict[str, Any]] = []
        for idx, col in enumerate(self.design_names):
            longevity_effect = -float(self.params[idx] * design_std[idx])
            if col == "excess_spark_gap":
                feat_key = "spark_vs_safety_gap"
                label = "Situationship Pull (Spark vs. Safety Gap)"
            else:
                feat_key = col
                label = FEATURE_SPEC_MAP[col].label
            drivers.append(
                {
                    "feature": feat_key,
                    "label": label,
                    "longevity_effect": round(longevity_effect, 4),
                    "hazard_ratio_contrib": round(float(np.exp(-longevity_effect)), 3),
                }
            )
        drivers.sort(key=lambda d: -abs(d["longevity_effect"]))

        surv_by_day = {pt["days"]: pt["survival_prob"] for pt in curve}
        return {
            "eta": round(eta, 4),
            "curve": curve,
            "surv_3m": surv_by_day[90],
            "surv_6m": surv_by_day[180],
            "surv_12m": surv_by_day[365],
            "surv_24m": surv_by_day[730],
            "median_days": round(median_days, 1),
            "median_capped": median_capped,
            "uncertainty_se": round(total_se, 4),
            "top_drivers": drivers[:6],
        }


@dataclass
class DateLensModelBundle:
    health_model: HealthFitModel
    survival_model: SustainabilitySurvivalModel
    version: str = "1.0.0"
