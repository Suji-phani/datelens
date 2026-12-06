"""Rigorous evaluation suite: ROC-AUC, PR-AUC, Brier, ECE, Harrell's C-index, IPCW survival Brier, and personalization lift."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from statsmodels.duration.survfunc import SurvfuncRight

from ml.dataset import generate_multiuser_cohort
from ml.inference import classify_quadrant
from ml.models import HealthFitModel, SustainabilitySurvivalModel
from ml.personalization import LabeledHistoryItem, apply_personal_health_shift, fit_personal_profile
from ml.real_datasets import evaluate_columbia_benchmark, evaluate_stanford_hcmst_benchmark
from ml.schema import FEATURE_NAMES


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    bin_rows: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mean_p = float(np.mean(y_prob[mask]))
        emp_rate = float(np.mean(y_true[mask]))
        ece += (cnt / max(1, n)) * abs(mean_p - emp_rate)
        bin_rows.append(
            {
                "range": f"{int(lo * 100)}–{int(hi * 100)}%",
                "mean_pred": round(mean_p, 4),
                "empirical_rate": round(emp_rate, 4),
                "count": cnt,
            }
        )
    return float(ece), bin_rows


def harrell_c_index(
    durations: np.ndarray,
    events: np.ndarray,
    risk_scores: np.ndarray,
) -> float:
    """Compute Harrell's concordance index over all comparable pairs."""
    dur = np.asarray(durations, dtype=float)
    ev = np.asarray(events, dtype=int)
    risk = np.asarray(risk_scores, dtype=float)

    concordant = 0.0
    permissible = 0.0
    event_indices = np.where(ev == 1)[0]
    for i in event_indices:
        # Pair j must have strictly larger observed duration (or equal duration with event_j == 0)
        comparable = (dur > dur[i]) | ((dur == dur[i]) & (ev == 0))
        comparable[i] = False
        if not np.any(comparable):
            continue
        r_j = risk[comparable]
        n_comp = len(r_j)
        permissible += n_comp
        concordant += float(np.sum(risk[i] > r_j)) + 0.5 * float(np.sum(risk[i] == r_j))

    if permissible == 0.0:
        return 0.5
    return float(concordant / permissible)


def ipcw_survival_brier_scores(
    durations: np.ndarray,
    events: np.ndarray,
    surv_preds: np.ndarray,
    horizons: list[int],
) -> dict[str, float]:
    """Compute IPCW time-dependent Brier score at each milestone day."""
    dur = np.asarray(durations, dtype=float)
    ev = np.asarray(events, dtype=int)
    censor_ev = 1 - ev
    # Fit Kaplan-Meier for censoring distribution G(t) = P(C > t)
    if np.sum(censor_ev) > 0:
        sf_censor = SurvfuncRight(dur, censor_ev)
        c_times = np.concatenate([[0.0], sf_censor.surv_times])
        c_probs = np.concatenate([[1.0], sf_censor.surv_prob])
    else:
        c_times = np.array([0.0, float(np.max(dur)) + 1.0])
        c_probs = np.array([1.0, 1.0])

    def _g_prob(t_arr: np.ndarray) -> np.ndarray:
        return np.clip(np.interp(t_arr, c_times, c_probs, left=1.0), 0.08, 1.0)

    out: dict[str, float] = {}
    for col_idx, t in enumerate(horizons):
        p_t = surv_preds[:, col_idx]
        # Subjects with event before t: target=0, weight=1/G(T_i)
        # Subjects surviving past t: target=1, weight=1/G(t)
        is_event_before = (dur <= t) & (ev == 1)
        is_surv_after = dur > t
        g_ti = _g_prob(dur)
        g_t = float(_g_prob(np.array([float(t)]))[0])

        weights = np.where(is_event_before, 1.0 / g_ti, np.where(is_surv_after, 1.0 / g_t, 0.0))
        targets = np.where(is_surv_after, 1.0, 0.0)
        eligible = weights > 0
        if not np.any(eligible):
            out[f"brier_{t}d"] = 0.25
            continue
        bs = float(np.sum(weights[eligible] * ((targets[eligible] - p_t[eligible]) ** 2)) / np.sum(weights[eligible]))
        out[f"brier_{t}d"] = round(bs, 4)
    return out


def evaluate_personalization_lift(
    health_model: HealthFitModel,
    survival_model: SustainabilitySurvivalModel,
    history_steps: tuple[int, ...] = (0, 2, 4, 6, 8),
) -> list[dict[str, Any]]:
    """Measure holdout prediction improvement across N=0..8 logged user histories."""
    cohort = generate_multiuser_cohort(n_users=60, n_rels_per_user=12, seed=108)
    unique_users = np.unique(cohort.user_ids)

    X_std_all = health_model.transform_std(cohort.X)
    global_logits_all = health_model.predict_logit(cohort.X)
    global_eta_all = survival_model.predict_risk_score(cohort.X)
    all_records = cohort.X.to_dict(orient="records")

    lift_rows: list[dict[str, Any]] = []
    for n_hist in history_steps:
        y_true_all: list[int] = []
        p_pred_all: list[float] = []

        for u in unique_users:
            idx = np.where(cohort.user_ids == u)[0]
            hist_idx = idx[:n_hist]
            eval_idx = idx[8:]  # 4 held-out relationships per user

            histories: list[LabeledHistoryItem] = [
                LabeledHistoryItem(
                    features=all_records[j],
                    healthy_fit=int(cohort.y_health[j]),
                    duration_days=float(cohort.durations[j]),
                    event_ended=int(cohort.events[j]),
                    is_retrospective=bool(cohort.is_retrospective[j]),
                )
                for j in hist_idx
            ]

            profile = fit_personal_profile(
                histories,
                health_model,
                survival_model,
                precomputed_x_std=X_std_all[hist_idx] if len(hist_idx) > 0 else None,
                precomputed_global_logits=global_logits_all[hist_idx] if len(hist_idx) > 0 else None,
                precomputed_global_eta=global_eta_all[hist_idx] if len(hist_idx) > 0 else None,
            )
            dw = np.asarray(profile.delta_w, dtype=float)
            z = global_logits_all[eval_idx] + X_std_all[eval_idx] @ dw + profile.delta_b
            p_eval = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
            y_true_all.extend(cohort.y_health[eval_idx].tolist())
            p_pred_all.extend(p_eval.tolist())

        y_arr = np.asarray(y_true_all, dtype=int)
        p_arr = np.asarray(p_pred_all, dtype=float)
        auc = float(roc_auc_score(y_arr, p_arr))
        brier = float(brier_score_loss(y_arr, p_arr))
        ll = float(log_loss(y_arr, np.clip(p_arr, 1e-6, 1.0 - 1e-6)))
        lift_rows.append(
            {
                "n_histories": int(n_hist),
                "roc_auc": round(auc, 4),
                "brier_score": round(brier, 4),
                "log_loss": round(ll, 4),
            }
        )
    return lift_rows


def evaluate_all(
    health_model: HealthFitModel,
    survival_model: SustainabilitySurvivalModel,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    dur_test: np.ndarray,
    ev_test: np.ndarray,
    n_train: int,
) -> dict[str, Any]:
    """Run full holdout evaluation across classification, survival, quadrants, SHAP, and lift."""
    p_health = health_model.predict_proba(X_test)
    ece, cal_bins = compute_ece(y_test, p_health, n_bins=10)

    health_metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, p_health)), 4),
        "pr_auc": round(float(average_precision_score(y_test, p_health)), 4),
        "brier_score": round(float(brier_score_loss(y_test, p_health)), 4),
        "log_loss": round(float(log_loss(y_test, np.clip(p_health, 1e-6, 1.0 - 1e-6))), 4),
        "ece": round(float(ece), 4),
        "calibration_bins": cal_bins,
    }

    risk_scores = survival_model.predict_risk_score(X_test)
    c_index = harrell_c_index(dur_test, ev_test, risk_scores)
    eval_horizons = [90, 180, 365]
    surv_preds = survival_model.predict_survival_at_horizons(X_test, horizons=eval_horizons)
    surv_brier = ipcw_survival_brier_scores(dur_test, ev_test, surv_preds, horizons=eval_horizons)

    survival_metrics = {
        "c_index": round(float(c_index), 4),
        "event_rate": round(float(np.mean(ev_test)), 4),
        **surv_brier,
    }

    # Quadrant coverage across holdout set
    surv_12m_all = surv_preds[:, 2]
    safety_alerts = X_test["safety_alert_count"].to_numpy()
    quad_counts: dict[str, int] = {}
    for hp, s12, sa in zip(p_health, surv_12m_all, safety_alerts):
        q, _ = classify_quadrant(float(hp), float(s12), float(sa))
        quad_counts[q] = quad_counts.get(q, 0) + 1

    feature_importances = health_model.global_importance(X_test, max_rows=40)
    personalization_lift = evaluate_personalization_lift(health_model, survival_model)
    columbia_bench = evaluate_columbia_benchmark()
    hcmst_bench = evaluate_stanford_hcmst_benchmark()

    return {
        "model_version": "1.1.0",
        "dataset": {
            "n_train": int(n_train),
            "n_test": int(len(X_test)),
            "n_features": len(FEATURE_NAMES),
            "positive_health_rate_test": round(float(np.mean(y_test)), 4),
            "methodology": (
                "A+B Layered Hybrid: 35% real Columbia Speed Dating trait vectors + "
                "Stanford HCMST quality hazard anchor + simulated multi-date trajectory dynamics (pre-launch)"
            ),
        },
        "real_benchmarks": {
            "stanford_hcmst": hcmst_bench,
            "columbia_speed_dating": columbia_bench,
        },
        "health_classifier": health_metrics,
        "survival_model": survival_metrics,
        "holdout_quadrant_distribution": quad_counts,
        "global_feature_importance": feature_importances[:10],
        "personalization_lift": personalization_lift,
    }
