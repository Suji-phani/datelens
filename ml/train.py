"""Training CLI: builds DateLens global Health/Fit + Cox PH models and evaluates holdout metrics."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

from sklearn.model_selection import train_test_split

from ml.dataset import generate_relationship_dataset
from ml.evaluate import evaluate_all
from ml.models import DateLensModelBundle, HealthFitModel, SustainabilitySurvivalModel

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_MODEL_PATH = DEFAULT_ARTIFACT_DIR / "datelens_models.pkl"
DEFAULT_METRICS_PATH = DEFAULT_ARTIFACT_DIR / "metrics.json"


def train_and_save(
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    n_samples: int = 3200,
    seed: int = 42,
) -> dict:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    X, y_health, durations, events, archetypes = generate_relationship_dataset(
        n_samples=n_samples, seed=seed
    )
    (
        X_train,
        X_test,
        y_train,
        y_test,
        dur_train,
        dur_test,
        ev_train,
        ev_test,
    ) = train_test_split(
        X,
        y_health,
        durations,
        events,
        test_size=0.2,
        random_state=seed,
        stratify=archetypes,
    )

    health_model = HealthFitModel(gbdt_weight=0.65, random_state=seed)
    health_model.fit(X_train, y_train)

    survival_model = SustainabilitySurvivalModel()
    survival_model.fit(X_train, dur_train, ev_train)

    bundle = DateLensModelBundle(
        health_model=health_model,
        survival_model=survival_model,
        version="1.0.0",
    )
    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)

    metrics = evaluate_all(
        health_model=health_model,
        survival_model=survival_model,
        X_test=X_test,
        y_test=y_test,
        dur_test=dur_test,
        ev_test=ev_test,
        n_train=len(X_train),
    )
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def main() -> None:
    metrics = train_and_save()
    hc = metrics["health_classifier"]
    sm = metrics["survival_model"]
    print("=== DateLens Global ML Training & Evaluation ===")
    rb = metrics.get("real_benchmarks", {})
    hcm = rb.get("stanford_hcmst", {})
    col = rb.get("columbia_speed_dating", {})
    if hcm.get("available"):
        u = hcm["unmarried_cohort"]
        print(
            f"[REAL] Stanford HCMST (n={hcm['n_couples_followed']}, breakups={hcm['n_breakups']}) -> "
            f"Cox C-index: {hcm['all_couples_c_index']:.4f} | "
            f"Unmarried (n={u['n_couples']}) C-index: {u['c_index']:.4f} | "
            f"KM 1y/2y: {u['km_survival_1y']:.1%}/{u['km_survival_2y']:.1%}"
        )
    if col.get("available"):
        mm = col["mutual_match_task"]
        sd = col["self_decision_task"]
        print(
            f"[REAL] Columbia Speed Dating (n={col['n_interactions']}, GroupSplit) -> "
            f"Match AUC: {mm['roc_auc']:.4f} (Brier {mm['brier_score']:.4f}) | "
            f"Self-Decision AUC: {sd['roc_auc']:.4f} (Brier {sd['brier_score']:.4f})"
        )
    print(f"[HYBRID PRIOR] Dataset: train={metrics['dataset']['n_train']}, test={metrics['dataset']['n_test']}")
    print(
        f"Health/Fit Classifier -> ROC-AUC: {hc['roc_auc']:.4f} | PR-AUC: {hc['pr_auc']:.4f} | "
        f"Brier: {hc['brier_score']:.4f} | ECE: {hc['ece']:.4f}"
    )
    print(
        f"Survival (Cox PH)     -> C-index: {sm['c_index']:.4f} | "
        f"Brier(90d/180d/365d): {sm['brier_90d']:.4f} / {sm['brier_180d']:.4f} / {sm['brier_365d']:.4f}"
    )
    print("Quadrant Coverage (test):", metrics["holdout_quadrant_distribution"])
    print("Personalization Lift (N -> ROC-AUC / Brier):")
    for row in metrics["personalization_lift"]:
        print(f"  N={row['n_histories']}: AUC={row['roc_auc']:.4f}, Brier={row['brier_score']:.4f}")
    print(f"Saved model -> {DEFAULT_MODEL_PATH}")
    print(f"Saved metrics -> {DEFAULT_METRICS_PATH}")


if __name__ == "__main__":
    main()
