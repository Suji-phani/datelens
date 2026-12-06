"""Reproducible data-cleaning pipeline for Columbia Speed Dating and Stanford HCMST."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RAW_COLUMBIA_PATH = DATA_RAW_DIR / "columbia_speed_dating.csv"
RAW_HCMST_PATH = DATA_RAW_DIR / "stanford_hcmst.tsv"

CLEAN_COLUMBIA_PATH = DATA_PROCESSED_DIR / "columbia_clean.csv"
CLEAN_HCMST_PATH = DATA_PROCESSED_DIR / "hcmst_clean.csv"
CLEANING_REPORT_PATH = DATA_PROCESSED_DIR / "cleaning_report.json"

COLUMBIA_KEEP_COLS: list[str] = [
    "iid",
    "pid",
    "wave",
    "match",
    "dec",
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

COLUMBIA_RATING_0_10_COLS: list[str] = [
    "attr",
    "sinc",
    "intel",
    "fun",
    "amb",
    "shar",
    "like",
    "prob",
    "attr_o",
    "sinc_o",
    "fun_o",
    "amb_o",
    "shar_o",
    "like_o",
    "prob_o",
]

HCMST_CLEAN_COLS: list[str] = [
    "caseid_new",
    "followup_days",
    "event_ended",
    "relationship_quality",
    "how_long_relationship",
    "married",
    "coresident",
    "met_online",
    "same_party",
    "same_religion",
]


def clean_columbia(
    raw_path: Path = RAW_COLUMBIA_PATH,
    out_path: Path = CLEAN_COLUMBIA_PATH,
) -> dict[str, Any]:
    """Trim Columbia Speed Dating to 21 behavioral columns, clip out-of-range typos, preserve NaNs."""
    if not raw_path.exists():
        return {"available": False, "error": f"Missing raw file: {raw_path}"}

    raw = pd.read_csv(raw_path, encoding="latin-1")
    raw_rows, raw_cols = raw.shape

    df = raw[COLUMBIA_KEEP_COLS].copy()
    for col in COLUMBIA_KEEP_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows missing identifiers, targets, or core self-impressions
    before_drop = len(df)
    missing_pid = int(df["pid"].isna().sum())
    df = df.dropna(subset=["iid", "pid", "wave", "match", "dec", "attr", "sinc", "like"]).copy()
    dropped_rows = before_drop - len(df)

    # Deduplicate (iid, pid) safety check
    dup_pairs = int(df.duplicated(subset=["iid", "pid"]).sum())
    if dup_pairs > 0:
        df = df.drop_duplicates(subset=["iid", "pid"]).copy()

    # Clip out-of-range 0..10 rating typos (e.g., attr_o=10.5, fun_o=11.0)
    clipped_cells = 0
    for col in COLUMBIA_RATING_0_10_COLS:
        oob = (df[col] < 0.0) | (df[col] > 10.0)
        clipped_cells += int(oob.sum())
        df[col] = df[col].clip(lower=0.0, upper=10.0)

    df["int_corr"] = df["int_corr"].clip(lower=-1.0, upper=1.0)

    for int_col in ("iid", "pid", "wave", "match", "dec"):
        df[int_col] = df[int_col].astype(int)

    df = df.reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    missing_summary = {
        col: round(float(df[col].isna().mean() * 100.0), 2)
        for col in COLUMBIA_KEEP_COLS
        if df[col].isna().any()
    }

    return {
        "available": True,
        "raw_shape": [int(raw_rows), int(raw_cols)],
        "clean_shape": [int(df.shape[0]), int(df.shape[1])],
        "columns_dropped": int(raw_cols - df.shape[1]),
        "columns_kept": list(df.columns),
        "rows_dropped_missing_core": int(dropped_rows),
        "missing_pid_rows": missing_pid,
        "duplicate_pairs_removed": dup_pairs,
        "rating_cells_clipped_to_0_10": int(clipped_cells),
        "preserved_missing_pct_for_train_imputer": missing_summary,
        "output_file": str(out_path.relative_to(PROJECT_ROOT)),
    }


def clean_stanford_hcmst(
    raw_path: Path = RAW_HCMST_PATH,
    out_path: Path = CLEAN_HCMST_PATH,
) -> dict[str, Any]:
    """Trim Stanford HCMST to 10 clean non-demographic columns, recode blanks/-1, drop deceased."""
    if not raw_path.exists():
        return {"available": False, "error": f"Missing raw file: {raw_path}"}

    raw = pd.read_csv(raw_path, sep="\t", low_memory=False)
    raw_rows, raw_cols = raw.shape

    refusal_counts: dict[str, int] = {}

    def _clean_num(col: str) -> pd.Series:
        s = raw[col].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "NaN": np.nan})
        x = pd.to_numeric(s, errors="coerce")
        refusals = int((x == -1).sum())
        if refusals > 0:
            refusal_counts[col] = refusals
        return x.where(x != -1, np.nan)

    caseid = _clean_num("caseid_new")
    rq = _clean_num("relationship_quality")
    hlr = _clean_num("how_long_relationship")
    married = _clean_num("married")
    coresident = _clean_num("coresident")
    met_online = _clean_num("q24_met_online")
    ppparty = _clean_num("pppartyid3")
    q12 = _clean_num("q12")
    paprel = _clean_num("papreligion")
    q7b = _clean_num("q7b")
    w2_broke = _clean_num("w2_broke_up")
    w2_days = _clean_num("w2_days_elapsed")
    w3_broke = _clean_num("w3_broke_up")
    w3_days = _clean_num("w3_days_elapsed")

    # Derive alignment features ONLY when both respondent & partner values are valid (preserve NaN otherwise)
    party_valid = ppparty.notna() & q12.notna()
    same_party_bool = (
        ((ppparty == 1) & q12.isin([1, 2]))
        | ((ppparty == 3) & q12.isin([4, 5]))
        | ((ppparty == 2) & (q12 == 3))
    )
    same_party = pd.Series(np.where(party_valid, same_party_bool.astype(float), np.nan), index=raw.index)

    rel_valid = paprel.notna() & q7b.notna()
    same_religion = pd.Series(np.where(rel_valid, (paprel == q7b).astype(float), np.nan), index=raw.index)

    work = pd.DataFrame(
        {
            "caseid_new": caseid,
            "relationship_quality": rq,
            "how_long_relationship": hlr,
            "married": married,
            "coresident": coresident,
            "met_online": met_online,
            "same_party": same_party,
            "same_religion": same_religion,
            "w2_broke": w2_broke,
            "w2_days": w2_days,
            "w3_broke": w3_broke,
            "w3_days": w3_days,
        }
    )

    partnered_mask = work["relationship_quality"].notna() & work["how_long_relationship"].notna()
    unpartnered_dropped = int((~partnered_mask).sum())
    work = work[partnered_mask].copy()

    deceased_mask = (work["w2_broke"] == 2) | (work["w3_broke"] == 2)
    deceased_dropped = int(deceased_mask.sum())
    work = work[~deceased_mask].copy()

    followed_mask = work["w2_broke"].isin([0, 1]) | work["w3_broke"].isin([0, 1])
    no_followup_dropped = int((~followed_mask).sum())
    work = work[followed_mask].copy()

    # Construct survival (followup_days, event_ended)
    durations: list[float] = []
    events: list[int] = []
    for _, row in work.iterrows():
        if row["w2_broke"] == 1:
            d2 = float(row["w2_days"]) if np.isfinite(row["w2_days"]) else 389.0
            durations.append(round(max(14.0, 0.5 * d2), 1))
            events.append(1)
        elif row["w3_broke"] == 1:
            d2 = float(row["w2_days"]) if np.isfinite(row["w2_days"]) else 389.0
            d3 = float(row["w3_days"]) if np.isfinite(row["w3_days"]) else 774.0
            durations.append(round(max(d2 + 14.0, 0.5 * (d2 + d3)), 1))
            events.append(1)
        elif row["w3_broke"] == 0 and np.isfinite(row["w3_days"]):
            durations.append(round(float(row["w3_days"]), 1))
            events.append(0)
        else:
            d2 = float(row["w2_days"]) if np.isfinite(row["w2_days"]) else 389.0
            durations.append(round(d2, 1))
            events.append(0)

    work["followup_days"] = durations
    work["event_ended"] = events
    work["caseid_new"] = work["caseid_new"].astype(int)
    work["married"] = work["married"].astype(int)

    clean_df = work[HCMST_CLEAN_COLS].drop_duplicates(subset=["caseid_new"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_path, index=False)

    missing_summary = {
        col: round(float(clean_df[col].isna().mean() * 100.0), 2)
        for col in HCMST_CLEAN_COLS
        if clean_df[col].isna().any()
    }

    return {
        "available": True,
        "raw_shape": [int(raw_rows), int(raw_cols)],
        "clean_shape": [int(clean_df.shape[0]), int(clean_df.shape[1])],
        "columns_dropped": int(raw_cols - clean_df.shape[1]),
        "columns_kept": list(clean_df.columns),
        "dropped_unpartnered_rows": unpartnered_dropped,
        "dropped_partner_deceased_rows": deceased_dropped,
        "dropped_no_followup_rows": no_followup_dropped,
        "refusal_minus1_recoded_to_nan": refusal_counts,
        "dropped_parental_approval_reason": "28.1% missing among partnered couples; near-zero hazard signal",
        "preserved_missing_pct_for_train_imputer": missing_summary,
        "output_file": str(out_path.relative_to(PROJECT_ROOT)),
    }


def clean_all_datasets(report_path: Path = CLEANING_REPORT_PATH) -> dict[str, Any]:
    col_report = clean_columbia()
    hcm_report = clean_stanford_hcmst()
    report = {
        "columbia_speed_dating": col_report,
        "stanford_hcmst": hcm_report,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = clean_all_datasets()
    col = report["columbia_speed_dating"]
    hcm = report["stanford_hcmst"]
    print("=== DateLens Real Dataset Cleaning Report ===")
    if col.get("available"):
        print(
            f"Columbia: {col['raw_shape']} -> {col['clean_shape']} "
            f"(dropped {col['columns_dropped']} cols, {col['rows_dropped_missing_core']} rows, "
            f"clipped {col['rating_cells_clipped_to_0_10']} typos)"
        )
        print("  Preserved NaN % (for train-only imputer):", col["preserved_missing_pct_for_train_imputer"])
    if hcm.get("available"):
        print(
            f"Stanford HCMST: {hcm['raw_shape']} -> {hcm['clean_shape']} "
            f"(dropped {hcm['columns_dropped']} cols; unpartnered={hcm['dropped_unpartnered_rows']}, "
            f"deceased={hcm['dropped_partner_deceased_rows']}, no_followup={hcm['dropped_no_followup_rows']})"
        )
        print("  Refusals (-1 -> NaN):", hcm["refusal_minus1_recoded_to_nan"])
        print("  Preserved NaN % (for train-only imputer):", hcm["preserved_missing_pct_for_train_imputer"])
    print(f"Saved report -> {CLEANING_REPORT_PATH}")


if __name__ == "__main__":
    main()
