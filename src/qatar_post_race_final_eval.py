"""
Qatar 2026 — final post-race evaluation of the FROZEN prediction (read-only) and of the
supplementary FIA practice indicators.

No model is retrained; no frozen artifact is modified (SHA256 verified before and after).

Retirement handling (documented, never silent):
  PRIMARY    — classified finishers only. Every method's predicted order is re-ranked 1..N
               within the classified drivers (same transformation for RF, experimental models,
               baselines and practice), then compared with the actual classified positions.
  SECONDARY  — the frozen predicted position as published (1..22) vs actual classified
               position, classified drivers only (no re-ranking).
  SENSITIVITY— all 22 drivers with retirements TIED at the mean of the unfilled places
               (20–22 -> 21.0). An explicit assumption, reported separately, never primary.
  DNF list   — retired drivers' predicted positions are reported individually.

Usage:
    python -m src.qatar_post_race_final_eval                       # provisional media classification
    python -m src.qatar_post_race_final_eval --classification PATH --label official
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
PRED = OUT / "predictions" / "qatar_2026_pre_race_prediction.csv"
EXP = OUT / "predictions" / "qatar_2026_experimental_model_predictions.csv"
FREEZE = OUT / "qatar_2026_freeze_manifest.json"
PRACTICE_VS_PRED = OUT / "qatar_2026_practice_vs_prediction.csv"
PRACTICE_MANIFEST = OUT / "qatar_2026_practice_manifest.json"
DEFAULT_CLS = ROOT / "data/raw/qatar_2026/race_result_provisional/qatar_2026_race_classification_provisional.csv"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_frozen() -> dict[str, str]:
    m = json.loads(FREEZE.read_text())["sha256"]
    pm = json.loads(PRACTICE_MANIFEST.read_text())["sha256"]
    checks = {PRED: m, EXP: m, PRACTICE_VS_PRED: pm}
    out = {}
    for p, man in checks.items():
        rel = str(p.relative_to(ROOT))
        if sha(p) != man[rel]:
            raise RuntimeError(f"{rel} differs from its manifest — aborting")
        out[rel] = man[rel]
    return out


def rerank(s: pd.Series, tiebreak: pd.Series) -> pd.Series:
    """Unique 1..N rank of s within the given rows; ties broken by official grid."""
    order = pd.DataFrame({"s": s, "t": tiebreak}).sort_values(["s", "t"])
    return pd.Series(np.arange(1, len(order) + 1), index=order.index).reindex(s.index)


def metrics(pred: pd.Series, actual: pd.Series) -> dict:
    d = pd.DataFrame({"p": pred, "a": actual}).dropna()
    e = d["p"] - d["a"]
    n = len(d)
    top = lambda k: len(set(d.nsmallest(k, "p").index) & set(d.nsmallest(k, "a").index)) / k  # noqa: E731
    return {
        "n_drivers": n,
        "mae": float(e.abs().mean()),
        "rmse": float(np.sqrt((e ** 2).mean())),
        "spearman": float(spearmanr(d["p"], d["a"]).statistic),
        "exact_matches": int((e == 0).sum()),
        "exact_match_rate": float((e == 0).mean()),
        "within_1": int((e.abs() <= 1).sum()),
        "within_3": int((e.abs() <= 3).sum()),
        "top5_overlap": top(5) if n >= 5 else np.nan,
        "top10_overlap": top(10) if n >= 10 else np.nan,
        "winner_correct": bool(d["p"].idxmin() == d["a"].idxmin()),
        "podium_overlap": top(3),
        "podium_exact_order": bool(list(d.nsmallest(3, "p").index) == list(d.nsmallest(3, "a").index)),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classification", type=Path, default=DEFAULT_CLS)
    ap.add_argument("--label", default="provisional")
    a = ap.parse_args(argv)
    suffix = "" if a.label == "provisional" else f"_{a.label}"
    files = {
        "md": OUT / f"qatar_2026_post_race_evaluation{suffix}.md",
        "pva": OUT / f"qatar_2026_prediction_vs_actual{suffix}.csv",
        "base": OUT / f"qatar_2026_baseline_comparison{suffix}.csv",
        "prac": OUT / f"qatar_2026_practice_vs_actual{suffix}.csv",
    }
    for p in files.values():
        if p.exists():
            raise FileExistsError(f"{p} exists — refusing to overwrite")
    hashes_before = verify_frozen()

    pred = pd.read_csv(PRED)
    exp = pd.read_csv(EXP)
    prac = pd.read_csv(PRACTICE_VS_PRED)
    cls = pd.read_csv(a.classification)
    assert set(cls["driver"]) == set(pred["driver"]) and len(cls) == 22, "driver set mismatch"

    df = pred[["driver", "constructor", "qualifying_position", "final_grid_position", "predicted_position",
               "rf_raw_score", "gb_rank", "xgb_rank", "ridge_rank"]].merge(
        cls[["driver", "classified_position", "status", "gap_as_published"]], on="driver", how="left")
    df = df.merge(prac[["driver", "FP1_position", "FP2_position", "FP3_position", "practice_single_lap_rank",
                        "FP2_long_run_median_s"]], on="driver", how="left")
    df = df.set_index("driver")
    classified = df["classified_position"].notna()
    n_cls = int(classified.sum())

    methods = {
        "RF POST — frozen primary (predicted_position)": "predicted_position",
        "Experimental GB": "gb_rank",
        "Experimental XGB": "xgb_rank",
        "Experimental Ridge": "ridge_rank",
        "Baseline: qualifying position": "qualifying_position",
        "Baseline: official starting grid": "final_grid_position",
    }
    practice_methods = {
        "Practice: FP1 position": "FP1_position",
        "Practice: FP2 position": "FP2_position",
        "Practice: FP3 position": "FP3_position",
        "Practice: mean single-lap gap rank (FP1–FP3)": "practice_single_lap_rank",
        "Practice: FP2 long-run median": "FP2_long_run_median_s",
    }
    grid = df["final_grid_position"]
    rows = []
    for label, col in {**methods, **practice_methods}.items():
        c = df.loc[classified]
        avail = c[col].notna()
        sub = c[avail]
        pr = rerank(sub[col], grid[sub.index])
        ar = rerank(sub["classified_position"], grid[sub.index])  # re-rank actual within the same subset
        m = {"evaluation": "PRIMARY: classified finishers, re-ranked within evaluated drivers", "method": label,
             "source_column": col, **metrics(pr, ar)}
        if avail.sum() < n_cls:
            m["evaluation"] += f" (indicator available for {int(avail.sum())}/{n_cls} classified drivers only)"
        rows.append(m)
    for label, col in methods.items():
        c = df.loc[classified]
        rows.append({"evaluation": "SECONDARY: classified finishers, positions as published (no re-rank)",
                     "method": label, "source_column": col, **metrics(c[col], c["classified_position"])})
    actual_sens = df["classified_position"].fillna((n_cls + 1 + 22) / 2)
    for label, col in methods.items():
        rows.append({"evaluation": f"SENSITIVITY: all 22, retirements tied at {(n_cls + 1 + 22) / 2} (assumption)",
                     "method": label, "source_column": col, **metrics(df[col], actual_sens)})
    base = pd.DataFrame(rows)
    base.insert(0, "classification_source", a.label)
    base.to_csv(files["base"], index=False)

    # ---- per-driver table ----
    c = df.loc[classified]
    pva = df.copy()
    pva["predicted_position_reranked_classified"] = rerank(c["predicted_position"], grid[c.index])
    pva["error_reranked"] = pva["predicted_position_reranked_classified"] - pva["classified_position"]
    pva["abs_error_reranked"] = pva["error_reranked"].abs()
    pva["error_as_published"] = pva["predicted_position"] - pva["classified_position"]
    pva["grid_to_finish_gain"] = pva["final_grid_position"] - pva["classified_position"]
    pva["vs_expectation"] = np.select(
        [~classified, pva["error_reranked"] >= 3, pva["error_reranked"] <= -3],
        ["RETIRED (no position assigned)", "OUTPERFORMED prediction (≥3 places)", "UNDERPERFORMED prediction (≥3 places)"],
        "within 2 places")
    pva["classification_source"] = a.label
    pva["prediction_label"] = pred.set_index("driver")["prediction_label"]
    pva.reset_index().sort_values(["classified_position", "predicted_position"], na_position="last").to_csv(
        files["pva"], index=False)

    # ---- practice vs actual ----
    pa = df[["predicted_position", "final_grid_position", "classified_position", "status", "FP1_position",
             "FP2_position", "FP3_position", "practice_single_lap_rank", "FP2_long_run_median_s"]].copy()
    sl = c["practice_single_lap_rank"].dropna()
    pa["practice_single_lap_rank_reranked_classified"] = rerank(sl, grid[sl.index])
    pa["rf_rank_reranked_classified"] = pva["predicted_position_reranked_classified"]
    pa["actual_rank_classified"] = rerank(c["classified_position"], grid[c.index])
    lr = c["FP2_long_run_median_s"].dropna()
    pa["fp2_long_run_rank_within_lr_subset"] = rerank(lr, grid[lr.index])
    pa["rf_rank_within_lr_subset"] = rerank(c.loc[lr.index, "predicted_position"], grid[lr.index])
    pa["actual_rank_within_lr_subset"] = rerank(c.loc[lr.index, "classified_position"], grid[lr.index])
    pa["practice_abs_error_single_lap"] = (pa["practice_single_lap_rank_reranked_classified"] - pa["actual_rank_classified"]).abs()
    pa["rf_abs_error"] = (pa["rf_rank_reranked_classified"] - pa["actual_rank_classified"]).abs()
    pa["closer_to_actual"] = np.select(
        [pa["practice_abs_error_single_lap"] < pa["rf_abs_error"], pa["practice_abs_error_single_lap"] > pa["rf_abs_error"],
         pa["rf_abs_error"].notna()], ["practice", "RF", "tie"], "n/a (retired)")
    pa["classification_source"] = a.label
    pa.reset_index().sort_values(["classified_position", "predicted_position"], na_position="last").to_csv(
        files["prac"], index=False)

    hashes_after = verify_frozen()
    assert hashes_before == hashes_after
    summary = {"generated_utc": datetime.now(timezone.utc).isoformat(), "classification": str(a.classification),
               "label": a.label, "n_classified": n_cls, "retired": df.index[~classified].tolist(),
               "frozen_hashes_verified": hashes_after}
    files["md"].write_text("<!-- placeholder: narrative written separately -->\n" + json.dumps(summary, indent=2))
    pd.set_option("display.width", 250)
    print(base[["evaluation", "method", "n_drivers", "mae", "rmse", "spearman", "exact_matches", "top5_overlap",
                "top10_overlap", "winner_correct", "podium_overlap"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
