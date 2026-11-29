"""
Qatar Grand Prix 2026 — prediction pipeline (POST-qualifying, official final grid).

Re-uses the existing V1 feature engineering (src.features) and model definitions
(src.train.get_models / build_pipeline) WITHOUT modifying them, and writes only
Qatar-specific artifacts.

Protected-file policy:
  * data/raw/race_results.csv & qualifying_results.csv are READ ONLY here.
  * 2026 R17–R21 come from data/raw/qatar_2026/ (src.qatar_collect).
  * Nothing under Hungary / Singapore output names is written.

Evaluation (chronological, race-level — no driver of one race is in two splits):
  TRAIN       2024 R1–24, 2025 R1–24, 2026 R1–R12
  VALIDATION  2026 R13–R16  (model comparison + Ridge alpha selection)
  TEST        2026 R17–R21  (models refit on TRAIN+VAL, evaluated once)
  INFERENCE   2026 R22 Qatar (models refit on everything through R21)

Usage:
    python -m src.predict_qatar
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.event_identity import apply_canonical_venues
from src.features import (
    add_circuit_history_features,
    add_constructor_form_features,
    add_driver_form_features,
    add_season_context,
    load_raw_results,
    merge_race_qualifying,
    normalize_constructors,
)
from src.qatar_config import (
    FILES,
    QATAR_CIRCUIT,
    QATAR_EVENT_NAME,
    QATAR_PROCESSED_DIR,
    QATAR_RACE_START_UTC,
    QATAR_ROUND,
    QATAR_SEASON,
    RANDOM_STATE,
    utc_now,
)
from src.train import (
    POST_QUALIFYING_FEATURES,
    PRE_QUALIFYING_FEATURES,
    TARGET,
    build_pipeline,
    get_models,
)

logger = logging.getLogger(__name__)

PRIMARY_MODEL = "RandomForestRegressor"
PRIMARY_CONFIG = "POST"
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)

TRAIN_2026_LAST_ROUND = 12
VAL_ROUNDS_2026 = (13, 14, 15, 16)
TEST_ROUNDS_2026 = (17, 18, 19, 20, 21)

PROTECTED_RAW = ("data/raw/race_results.csv", "data/raw/qualifying_results.csv")


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lap_to_s(v) -> float:
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
        return np.nan
    m, s = str(v).split(":")
    return int(m) * 60 + float(s)


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------
def load_combined_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Protected raw (read-only) + Qatar extension R17–R21, canonical venues applied."""
    race_p, quali_p = load_raw_results()
    ext_r = pd.read_csv(FILES["ext_race"])
    ext_q = pd.read_csv(FILES["ext_quali"]).drop(columns=["best_lap_source"], errors="ignore")
    have = set(zip(race_p["season"], race_p["round"]))
    new = set(zip(ext_r["season"], ext_r["round"]))
    if have & new:
        raise ValueError(f"Extension overlaps protected raw rounds: {have & new}")
    race = pd.concat([race_p, ext_r], ignore_index=True)
    quali = pd.concat([quali_p, ext_q], ignore_index=True)
    for df in (race, quali):
        df["season"] = df["season"].astype(int)
        df["round"] = df["round"].astype(int)
    if ((race["season"] == QATAR_SEASON) & (race["round"] >= QATAR_ROUND)).any():
        raise RuntimeError("LEAKAGE: Qatar 2026 (or later) race rows present in history")
    race, quali = apply_canonical_venues(race, quali)
    return race, quali


def load_qatar_inputs() -> pd.DataFrame:
    """Official FIA final grid + FastF1 constructor mapping, cross-validated."""
    grid = pd.read_csv(FILES["official_grid"])
    ff1 = pd.read_csv(FILES["qatar_quali"])
    df = grid.merge(ff1[["driver", "driver_number", "constructor_fastf1", "qualifying_position_fastf1"]],
                    on="driver", how="outer", validate="one_to_one", suffixes=("", "_ff1"), indicator=True)
    if (df["_merge"] != "both").any():
        raise ValueError(f"Driver set mismatch FIA vs FastF1: {df[df['_merge'] != 'both'][['driver', '_merge']]}")
    if not (df["driver_number"] == df["driver_number_ff1"]).all():
        raise ValueError("Car-number mismatch FIA vs FastF1")
    if not (df["qualifying_position"] == df["qualifying_position_fastf1"]).all():
        raise ValueError("Qualifying order mismatch FIA vs FastF1")
    df = df.drop(columns=["_merge", "driver_number_ff1"])
    df["constructor"] = normalize_constructors(df.rename(columns={"constructor_fastf1": "constructor"}))[
        "constructor"
    ]
    for c in ("q1", "q2", "q3"):
        df[f"{c}_s"] = df[c].map(lap_to_s)
    # Same definition used for R17–R21 history rows (best of Q1/Q2/Q3 segment times).
    df["qualifying_best_lap_s"] = df[["q1_s", "q2_s", "q3_s"]].min(axis=1)
    df["gap_to_pole_s"] = df["qualifying_best_lap_s"] - df["qualifying_best_lap_s"].min()
    return df.sort_values("final_grid_position").reset_index(drop=True)


def validate_grid(q: pd.DataFrame) -> list[str]:
    checks = []
    n = len(q)
    assert n == 22, f"expected 22 drivers, got {n}"
    checks.append("22 drivers present (matches FIA Doc 44 and FastF1 entry)")
    assert sorted(q["final_grid_position"]) == list(range(1, 23))
    checks.append("final_grid_position unique and complete P1–P22")
    assert sorted(q["qualifying_position"]) == list(range(1, 23))
    checks.append("qualifying_position unique and complete P1–P22")
    assert q["driver"].is_unique and q["driver_number"].is_unique
    checks.append("driver codes and car numbers unique")
    assert q.groupby("constructor").size().eq(2).all() and q["constructor"].nunique() == 11
    checks.append("11 constructors x 2 drivers")
    # Re-derive the grid from qualifying order + penalties (FIA drop-back procedure)
    # and confirm it equals the official grid — i.e. penalties are NOT applied twice.
    order = q.sort_values("qualifying_position")["driver"].tolist()
    pen = q.set_index("driver")["grid_penalty_places"].to_dict()
    target = {d: q.set_index("driver").loc[d, "qualifying_position"] + pen[d] for d in order}
    unpen = [d for d in order if pen[d] == 0]
    slots = {}
    for d in sorted([d for d in order if pen[d] > 0], key=lambda d: target[d]):
        slots[d] = min(target[d], 22)
    derived, it = {}, iter(unpen)
    taken = {}
    for d, s in slots.items():
        while s in taken:
            s += 1
        taken[s] = d
    for pos in range(1, 23):
        derived[taken[pos] if pos in taken else next(it)] = pos
    official = q.set_index("driver")["final_grid_position"].to_dict()
    assert derived == official, f"Derived grid != official: {derived} vs {official}"
    checks.append("re-derived grid (quali order + documented penalties) == FIA Doc 44 final grid")
    promoted = q[(q["final_grid_position"] < q["qualifying_position"])]["driver"].tolist()
    checks.append(f"promoted by penalties: {promoted}")
    return checks


def build_full_frame(race: pd.DataFrame, quali: pd.DataFrame, qatar: pd.DataFrame) -> pd.DataFrame:
    """History + Qatar skeleton rows -> V1 features (shift(1) rolling, no current-race info)."""
    race_n = normalize_constructors(race)
    merged = merge_race_qualifying(race_n, quali)
    sk = pd.DataFrame(
        {
            "season": QATAR_SEASON,
            "round": QATAR_ROUND,
            "race_name": QATAR_EVENT_NAME,
            "circuit": QATAR_CIRCUIT,
            "race_date": "2026-11-29",
            "driver": qatar["driver"],
            "constructor": qatar["constructor"],
            "finishing_position": np.nan,  # unknown — never filled pre-race
            # Placeholder (same convention as Singapore): never read for this row because every
            # rolling feature is shift(1)-ed and Qatar is each driver's final row.
            "classified_status": "Finished",
            "points": np.nan,
            "grid_position": qatar["final_grid_position"].astype(float),  # OFFICIAL final grid
            "qualifying_position": qatar["qualifying_position"].astype(float),
            "qualifying_best_lap_s": qatar["qualifying_best_lap_s"],
            "gap_to_pole_s": qatar["gap_to_pole_s"],
        }
    )
    combined = pd.concat([merged, sk], ignore_index=True)
    combined = add_driver_form_features(combined)
    combined = add_constructor_form_features(combined)
    combined = add_circuit_history_features(combined)
    combined = add_season_context(combined)
    return combined.sort_values(["season", "round", "driver"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Models & metrics
# ---------------------------------------------------------------------------
def ridge_pipeline(alpha: float) -> Pipeline:
    return Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
         ("model", Ridge(alpha=alpha, random_state=RANDOM_STATE))]
    )


def all_model_pipelines(ridge_alpha: float) -> dict[str, Pipeline]:
    pipes = {name: build_pipeline(name, m) for name, m in get_models().items()}
    pipes["Ridge"] = ridge_pipeline(ridge_alpha)
    return pipes


def within_race_rank(df: pd.DataFrame, score_col: str) -> pd.Series:
    """Unique rank 1..N per race: score asc, tie-break by grid position then driver code."""
    grid_tb = df["grid_position"].replace(0, 99).fillna(99)
    tmp = df.assign(_s=df[score_col], _g=grid_tb)
    order = tmp.sort_values(["season", "round", "_s", "_g", "driver"])
    ranks = order.groupby(["season", "round"]).cumcount() + 1
    return ranks.reindex(df.index)


def score_metrics(df: pd.DataFrame, score_col: str) -> dict:
    y = df[TARGET]
    s = df[score_col]
    r = within_race_rank(df, score_col)
    sp, top5, exact, win, pod = [], [], [], [], []
    for _, g in df.assign(_r=r).groupby(["season", "round"]):
        sp.append(spearmanr(g["_r"], g[TARGET]).statistic)
        top5.append(len(set(g.nsmallest(5, "_r")["driver"]) & set(g.nsmallest(5, TARGET)["driver"])) / 5)
        exact.append((g["_r"] == g[TARGET]).mean())
        win.append(g.loc[g["_r"].idxmin(), "driver"] == g.loc[g[TARGET].idxmin(), "driver"])
        pod.append(len(set(g.nsmallest(3, "_r")["driver"]) & set(g.nsmallest(3, TARGET)["driver"])) / 3)
    return {
        "mae_score": mean_absolute_error(y, s),
        "rmse_score": float(np.sqrt(mean_squared_error(y, s))),
        "r2_score": r2_score(y, s),
        "mae_rank": mean_absolute_error(y, r),
        "rmse_rank": float(np.sqrt(mean_squared_error(y, r))),
        "spearman_mean_per_race": float(np.mean(sp)),
        "exact_position_accuracy": float(np.mean(exact)),
        "top5_overlap": float(np.mean(top5)),
        "winner_accuracy": float(np.mean(win)),
        "podium_hit_rate": float(np.mean(pod)),
        "races": int(df.groupby(["season", "round"]).ngroups),
        "rows": int(len(df)),
    }


def split_masks(hist: pd.DataFrame) -> dict[str, pd.Series]:
    s, r = hist["season"], hist["round"]
    train = s.isin([2024, 2025]) | ((s == 2026) & (r <= TRAIN_2026_LAST_ROUND))
    val = (s == 2026) & r.isin(VAL_ROUNDS_2026)
    test = (s == 2026) & r.isin(TEST_ROUNDS_2026)
    ev = lambda m: set(zip(s[m], r[m]))  # noqa: E731
    assert not (ev(train) & ev(val)) and not (ev(train) & ev(test)) and not (ev(val) & ev(test))
    assert (train | val | test).all(), "every historical row must be in exactly one split"
    return {"train": train, "val": val, "test": test}


def select_ridge_alpha(hist, masks, feats) -> tuple[float, pd.DataFrame]:
    rows = []
    tr, va = hist[masks["train"]], hist[masks["val"]]
    for a in RIDGE_ALPHAS:
        p = ridge_pipeline(a).fit(tr[feats], tr[TARGET])
        rows.append({"alpha": a, "val_mae": mean_absolute_error(va[TARGET], p.predict(va[feats]))})
    t = pd.DataFrame(rows)
    return float(t.loc[t["val_mae"].idxmin(), "alpha"]), t


def evaluate_all(hist: pd.DataFrame, masks: dict) -> tuple[pd.DataFrame, dict]:
    rows, extras = [], {}
    tr, va, te = hist[masks["train"]], hist[masks["val"]], hist[masks["test"]]
    trva = hist[masks["train"] | masks["val"]]
    for config, feats in (("PRE", PRE_QUALIFYING_FEATURES), ("POST", POST_QUALIFYING_FEATURES)):
        alpha, alpha_tbl = select_ridge_alpha(hist, masks, feats)
        extras[f"ridge_alpha_{config}"] = alpha
        extras[f"ridge_alpha_table_{config}"] = alpha_tbl
        for name in all_model_pipelines(alpha):
            # Stage 1: fit on TRAIN, score TRAIN (in-sample) and VALIDATION
            p1 = all_model_pipelines(alpha)[name].fit(tr[feats], tr[TARGET])
            m_train = score_metrics(tr.assign(_p=p1.predict(tr[feats])), "_p")
            m_val = score_metrics(va.assign(_p=p1.predict(va[feats])), "_p")
            # Stage 2: refit on TRAIN+VAL, score TEST once
            p2 = all_model_pipelines(alpha)[name].fit(trva[feats], trva[TARGET])
            te_pred = te.assign(_p=p2.predict(te[feats]))
            m_test = score_metrics(te_pred, "_p")
            if config == "POST" and name == PRIMARY_MODEL:
                extras["primary_test_fitted"] = p2
            row = {
                "configuration": config,
                "model": name,
                "is_primary": config == PRIMARY_CONFIG and name == PRIMARY_MODEL,
                "hyperparameters": json.dumps(_hyper(p1)),
                "n_features": len(feats),
                "train_rows": len(tr),
                "val_rows": len(va),
                "test_rows": len(te),
                "train_mae": m_train["mae_score"],
            }
            for k, v in m_val.items():
                row[f"val_{k}"] = v
            for k, v in m_test.items():
                row[f"test_{k}"] = v
            rows.append(row)
    # Baselines (no fitting) — identical observations and target
    for name, col in (("baseline_qualifying_position", "qualifying_position"),
                      ("baseline_grid_position", "grid_position")):
        row = {"configuration": "BASELINE", "model": name, "is_primary": False, "hyperparameters": "",
               "n_features": 1, "train_rows": 0, "val_rows": len(va), "test_rows": len(te), "train_mae": np.nan}
        for split, d in (("val", va), ("test", te)):
            dd = d.copy()
            n = dd.groupby(["season", "round"])["driver"].transform("count")
            # pit-lane start encoded as grid 0 in FastF1 -> back of grid; missing quali -> back
            dd["_p"] = dd[col].where(dd[col] > 0, n).fillna(n)
            for k, v in score_metrics(dd, "_p").items():
                row[f"{split}_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows), extras


def _hyper(pipe: Pipeline) -> dict:
    m = pipe.named_steps["model"]
    keys = {
        "RandomForestRegressor": ["n_estimators", "max_depth", "min_samples_leaf", "random_state"],
        "GradientBoostingRegressor": ["n_estimators", "max_depth", "learning_rate", "random_state"],
        "XGBRegressor": ["n_estimators", "max_depth", "learning_rate", "objective", "random_state"],
        "Ridge": ["alpha"],
    }[type(m).__name__]
    params = m.get_params()
    out = {k: params[k] for k in keys}
    out["preprocessing"] = "median imputer" + (" + StandardScaler" if "scaler" in pipe.named_steps else "")
    return out


# ---------------------------------------------------------------------------
# Supplementary (NOT model inputs)
# ---------------------------------------------------------------------------
def supplementary_context(race: pd.DataFrame, quali: pd.DataFrame, qatar: pd.DataFrame) -> pd.DataFrame:
    r = normalize_constructors(race)
    s26 = r[(r["season"] == QATAR_SEASON) & (r["round"] < QATAR_ROUND)]
    champ = s26.groupby("driver")["points"].sum().rename("championship_points_before_qatar").reset_index()
    champ["championship_position_before_qatar"] = champ["championship_points_before_qatar"].rank(
        ascending=False, method="min").astype(int)
    lus = r[r["circuit"] == QATAR_CIRCUIT]
    hist = (lus.sort_values("season").groupby("driver")
            .apply(lambda g: "; ".join(f"{int(a)}: P{int(b)} ({c})" for a, b, c in
                                        zip(g["season"], g["finishing_position"], g["classified_status"])),
                   include_groups=False)
            .rename("lusail_history_2024_2025").reset_index())
    races_26 = s26.groupby("driver").size().rename("races_2026_before_qatar").reset_index()
    tm = qatar[["driver", "constructor", "qualifying_best_lap_s"]].copy()
    tm["teammate_quali_gap_s_qatar"] = tm["qualifying_best_lap_s"] - tm.groupby("constructor")[
        "qualifying_best_lap_s"].transform(lambda x: x.sum() - x)
    out = (qatar[["driver"]].merge(champ, on="driver", how="left").merge(hist, on="driver", how="left")
           .merge(races_26, on="driver", how="left")
           .merge(tm[["driver", "teammate_quali_gap_s_qatar"]], on="driver", how="left"))
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")
    generated = utc_now()
    QATAR_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    protected_before = {p: sha256(Path(p)) for p in PROTECTED_RAW}

    race, quali = load_combined_raw()
    qatar = load_qatar_inputs()
    grid_checks = validate_grid(qatar)

    full = build_full_frame(race, quali, qatar)
    hist = full[~((full["season"] == QATAR_SEASON) & (full["round"] == QATAR_ROUND))].copy()
    qrows = full[(full["season"] == QATAR_SEASON) & (full["round"] == QATAR_ROUND)].copy()
    assert hist[TARGET].notna().all()
    assert qrows[TARGET].isna().all() and len(qrows) == 22
    hist_cols = ["season", "round", "race_name", "circuit", "driver", "constructor"] + \
        POST_QUALIFYING_FEATURES + ["driver_previous_circuit_finish", "driver_circuit_avg_finish", TARGET]
    hist[hist_cols].to_csv(FILES["modeling"], index=False)

    # ---- Evaluation ----
    masks = split_masks(hist)
    cmp_df, extras = evaluate_all(hist, masks)
    cmp_df.to_csv(FILES["model_comparison"], index=False)
    extras["ridge_alpha_table_POST"].to_csv(FILES["model_comparison"].with_name(
        "qatar_2026_ridge_alpha_selection.csv"), index=False)

    # ---- Final fit on all history through 2026 R21, Qatar inference ----
    feats = POST_QUALIFYING_FEATURES
    alpha = extras["ridge_alpha_POST"]
    finals = {n: p.fit(hist[feats], hist[TARGET]) for n, p in all_model_pipelines(alpha).items()}
    X = qrows[feats]
    pred = qatar.merge(qrows[["driver"] + PRE_QUALIFYING_FEATURES + [
        "driver_previous_circuit_finish", "driver_circuit_avg_finish"]], on="driver", how="left")
    prefixes = {"RandomForestRegressor": "rf", "GradientBoostingRegressor": "gb", "XGBRegressor": "xgb", "Ridge": "ridge"}
    Xq = qrows.set_index("driver").loc[pred["driver"], feats]
    for n, p in finals.items():
        pred[f"{prefixes[n]}_raw_score"] = p.predict(Xq)
    pred["grid_position"] = pred["final_grid_position"]
    pred["season"], pred["round"] = QATAR_SEASON, QATAR_ROUND
    for pfx in prefixes.values():
        pred[f"{pfx}_rank"] = within_race_rank(pred, f"{pfx}_raw_score").astype(int)
    pred["predicted_position"] = pred["rf_rank"]
    rk = pred[[f"{p}_rank" for p in prefixes.values()]]
    pred["model_rank_min"], pred["model_rank_max"] = rk.min(axis=1), rk.max(axis=1)
    pred = pred.merge(supplementary_context(race, quali, qatar), on="driver", how="left")
    assert sorted(pred["predicted_position"]) == list(range(1, 23))

    stage_label = (
        "PRE-RACE INFORMATION ONLY — generated AFTER scheduled race start "
        f"({QATAR_RACE_START_UTC.isoformat()}); NOT a pre-race freeze"
        if generated >= QATAR_RACE_START_UTC else "PRE-RACE (frozen before race start)"
    )
    data_cutoff = ("History: 2024 R1–24, 2025 R1–24, 2026 R1–R21 race+qualifying; Qatar 2026 Qualifying "
                   "classification + FIA Doc 44 Final Starting Grid (29 Nov 2026 18:00 AST = 15:00 UTC). "
                   "No Qatar race-session data loaded.")
    pred["prediction_label"] = stage_label
    pred["prediction_generated_utc"] = generated.isoformat()
    pred["information_cutoff"] = data_cutoff
    pred["primary_model"] = f"{PRIMARY_MODEL} ({PRIMARY_CONFIG}-qualifying features)"

    pub_cols = (["predicted_position", "driver", "driver_number", "full_name", "constructor", "qualifying_position",
                 "q1", "q2", "q3", "qualifying_best_lap_s", "gap_to_pole_s", "original_grid_position",
                 "grid_penalty_places", "penalty_reason", "penalty_source", "final_grid_position",
                 "rf_raw_score", "rf_rank", "gb_raw_score", "gb_rank", "xgb_raw_score", "xgb_rank",
                 "ridge_raw_score", "ridge_rank", "model_rank_min", "model_rank_max"]
                + PRE_QUALIFYING_FEATURES + ["driver_previous_circuit_finish", "driver_circuit_avg_finish",
                                              "championship_points_before_qatar", "championship_position_before_qatar",
                                              "races_2026_before_qatar", "lusail_history_2024_2025",
                                              "teammate_quali_gap_s_qatar", "prediction_label",
                                              "prediction_generated_utc", "information_cutoff", "primary_model"])
    pub = pred[pub_cols].sort_values("predicted_position")
    pub.to_csv(FILES["prediction_csv"], index=False)
    pub.to_json(FILES["prediction_json"], orient="records", indent=2)
    exp = pred[["driver", "constructor", "final_grid_position"] +
               [c for c in pred.columns if c.startswith(("gb_", "xgb_", "ridge_"))]].sort_values("final_grid_position")
    exp.assign(note="EXPERIMENTAL — not the primary prediction").to_csv(FILES["experimental_csv"], index=False)

    # ---- Feature importance ----
    rf_final = finals[PRIMARY_MODEL].named_steps["model"]
    te = hist[masks["test"]]
    perm = permutation_importance(extras["primary_test_fitted"], te[feats], te[TARGET],
                                  scoring="neg_mean_absolute_error", n_repeats=30, random_state=RANDOM_STATE)
    ridge_coef = finals["Ridge"].named_steps["model"].coef_
    fi = pd.DataFrame({
        "feature": feats,
        "rf_impurity_importance_final_model": rf_final.feature_importances_,
        "rf_permutation_importance_test_mae_increase": perm.importances_mean,
        "rf_permutation_importance_test_std": perm.importances_std,
        "ridge_standardized_coefficient_final_model": ridge_coef,
    }).sort_values("rf_impurity_importance_final_model", ascending=False)
    fi.to_csv(FILES["feature_importance"], index=False)

    # ---- Leakage spot check: recompute one rolling feature manually ----
    rn = normalize_constructors(race)
    for d in ("RUS", "CAM", "VER"):
        prior = rn[(rn["driver"] == d)].sort_values(["season", "round"]).tail(3)
        manual = prior["finishing_position"].mean()
        got = qrows.set_index("driver").loc[d, "avg_finish_last_3"]
        assert abs(manual - got) < 1e-9, (d, manual, got)
        assert not ((prior["season"] == QATAR_SEASON) & (prior["round"] == QATAR_ROUND)).any()

    # ---- Reproducibility: refit primary and compare ----
    again = build_pipeline(PRIMARY_MODEL, get_models()[PRIMARY_MODEL]).fit(hist[feats], hist[TARGET]).predict(Xq)
    reproducible = bool(np.allclose(again, pred["rf_raw_score"].values))

    protected_after = {p: sha256(Path(p)) for p in PROTECTED_RAW}
    assert protected_before == protected_after, "PROTECTED RAW FILE CHANGED"

    manifest = {
        "event": f"{QATAR_SEASON} Round {QATAR_ROUND} {QATAR_EVENT_NAME} (Lusail International Circuit)",
        "prediction_label": stage_label,
        "prediction_generated_utc": generated.isoformat(),
        "scheduled_race_start_utc": QATAR_RACE_START_UTC.isoformat(),
        "information_cutoff": data_cutoff,
        "primary_model": {"estimator": PRIMARY_MODEL, "hyperparameters": _hyper(finals[PRIMARY_MODEL]),
                          "feature_columns": feats, "target": TARGET,
                          "training_rows": int(len(hist)),
                          "training_races": int(hist.groupby(["season", "round"]).ngroups),
                          "training_span": "2024 R1 – 2026 R21"},
        "experimental_models": {n: _hyper(p) for n, p in finals.items() if n != PRIMARY_MODEL},
        "ranking_method": "predicted_position = unique within-race rank of rf_raw_score ascending; ties "
                          "broken by official final grid position, then driver code",
        "grid_checks": grid_checks,
        "primary_refit_reproducible": reproducible,
        "environment": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__},
        "protected_raw_sha256_unchanged": protected_after,
        "sha256": {str(p.relative_to(FILES["modeling"].parents[3])): sha256(p) for p in [
            FILES["prediction_csv"], FILES["prediction_json"], FILES["experimental_csv"],
            FILES["model_comparison"], FILES["feature_importance"], FILES["modeling"],
            FILES["official_grid"], FILES["qatar_quali"], FILES["ext_race"], FILES["ext_quali"],
            Path(__file__), Path(__file__).with_name("qatar_config.py"), Path(__file__).with_name("qatar_collect.py"),
        ] + sorted((FILES["official_grid"].parent / "fia_documents").glob("*.pdf"))},
    }
    if FILES["freeze_manifest"].exists():
        raise FileExistsError(f"{FILES['freeze_manifest']} exists — frozen prediction must not be overwritten")
    FILES["freeze_manifest"].write_text(json.dumps(manifest, indent=2, default=str))

    pd.set_option("display.width", 220)
    print(stage_label)
    print(cmp_df[["configuration", "model", "train_mae", "val_mae_score", "val_mae_rank", "test_mae_score",
                  "test_mae_rank", "test_rmse_score", "test_r2_score", "test_spearman_mean_per_race",
                  "test_exact_position_accuracy", "test_top5_overlap"]].round(3).to_string(index=False))
    print("Ridge alpha (POST):", alpha)
    print(pub[["predicted_position", "driver", "constructor", "qualifying_position", "grid_penalty_places",
               "final_grid_position", "rf_raw_score", "gb_rank", "xgb_rank", "ridge_rank"]].round(3).to_string(index=False))
    print(fi.round(4).to_string(index=False))
    print("reproducible:", reproducible)
    return 0


if __name__ == "__main__":
    sys.exit(main())
