"""Qatar Grand Prix 2026 configuration.

Independent of Hungary (`src/config.py` TARGET_*) and Singapore (`src/singapore_config.py`).
Nothing in this module is imported by Hungary or Singapore code.
"""

from __future__ import annotations

from datetime import datetime, timezone

from src.config import PROJECT_ROOT

QATAR_EVENT_NAME = "Qatar Grand Prix"
QATAR_OFFICIAL_EVENT_NAME = "FORMULA 1 QATAR AIRWAYS QATAR GRAND PRIX 2026"
QATAR_SEASON = 2026
QATAR_ROUND = 22  # verified against FastF1 2026 event schedule (RoundNumber=22)
QATAR_CIRCUIT = "Lusail"  # matches FastF1 `Location` used for 2024/2025 rows in raw data
QATAR_CIRCUIT_FULL = "Lusail International Circuit"
QATAR_EVENT_FORMAT = "conventional"  # FastF1 EventFormat; NOT a sprint weekend
QATAR_RACE_LAPS = 57

# FastF1 session codes for a conventional weekend.
QATAR_SESSIONS = ("FP1", "FP2", "FP3", "Q", "R")
# Sessions allowed to feed the pre-race prediction.  "R" is forbidden.
QATAR_PRE_RACE_SESSIONS = ("FP1", "FP2", "FP3", "Q")
FORBIDDEN_PRE_RACE_SESSIONS = ("R",)

# Session start times (UTC) from FastF1 event schedule (F1 live-timing API backed).
QATAR_SESSION_START_UTC = {
    "FP1": datetime(2026, 11, 27, 13, 30, tzinfo=timezone.utc),
    "FP2": datetime(2026, 11, 27, 17, 0, tzinfo=timezone.utc),
    "FP3": datetime(2026, 11, 28, 14, 30, tzinfo=timezone.utc),
    "Q": datetime(2026, 11, 28, 18, 0, tzinfo=timezone.utc),
    "R": datetime(2026, 11, 29, 16, 0, tzinfo=timezone.utc),
}
QATAR_RACE_START_UTC = QATAR_SESSION_START_UTC["R"]

# Historical form window: every completed GP strictly before Qatar 2026 (2026 R1–R21).
QATAR_FORM_LAST_ROUND = QATAR_ROUND - 1
QATAR_EXTENSION_ROUNDS = tuple(range(17, QATAR_ROUND))  # rounds absent from protected raw CSVs

# Paths (all Qatar-specific; never protected Hungary/Singapore paths).
QATAR_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "qatar_2026"
QATAR_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "qatar_2026"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
QATAR_OUTPUT_DIR = OUTPUT_DIR / "qatar_2026"
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"
DOCS_DIR = PROJECT_ROOT / "docs"

FILES = {
    "ext_race": QATAR_RAW_DIR / "race_results_2026_r17_r21.csv",
    "ext_quali": QATAR_RAW_DIR / "qualifying_results_2026_r17_r21.csv",
    "qatar_quali": QATAR_RAW_DIR / "qatar_2026_qualifying.csv",
    "qatar_practice": QATAR_RAW_DIR / "qatar_2026_practice.csv",
    "qatar_long_runs": QATAR_RAW_DIR / "qatar_2026_practice_long_runs.csv",
    "qatar_weather": QATAR_RAW_DIR / "qatar_2026_weekend_weather.csv",
    "qatar_rcm": QATAR_RAW_DIR / "qatar_2026_quali_race_control_messages.csv",
    "official_grid": QATAR_RAW_DIR / "qatar_2026_official_starting_grid.csv",
    "collection_log": QATAR_RAW_DIR / "collection_log.json",
    "modeling": QATAR_PROCESSED_DIR / "modeling_dataset_through_r21.csv",
    "prediction_csv": PREDICTIONS_DIR / "qatar_2026_pre_race_prediction.csv",
    "prediction_json": PREDICTIONS_DIR / "qatar_2026_pre_race_prediction.json",
    "experimental_csv": PREDICTIONS_DIR / "qatar_2026_experimental_model_predictions.csv",
    "model_comparison": OUTPUT_DIR / "qatar_2026_model_comparison.csv",
    "feature_importance": OUTPUT_DIR / "qatar_2026_feature_importance.csv",
    "snapshot": OUTPUT_DIR / "qatar_2026_prediction_snapshot.md",
    "data_audit": OUTPUT_DIR / "qatar_2026_data_audit.md",
    "grid_audit": OUTPUT_DIR / "qatar_2026_starting_grid_audit.md",
    "freeze_manifest": OUTPUT_DIR / "qatar_2026_freeze_manifest.json",
    "post_race_eval": OUTPUT_DIR / "qatar_2026_post_race_evaluation.md",
    "post_race_eval_csv": OUTPUT_DIR / "qatar_2026_post_race_evaluation.csv",
}

RANDOM_STATE = 42


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
