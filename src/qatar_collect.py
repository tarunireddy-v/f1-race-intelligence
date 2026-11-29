"""Qatar 2026 data collection (writes ONLY under data/raw/qatar_2026/).

1. 2026 R17–R21 Race + Qualifying results (absent from the protected raw CSVs) via the
   existing pure extractor ``src.data_loader.collect_event_sessions`` (returns frames, writes nothing).
2. Qatar 2026 weekend: FP1, FP2, FP3, Qualifying (results, laps, weather, race-control messages).

Hard guard: the Qatar 2026 Race session ("R") is never loaded by this module.

Usage:
    python -m src.qatar_collect --history     # R17–R21
    python -m src.qatar_collect --weekend     # Qatar FP1–FP3 + Q
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import fastf1
import numpy as np
import pandas as pd

from src.data_loader import collect_event_sessions, enable_cache, extract_qualifying_results
from src.qatar_config import (
    FILES,
    FORBIDDEN_PRE_RACE_SESSIONS,
    QATAR_EVENT_NAME,
    QATAR_EXTENSION_ROUNDS,
    QATAR_RAW_DIR,
    QATAR_ROUND,
    QATAR_SEASON,
    utc_now,
)

logger = logging.getLogger(__name__)


def _guard(season: int, rnd: int, session: str) -> None:
    if season == QATAR_SEASON and rnd == QATAR_ROUND and session in FORBIDDEN_PRE_RACE_SESSIONS:
        raise RuntimeError("LEAKAGE GUARD: Qatar 2026 race session must not be loaded pre-race.")


def _append_log(entry: dict) -> None:
    path = FILES["collection_log"]
    log = json.loads(path.read_text()) if path.exists() else []
    log.append(entry)
    path.write_text(json.dumps(log, indent=2, default=str))


def _quali_results_fallback(rnd: int) -> pd.DataFrame:
    """Qualifying from session.results only. Best lap = min(Q1, Q2, Q3) when laps are unavailable.

    Column contract identical to src.data_loader.extract_qualifying_results; the column
    ``best_lap_source`` records which definition was used.
    """
    _guard(QATAR_SEASON, rnd, "Q")
    s = fastf1.get_session(QATAR_SEASON, rnd, "Q")
    s.load(laps=True, telemetry=False, weather=False, messages=False)
    try:
        return extract_qualifying_results(s, QATAR_SEASON).assign(best_lap_source="valid_laps_min")
    except Exception:
        pass
    ev = s.event
    res = s.results
    best = res[["Q1", "Q2", "Q3"]].apply(lambda c: c.dt.total_seconds()).min(axis=1)
    df = pd.DataFrame(
        {
            "season": QATAR_SEASON,
            "round": int(ev["RoundNumber"]),
            "race_name": str(ev["EventName"]),
            "circuit": str(ev["Location"]),
            "race_date": pd.Timestamp(ev["EventDate"]).date().isoformat(),
            "driver": res["Abbreviation"].values,
            "qualifying_position": res["Position"].values,
            "qualifying_best_lap_s": best.values,
        }
    )
    df["gap_to_pole_s"] = df["qualifying_best_lap_s"] - df["qualifying_best_lap_s"].min()
    df["best_lap_source"] = np.where(df["qualifying_best_lap_s"].notna(), "min_q1_q2_q3_results", "unavailable")
    return df


def collect_history() -> None:
    schedule = fastf1.get_event_schedule(QATAR_SEASON, include_testing=False)
    races, qualis = [], []
    for rnd in QATAR_EXTENSION_ROUNDS:
        _guard(QATAR_SEASON, rnd, "R")
        name = str(schedule.loc[schedule["RoundNumber"] == rnd, "EventName"].iloc[0])
        try:
            ex = collect_event_sessions(QATAR_SEASON, rnd, name)
            race_df, quali_df = ex["race"], ex["qualifying"]
        except Exception as exc:  # laps not loadable -> extractor raises DataNotLoadedError
            logger.warning("R%s: standard extractor failed (%s); using results-only fallback", rnd, exc)
            race_df, quali_df = None, None
        if race_df is None or race_df.empty:
            from src.data_loader import extract_race_results, load_session
            race_df = extract_race_results(load_session(QATAR_SEASON, rnd, "R"), QATAR_SEASON)
        if quali_df is None or quali_df.empty or quali_df["qualifying_best_lap_s"].isna().all():
            quali_df = _quali_results_fallback(rnd)
        if race_df is None or race_df.empty:
            raise RuntimeError(f"R{rnd} {name}: race results unavailable")
        if quali_df is None or quali_df.empty:
            raise RuntimeError(f"R{rnd} {name}: qualifying results unavailable")
        races.append(race_df)
        qualis.append(quali_df)
        logger.info("R%s %s: %d race rows, %d quali rows", rnd, name, len(race_df), len(quali_df))
    race = pd.concat(races, ignore_index=True)
    quali = pd.concat(qualis, ignore_index=True)
    race.to_csv(FILES["ext_race"], index=False)
    quali.to_csv(FILES["ext_quali"], index=False)
    _append_log(
        {
            "step": "history_r17_r21",
            "retrieved_utc": utc_now().isoformat(),
            "source": "FastF1 (F1 live-timing / Ergast-compatible API) via src.data_loader.collect_event_sessions",
            "rounds": list(QATAR_EXTENSION_ROUNDS),
            "race_rows": len(race),
            "quali_rows": len(quali),
        }
    )


def _load(rnd: int, code: str, *, laps=True, weather=True, messages=False):
    _guard(QATAR_SEASON, rnd, code)
    s = fastf1.get_session(QATAR_SEASON, rnd, code)
    s.load(laps=laps, telemetry=False, weather=weather, messages=messages)
    return s


def _weather_summary(session, label: str) -> dict:
    w = session.weather_data
    if w is None or w.empty:
        return {"session": label, "available": False}
    return {
        "session": label,
        "available": True,
        "air_temp_mean_c": round(float(w["AirTemp"].mean()), 1),
        "track_temp_mean_c": round(float(w["TrackTemp"].mean()), 1),
        "track_temp_max_c": round(float(w["TrackTemp"].max()), 1),
        "humidity_mean_pct": round(float(w["Humidity"].mean()), 1),
        "wind_speed_mean_ms": round(float(w["WindSpeed"].mean()), 2),
        "wind_speed_max_ms": round(float(w["WindSpeed"].max()), 2),
        "rainfall_any": bool(w["Rainfall"].any()),
        "samples": int(len(w)),
    }


def _long_runs(session, label: str) -> pd.DataFrame:
    """Per driver/stint: stints of >=5 consecutive green, accurate laps on one compound.

    Fuel load is unknown, so pace is NOT fuel-corrected — supplementary context only.
    """
    laps = session.laps
    if laps is None or laps.empty:
        return pd.DataFrame()
    lp = laps.copy()
    lp = lp[lp["LapTime"].notna() & lp["PitInTime"].isna() & lp["PitOutTime"].isna()]
    if "IsAccurate" in lp.columns:
        lp = lp[lp["IsAccurate"].astype("boolean").fillna(False)]
    if "TrackStatus" in lp.columns:
        lp = lp[lp["TrackStatus"].astype(str) == "1"]
    lp["lap_s"] = lp["LapTime"].dt.total_seconds()
    rows = []
    for (drv, stint), g in lp.groupby(["Driver", "Stint"]):
        if len(g) < 5:
            continue
        # drop laps >107% of stint median (traffic / cool-down laps)
        med = g["lap_s"].median()
        g = g[g["lap_s"] <= med * 1.07]
        if len(g) < 5:
            continue
        rows.append(
            {
                "session": label,
                "driver": drv,
                "team": g["Team"].iloc[0],
                "stint": int(stint),
                "compound": g["Compound"].iloc[0],
                "laps": int(len(g)),
                "median_lap_s": round(float(g["lap_s"].median()), 3),
                "mean_lap_s": round(float(g["lap_s"].mean()), 3),
                "deg_s_per_lap": round(float(np.polyfit(g["LapNumber"], g["lap_s"], 1)[0]), 4),
                "tyre_life_start": g["TyreLife"].min(),
            }
        )
    return pd.DataFrame(rows)


def collect_weekend() -> None:
    """FP1–FP3 + Q. Each session is attempted; unavailable data is logged, never fabricated."""
    status, practice_rows, long_runs, weather = [], [], [], []
    for code in ("FP1", "FP2", "FP3"):
        _guard(QATAR_SEASON, QATAR_ROUND, code)
        s = fastf1.get_session(QATAR_SEASON, QATAR_ROUND, code)
        try:
            s.load(laps=True, telemetry=False, weather=True, messages=False)
            lp = s.laps.copy()
        except Exception as exc:
            status.append({"session": code, "available": False, "detail": f"{type(exc).__name__}: {exc}"[:200]})
            continue
        if lp.empty:
            status.append({"session": code, "available": False, "detail": "no laps"})
            continue
        lp = lp[lp["LapTime"].notna()]
        if "Deleted" in lp.columns:
            lp = lp[~lp["Deleted"].astype("boolean").fillna(False)]
        lp["lap_s"] = lp["LapTime"].dt.total_seconds()
        best = lp.groupby(["Driver", "Team"]).agg(best_lap_s=("lap_s", "min"), laps=("lap_s", "count")).reset_index()
        best["session"] = code
        best["gap_to_fastest_s"] = best["best_lap_s"] - best["best_lap_s"].min()
        best["session_position"] = best["best_lap_s"].rank(method="min").astype(int)
        practice_rows.append(best)
        long_runs.append(_long_runs(s, code))
        weather.append(_weather_summary(s, code))
        status.append({"session": code, "available": True, "detail": f"{len(best)} drivers"})

    _guard(QATAR_SEASON, QATAR_ROUND, "Q")
    q = fastf1.get_session(QATAR_SEASON, QATAR_ROUND, "Q")
    q.load(laps=True, telemetry=False, weather=True, messages=True)
    assert q.event["EventName"] == QATAR_EVENT_NAME and int(q.event["RoundNumber"]) == QATAR_ROUND
    res = q.results.copy()
    quali = pd.DataFrame(
        {
            "season": QATAR_SEASON,
            "round": QATAR_ROUND,
            "race_name": QATAR_EVENT_NAME,
            "driver": res["Abbreviation"].values,
            "driver_number": res["DriverNumber"].astype(int).values,
            "full_name": res["FullName"].values,
            "constructor_fastf1": res["TeamName"].values,
            "qualifying_position_fastf1": res["Position"].values,
            "q1_s_fastf1": res["Q1"].dt.total_seconds().values,
            "q2_s_fastf1": res["Q2"].dt.total_seconds().values,
            "q3_s_fastf1": res["Q3"].dt.total_seconds().values,
        }
    )
    quali.to_csv(FILES["qatar_quali"], index=False)
    laps_ok = True
    try:
        _ = q.laps
    except Exception:
        laps_ok = False
    status.append(
        {
            "session": "Q",
            "available": True,
            "detail": f"{len(quali)} classified; lap times in FastF1 results: "
            f"{int(quali[['q1_s_fastf1','q2_s_fastf1','q3_s_fastf1']].notna().any(axis=1).sum())}; laps loaded: {laps_ok}",
        }
    )
    try:
        weather.append(_weather_summary(q, "Q"))
    except Exception as exc:
        weather.append({"session": "Q", "available": False, "detail": str(exc)[:120]})
    try:
        rcm = q.race_control_messages
        if rcm is not None and not rcm.empty:
            rcm.to_csv(FILES["qatar_rcm"], index=False)
    except Exception:
        status.append({"session": "Q_race_control_messages", "available": False, "detail": "not loaded"})

    if practice_rows:
        pd.concat(practice_rows, ignore_index=True).to_csv(FILES["qatar_practice"], index=False)
    lr = [d for d in long_runs if not d.empty]
    if lr:
        pd.concat(lr, ignore_index=True).to_csv(FILES["qatar_long_runs"], index=False)
    if weather:
        pd.DataFrame(weather).to_csv(FILES["qatar_weather"], index=False)
    _append_log(
        {
            "step": "qatar_weekend_fp1_fp2_fp3_q",
            "retrieved_utc": utc_now().isoformat(),
            "source": "FastF1 3.8.3 (F1 live-timing API + results API)",
            "event": f"{QATAR_SEASON} R{QATAR_ROUND} {QATAR_EVENT_NAME}",
            "race_session_loaded": False,
            "session_status": status,
        }
    )
    for s_ in status:
        logger.info("%s", s_)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")
    fastf1.set_log_level("WARNING")
    p = argparse.ArgumentParser()
    p.add_argument("--history", action="store_true")
    p.add_argument("--weekend", action="store_true")
    a = p.parse_args(argv)
    enable_cache()
    QATAR_RAW_DIR.mkdir(parents=True, exist_ok=True)
    if a.weekend:
        collect_weekend()
    if a.history:
        collect_history()
    return 0


if __name__ == "__main__":
    sys.exit(main())
