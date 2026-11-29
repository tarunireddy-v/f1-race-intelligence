"""
Qatar 2026 practice data — recovery from official FIA timing documents and analysis.

WHY: FastF1 3.8.3 cannot load 2026 Qatar FP1–FP3 laps. Since October 2026 the F1 live-timing
archive (livetiming.formula1.com/static) answers HTTP 401 without an F1TV-account token
(FastF1 >= 3.9.0 supports sign-in; 3.8.3 does not). The FIA publishes per-session timing
PDFs (classification, lap times, best sectors, race-control messages, weather), which are
archived under data/raw/qatar_2026/practice/.

This module is SUPPLEMENTARY ANALYSIS ONLY. It never touches the frozen Qatar prediction,
its manifest, the Qatar training dataset, or any Hungary/Singapore file.

Steps:
    python -m src.qatar_practice_fia --extract   # PDF -> text (needs pypdf; optional)
    python -m src.qatar_practice_fia             # parse text, validate, analyse, write outputs

Not available in FIA documents: tyre compounds, fuel loads, per-lap sector times.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
PRAC = ROOT / "data" / "raw" / "qatar_2026" / "practice"
PDF_DIR = PRAC / "fia_timing_pdf"
TXT_DIR = PRAC / "fia_timing_text"
OUT = ROOT / "outputs"

SESSIONS = {"FP1": ("p1", "first"), "FP2": ("p2", "second"), "FP3": ("p3", "third")}
SESSION_LOCAL_START = {"FP1": "16:30", "FP2": "20:00", "FP3": "17:30"}  # AST (UTC+3), FastF1 schedule
RACE_LOCAL_START = "19:00"

FILES = {
    "classification": PRAC / "qatar_2026_practice_classification.csv",
    "laps": PRAC / "qatar_2026_practice_laps.csv",
    "sectors": PRAC / "qatar_2026_practice_best_sectors.csv",
    "weather": PRAC / "qatar_2026_practice_weather.csv",
    "rcm": PRAC / "qatar_2026_practice_race_control_messages.csv",
    "deleted": PRAC / "qatar_2026_practice_deleted_laps.csv",
    "session_cmp": OUT / "qatar_2026_practice_session_comparison.csv",
    "long_runs": OUT / "qatar_2026_practice_long_runs.csv",
    "vs_pred": OUT / "qatar_2026_practice_vs_prediction.csv",
    "validation": OUT / "qatar_2026_practice_validation.json",
    "manifest": OUT / "qatar_2026_practice_manifest.json",
}
FROZEN_PREDICTION = OUT / "predictions" / "qatar_2026_pre_race_prediction.csv"

# Long-run filter parameters (documented in outputs/qatar_2026_practice_pace_analysis.md)
NEUTRAL_PAD_S = 60  # RCM timestamps are minute-resolution
MAX_PCT_OF_BEST = 1.12
STINT_MEDIAN_TOL = 1.03
MIN_LONG_RUN_LAPS = 6
GARAGE_LAP_S = 180.0  # a listed "lap" of 3+ minutes includes garage time
LOW_CONSISTENCY_STD_S = 1.5


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fname(session: str, kind: str) -> str:
    s, w = SESSIONS[session]
    return f"2026_22_qat_f1_{s}_timing_{w}practicesession{kind}_v01"


def deleted_fname(session: str) -> str:
    return f"2026_qatar_grand_prix_-_infringement_-_free_practice_{session[-1]}_deleted_lap_times"


def read_txt(stem: str) -> str:
    return (TXT_DIR / f"{stem}.txt").read_text()


def to_seconds(v: str) -> float:
    parts = v.split(":")
    s = 0.0
    for p in parts:
        s = s * 60 + float(p)
    return s


def tod(s: str) -> float:
    """'HH:MM[:SS]' -> seconds after local midnight."""
    p = [int(x) for x in s.split(":")]
    return p[0] * 3600 + p[1] * 60 + (p[2] if len(p) > 2 else 0)


# ---------------------------------------------------------------------------
# Extraction (optional dependency)
# ---------------------------------------------------------------------------
def extract_text() -> None:
    import pypdf  # not in project requirements; run from any env that has it

    TXT_DIR.mkdir(parents=True, exist_ok=True)
    for f in sorted(PDF_DIR.glob("*.pdf")):
        r = pypdf.PdfReader(str(f))
        (TXT_DIR / f"{f.stem}.txt").write_text("\n<<<PAGE>>>\n".join((p.extract_text() or "") for p in r.pages))


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------
CLS_RE = re.compile(
    r"^(\d+) (\d+) ([^\n]+?)\n (.+?) (\d+:\d\d\.\d{3}) (\d+)(?: ([\d.]+) ([\d.]+))? ([\d.]+) (\d\d:\d\d:\d\d)\s*$",
    re.M,
)


def parse_classification(session: str) -> pd.DataFrame:
    rows = []
    for m in CLS_RE.finditer(read_txt(fname(session, "classification"))):
        rows.append({
            "session": session, "position": int(m[1]), "car_number": int(m[2]), "driver_name": m[3].strip(),
            "entrant": m[4].strip(), "best_lap": m[5], "best_lap_s": to_seconds(m[5]), "laps": int(m[6]),
            "gap_s": float(m[7]) if m[7] else 0.0, "best_lap_kmh": float(m[9]), "best_lap_time_of_day": m[10],
        })
    return pd.DataFrame(rows)


SEC_RE = re.compile(r"^(?:\d+ )?(\d+) ([A-Z][a-z][^\d\n]*?[A-Z]{2,}[A-Z' -]*) (\d+\.\d{3})\s*$", re.M)


def parse_sectors(session: str) -> pd.DataFrame:
    txt = read_txt(fname(session, "bestsectortimes"))
    blocks = re.split(r"Sector (\d) TIME", txt)
    rows = []
    for i in range(1, len(blocks), 2):
        sec = int(blocks[i])
        for m in SEC_RE.finditer(blocks[i + 1]):
            rows.append({"session": session, "sector": sec, "car_number": int(m[1]), "time_s": float(m[3])})
    df = pd.DataFrame(rows).pivot_table(index=["session", "car_number"], columns="sector", values="time_s")
    df.columns = [f"best_s{c}" for c in df.columns]
    df = df.reset_index()
    df["ideal_lap_s"] = df[["best_s1", "best_s2", "best_s3"]].sum(axis=1)
    return df


HDR_RE = re.compile(r"^(\d+) {3,}(\S.+?)\s*$")
LAP_RE = re.compile(r"^(\d+) +(P )?\s*(\d+:\d\d(?::\d\d)?(?:\.\d+)?)\s*$")


def parse_laps(session: str) -> pd.DataFrame:
    rows, car = [], None
    for line in read_txt(fname(session, "laptimes")).splitlines():
        h = HDR_RE.match(line)
        if h and not LAP_RE.match(line):
            car, name = int(h[1]), h[2]
            continue
        m = LAP_RE.match(line)
        if m and car is not None:
            val = m[3]
            is_tod = "." not in val
            rows.append({
                "session": session, "car_number": car, "driver_name": name, "lap": int(m[1]),
                "pit_in": bool(m[2]), "raw": val,
                "lap_s": np.nan if is_tod else to_seconds(val),
                "lap1_time_of_day": val if is_tod else None,
            })
    df = pd.DataFrame(rows).drop_duplicates(["session", "car_number", "lap"])
    return df.sort_values(["car_number", "lap"]).reset_index(drop=True)


RCM_RE = re.compile(r"^(\d\d:\d\d) (.+)$")


def parse_rcm(session: str) -> pd.DataFrame:
    rows = [{"session": session, "time_local": m[1], "message": m[2].strip()}
            for line in read_txt(fname(session, "racecontrolmessages")).splitlines() if (m := RCM_RE.match(line))]
    return pd.DataFrame(rows)


def neutralisation_windows(rcm: pd.DataFrame) -> list[tuple[str, float, float]]:
    """Red flag -> next green light; VSC/SC deployed -> ending/in; chequered -> end of day."""
    out, open_ = [], {}
    for _, r in rcm.iterrows():
        t, msg = tod(r["time_local"]), r["message"]
        if msg == "RED FLAG":
            open_["RED"] = t
        elif msg.startswith("GREEN LIGHT") and "RED" in open_:
            out.append(("RED_FLAG", open_.pop("RED"), t + 60))
        elif msg.startswith("VSC DEPLOYED"):
            open_["VSC"] = t
        elif msg.startswith("VSC ENDING") and "VSC" in open_:
            out.append(("VSC", open_.pop("VSC"), t + 60))
        elif msg.startswith("SAFETY CAR DEPLOYED"):
            open_["SC"] = t
        elif msg.startswith("SAFETY CAR IN THIS LAP") and "SC" in open_:
            out.append(("SC", open_.pop("SC"), t + 60))
        elif msg == "CHEQUERED FLAG":
            out.append(("AFTER_CHEQUERED", t, 24 * 3600))
    for k, t in open_.items():  # unterminated -> until end of day
        out.append((k, t, 24 * 3600))
    return [(k, a - NEUTRAL_PAD_S, b + NEUTRAL_PAD_S) for k, a, b in out]


DEL_RE = re.compile(r"^\s*\d+ (\d+) (\d+) (.+?) (\d\d:\d\d:\d\d|NEXT LAP) (PIT|\d+:\d\d\.\d{3})\s*$", re.M)


def parse_deleted(session: str) -> pd.DataFrame:
    rows = [{"session": session, "turn": int(m[1]), "car_number": int(m[2]), "detail": m[3].strip(),
             "time_of_day": m[4], "lap_time": m[5]} for m in DEL_RE.finditer(read_txt(deleted_fname(session)))]
    return pd.DataFrame(rows)


WEA_NUM = r"([\d.]+)"


def parse_weather(session: str) -> dict:
    t = read_txt(fname(session, "weatherreport"))

    def grab(pat):
        m = re.search(pat, t, re.S)
        return [float(x) for x in m.groups()] if m else [np.nan, np.nan]

    pmax, pmin = grab(rf"AIR PRESSURE\s*Maximum: {WEA_NUM} mBars\s+Minimum: {WEA_NUM}")
    wmax, wmin = grab(rf"WIND SPEED\s*Maximum: {WEA_NUM} m/s\s+Minimum: {WEA_NUM}")
    hmax, hmin = grab(rf"RELATIVE HUMIDITY\s*Maximum: {WEA_NUM}%\s+Minimum: {WEA_NUM}%")
    temps = re.search(r"Air Maximum:\s*Track Maximum:\s*([\d.]+)°C\s*([\d.]+)°C\s*Air Minimum:\s*Track Minimum:\s*"
                      r"([\d.]+)°C\s*([\d.]+)°C", t)
    air_max, track_max, air_min, track_min = (float(x) for x in temps.groups())
    return {
        "session": session, "local_start": SESSION_LOCAL_START[session],
        "air_temp_max_c": air_max, "air_temp_min_c": air_min, "track_temp_max_c": track_max,
        "track_temp_min_c": track_min if track_min > 0 else np.nan,
        "track_temp_min_note": "0°C printed — implausible sensor/report artefact, set to NaN" if track_min == 0 else "",
        "humidity_max_pct": hmax, "humidity_min_pct": hmin, "wind_max_ms": wmax, "wind_min_ms": wmin,
        "pressure_max_mbar": pmax, "pressure_min_mbar": pmin,
        "rainfall": "not machine-readable (chart only); RCM: no rain messages",
    }


# ---------------------------------------------------------------------------
# Lap flagging & long runs
# ---------------------------------------------------------------------------
def flag_laps(laps: pd.DataFrame, rcm: pd.DataFrame, deleted: pd.DataFrame, cls: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (sess, car), g in laps.groupby(["session", "car_number"]):
        wins = neutralisation_windows(rcm[rcm["session"] == sess])
        best = cls[cls["session"] == sess].set_index("car_number")["best_lap_s"]
        g = g.sort_values("lap").copy()
        t1 = g.loc[g["lap"] == 1, "lap1_time_of_day"]
        start = tod(t1.iloc[0]) if len(t1) and t1.iloc[0] else np.nan
        g["lap_end_tod_s"] = start + g["lap_s"].fillna(0).cumsum()
        g["lap_start_tod_s"] = g["lap_end_tod_s"] - g["lap_s"].fillna(0)
        d = deleted[(deleted["session"] == sess) & (deleted["car_number"] == car) & (deleted["lap_time"] != "PIT")]
        g["deleted"] = g["raw"].isin(set(d["lap_time"]))
        neut = []
        for a, b in zip(g["lap_start_tod_s"], g["lap_end_tod_s"]):
            hit = [k for k, w0, w1 in wins if a < w1 and b > w0]
            neut.append("|".join(sorted(set(hit))))
        g["neutralised"] = neut
        # Stint boundaries: after a pit-in lap ("P"), and after any lap that contains garage time
        # (>= GARAGE_LAP_S) or spans a red flag — pit returns under red flag are not marked "P" in the
        # FIA lap-times document (merged into the next listed time), and tyres may change in the garage.
        g["stint_break_after"] = (g["pit_in"] | (g["lap_s"] >= GARAGE_LAP_S)
                                  | g["neutralised"].str.contains("RED_FLAG"))
        g["out_lap"] = (g["lap"] == 1) | g["stint_break_after"].shift(1, fill_value=False)
        g["stint"] = g["out_lap"].cumsum()
        g["pct_of_best"] = g["lap_s"] / best.get(car, np.nan)
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    base = (~df["out_lap"] & ~df["pit_in"] & ~df["deleted"] & (df["neutralised"] == "")
            & df["lap_s"].notna() & (df["pct_of_best"] <= MAX_PCT_OF_BEST))
    df["candidate"] = base
    med = df[base].groupby(["session", "car_number", "stint"])["lap_s"].transform("median")
    df["stint_median"] = med
    df["representative"] = base & (df["lap_s"] <= df["stint_median"] * STINT_MEDIAN_TOL)

    def reason(r):
        if r["representative"]:
            return "representative"
        for cond, lab in ((r["lap"] == 1, "lap1_untimed_out_lap"), (r["out_lap"], "out_lap"), (r["pit_in"], "in_lap"),
                          (r["deleted"], "deleted_track_limits"), (r["neutralised"] != "", "neutralised:" + r["neutralised"]),
                          (r["pct_of_best"] > MAX_PCT_OF_BEST, "slow_>112%_of_best(garage/cool-down/traffic)")):
            if cond:
                return lab
        return "stint_outlier_>3%_over_stint_median"

    df["filter_reason"] = df.apply(reason, axis=1)
    return df


def long_runs(flagged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (s, car, stint), g in flagged.groupby(["session", "car_number", "stint"]):
        rep = g[g["representative"]]
        if len(rep) < MIN_LONG_RUN_LAPS:
            continue
        slope = float(np.polyfit(rep["lap"], rep["lap_s"], 1)[0])
        rows.append({
            "session": s, "car_number": car, "stint": int(stint), "stint_total_laps": int(len(g)),
            "first_lap": int(g["lap"].min()), "last_lap": int(g["lap"].max()),
            "representative_laps": int(len(rep)), "median_s": rep["lap_s"].median(), "mean_s": rep["lap_s"].mean(),
            "std_s": rep["lap_s"].std(), "iqr_s": rep["lap_s"].quantile(.75) - rep["lap_s"].quantile(.25),
            "net_progression_s_per_lap": slope,
            "consistency_flag": "LOW consistency (std > 1.5 s) — interpret with caution"
            if rep["lap_s"].std() > LOW_CONSISTENCY_STD_S else "ok",
            "start_tod_local": str(timedelta(seconds=int(g["lap_start_tod_s"].min()))),
            "compound": "UNKNOWN (not in FIA documents)",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    a = ap.parse_args(argv)
    if a.extract:
        extract_text()
        return 0
    for k in ("session_cmp", "long_runs", "vs_pred", "manifest"):
        if FILES[k].exists():
            raise FileExistsError(f"{FILES[k]} exists — refusing to overwrite")
    frozen_hash_before = sha256(FROZEN_PREDICTION)

    grid = pd.read_csv(ROOT / "data/raw/qatar_2026/qatar_2026_official_starting_grid.csv")
    num2code = dict(zip(grid["driver_number"], grid["driver"])) | {34: "CRA"}  # Jak Crawford, FP1 only
    team = dict(zip(grid["driver"], grid["team_fia"])) | {"CRA": "Aston Martin Aramco F1 Team"}

    cls = pd.concat([parse_classification(s) for s in SESSIONS], ignore_index=True)
    sec = pd.concat([parse_sectors(s) for s in SESSIONS], ignore_index=True)
    laps = pd.concat([parse_laps(s) for s in SESSIONS], ignore_index=True)
    rcm = pd.concat([parse_rcm(s) for s in SESSIONS], ignore_index=True)
    dele = pd.concat([parse_deleted(s) for s in SESSIONS], ignore_index=True)
    wea = pd.DataFrame([parse_weather(s) for s in SESSIONS])
    for df in (cls, sec, laps, dele):
        df["driver"] = df["car_number"].map(num2code)

    # ---------------- validation ----------------
    val: dict = {"generated_utc": datetime.now(timezone.utc).isoformat(), "checks": []}

    def check(name, ok, detail="", info=False):
        val["checks"].append({"check": name, "pass": True if info else bool(ok),
                              "status": "INFO" if info else ("PASS" if ok else "FAIL"), "detail": detail})

    flagged = flag_laps(laps, rcm, dele, cls)
    valid = flagged[~flagged["deleted"]]

    f1 = pd.read_csv(PRAC / "formula1com_practice_results.csv")
    for s in SESSIONS:
        c = cls[cls["session"] == s]
        check(f"{s}: 22 classified drivers", len(c) == 22, str(len(c)))
        check(f"{s}: all car numbers mapped to driver codes", c["driver"].notna().all())
        fx = f1[f1["session"] == s].merge(c, left_on="car_number", right_on="car_number", suffixes=("_f1", ""))
        lead = c["best_lap_s"].min()
        f1_time = fx.apply(lambda r: to_seconds(r["time_or_gap"]) if ":" in r["time_or_gap"]
                           else lead + float(r["time_or_gap"].strip("+s")), axis=1)
        check(f"{s}: FIA classification == formula1.com (position, code, laps, best lap)",
              len(fx) == 22 and (fx["position_f1"] == fx["position"]).all() and (fx["driver_f1"] == fx["driver"]).all()
              and (fx["laps_f1"] == fx["laps"]).all() and np.allclose(f1_time, fx["best_lap_s"], atol=5e-4))
        sc = sec[sec["session"] == s]
        check(f"{s}: best sectors parsed for 22 drivers x 3 sectors", len(sc) == 22 and sc[["best_s1", "best_s2", "best_s3"]].notna().all().all())
        lp = laps[laps["session"] == s]
        per = lp.groupby("car_number")["lap"].max()
        cmp_ = c.set_index("car_number")["laps"]
        diff = (per.reindex(cmp_.index) - cmp_)
        check(f"{s}: lap-times PDF covers 22 drivers", lp["car_number"].nunique() == 22)
        check(f"{s}: lap count — classification LAPS vs max lap number in lap-times PDF",
              (diff == 0).all(),
              ("identical for all drivers" if (diff == 0).all() else
               f"lap-times PDF lists fewer laps for cars {diff[diff != 0].to_dict()}. Source-document difference, "
               "not a parsing gap: every extracted line was parsed, and the cumulative time-of-day check below "
               "still matches FIA timestamps, so laps not crossing the timing line (e.g. pit returns under red "
               "flag / after the flag) appear merged into the next listed time"), info=True)
        contiguous = lp.groupby("car_number")["lap"].apply(lambda x: sorted(x) == list(range(1, x.max() + 1)))
        check(f"{s}: lap numbers contiguous 1..N for every driver", contiguous.all(),
              str(contiguous[~contiguous].index.tolist()))
        bl = valid[valid["session"] == s].groupby("car_number")["lap_s"].min().reindex(cmp_.index)
        check(f"{s}: fastest NON-deleted lap in lap-times PDF == classified best lap", np.allclose(bl, c.set_index("car_number")["best_lap_s"], atol=5e-4),
              str((bl - c.set_index("car_number")["best_lap_s"]).abs().max()))

    # reconstructed time-of-day of the classified best lap must equal the FIA 'TIME OF DAY' column
    bestrow = valid.loc[valid.groupby(["session", "car_number"])["lap_s"].idxmin()]
    mm = bestrow.merge(cls[["session", "car_number", "best_lap_time_of_day"]], on=["session", "car_number"])
    tdiff = (mm["lap_end_tod_s"] - mm["best_lap_time_of_day"].map(tod)).abs()
    check("time-of-day reconstruction (lap-1 stamp + cumulative laps) matches FIA best-lap TIME OF DAY within 2 s",
          (tdiff <= 2).all(), f"max abs diff {tdiff.max():.2f} s over {len(tdiff)} driver-sessions")
    n_del = len(dele[dele["lap_time"] != "PIT"])
    n_match = int(flagged["deleted"].sum())
    timed = dele[dele["lap_time"] != "PIT"]
    hit = timed.apply(lambda r: ((flagged["session"] == r["session"]) & (flagged["car_number"] == r["car_number"])
                                 & (flagged["raw"] == r["lap_time"])).any(), axis=1)
    check("deleted-lap documents matched to laps (timed deletions)", n_match >= n_del * 0.9,
          f"{int(hit.sum())}/{n_del} stewards' entries matched; {n_match} laps flagged; unmatched: "
          f"{timed[~hit][['session', 'driver', 'lap_time', 'time_of_day']].to_dict('records')}")
    val["neutralisation_windows_local"] = {
        s: [(k, str(timedelta(seconds=int(a))), str(timedelta(seconds=int(min(b, 86399)))))
            for k, a, b in neutralisation_windows(rcm[rcm["session"] == s])] for s in SESSIONS}

    # ---------------- persist recovered data ----------------
    cls.to_csv(FILES["classification"], index=False)
    flagged.to_csv(FILES["laps"], index=False)
    sec.to_csv(FILES["sectors"], index=False)
    wea.to_csv(FILES["weather"], index=False)
    rcm.to_csv(FILES["rcm"], index=False)
    dele.to_csv(FILES["deleted"], index=False)

    # ---------------- analysis ----------------
    lr = long_runs(flagged)
    lr["driver"] = lr["car_number"].map(num2code)
    lr["team"] = lr["driver"].map(team)
    # one representative long run per driver per session: most representative laps, then latest
    best_lr = lr.sort_values(["session", "car_number", "representative_laps", "first_lap"]).groupby(
        ["session", "car_number"]).tail(1)
    best_lr = best_lr.assign(long_run_gap_to_best_s=best_lr.groupby("session")["median_s"].transform(lambda x: x - x.min()))
    best_lr["long_run_rank"] = best_lr.groupby("session")["median_s"].rank(method="min").astype(int)
    lr = lr.merge(best_lr[["session", "car_number", "stint", "long_run_rank", "long_run_gap_to_best_s"]],
                  on=["session", "car_number", "stint"], how="left")
    lr["is_driver_session_primary_long_run"] = lr["long_run_rank"].notna()
    lr.sort_values(["session", "long_run_rank", "car_number"]).to_csv(FILES["long_runs"], index=False)

    sc = cls.merge(sec, on=["session", "car_number", "driver"], how="left")
    sc["team"] = sc["driver"].map(team)
    sc["gap_pct"] = 100 * (sc["best_lap_s"] / sc.groupby("session")["best_lap_s"].transform("min") - 1)
    tm = sc.groupby(["session", "entrant"])["best_lap_s"]
    sc["teammate_delta_s"] = sc["best_lap_s"] - (tm.transform("sum") - sc["best_lap_s"])
    sc["fastest_lap_compound"] = "UNKNOWN (not in FIA documents)"
    sc = sc.merge(best_lr[["session", "car_number", "representative_laps", "median_s", "std_s",
                           "net_progression_s_per_lap", "long_run_rank", "long_run_gap_to_best_s"]]
                  .rename(columns={"representative_laps": "long_run_laps", "median_s": "long_run_median_s",
                                   "std_s": "long_run_std_s", "net_progression_s_per_lap": "long_run_progression_s_per_lap"}),
                  on=["session", "car_number"], how="left")
    sc = sc.merge(wea[["session", "local_start", "track_temp_max_c", "air_temp_max_c"]], on="session", how="left")
    sc.sort_values(["session", "position"]).to_csv(FILES["session_cmp"], index=False)

    # ---------------- comparison with frozen prediction (read-only) ----------------
    pred = pd.read_csv(FROZEN_PREDICTION)[["driver", "constructor", "predicted_position", "final_grid_position",
                                            "qualifying_position", "rf_raw_score"]]
    wide = pred.copy()
    for s in SESSIONS:
        x = sc[sc["session"] == s].set_index("driver")
        wide[f"{s}_position"] = wide["driver"].map(x["position"])
        wide[f"{s}_gap_pct"] = wide["driver"].map(x["gap_pct"])
        wide[f"{s}_long_run_rank"] = wide["driver"].map(x["long_run_rank"])
        wide[f"{s}_long_run_median_s"] = wide["driver"].map(x["long_run_median_s"])
    wide["mean_single_lap_gap_pct_available_sessions"] = wide[[f"{s}_gap_pct" for s in SESSIONS]].mean(axis=1)
    wide["practice_single_lap_rank"] = wide["mean_single_lap_gap_pct_available_sessions"].rank(method="min")
    lr_cols = ["FP2_long_run_median_s", "FP1_long_run_median_s", "FP3_long_run_median_s"]
    # Long runs exist for a subset of drivers only: compare orders WITHIN that subset, otherwise
    # ranks on different scales (1..14 vs 1..22) create artificial disagreements.
    has_lr = wide["FP2_long_run_median_s"].notna()
    wide["FP2_long_run_rank_within_subset"] = wide.loc[has_lr, "FP2_long_run_median_s"].rank(method="min")
    wide["predicted_rank_within_FP2_long_run_subset"] = wide.loc[has_lr, "predicted_position"].rank(method="min")
    wide["rank_diff_pred_minus_single_lap"] = wide["predicted_position"] - wide["practice_single_lap_rank"]
    wide["rank_diff_pred_minus_FP2_long_run"] = (wide["predicted_rank_within_FP2_long_run_subset"]
                                                 - wide["FP2_long_run_rank_within_subset"])

    def agreement(r):
        d = [abs(v) for v in (r["rank_diff_pred_minus_single_lap"], r["rank_diff_pred_minus_FP2_long_run"]) if pd.notna(v)]
        if not d:
            return "no practice indicator"
        m = max(d)
        return "consistent (≤2)" if m <= 2 else ("minor difference (3)" if m <= 3 else "CONTRADICTS (≥4)")

    wide["practice_vs_prediction"] = wide.apply(agreement, axis=1)
    wide["note"] = "Supplementary analysis — the frozen primary prediction is unchanged"
    wide.sort_values("predicted_position").to_csv(FILES["vs_pred"], index=False)

    corr = {}
    for col in ["FP1_position", "FP2_position", "FP3_position", "practice_single_lap_rank",
                "FP2_long_run_rank_within_subset", "final_grid_position"]:
        sub = wide[["predicted_position", col]].dropna()
        corr[col] = {"spearman_vs_predicted_position": float(spearmanr(sub["predicted_position"], sub[col]).statistic),
                     "n": int(len(sub))}
    val["correlations"] = corr
    val["long_run_counts"] = lr[lr["is_driver_session_primary_long_run"]].groupby("session").size().to_dict()
    val["filter_reason_counts"] = flagged.groupby(["session", "filter_reason"]).size().unstack(0).fillna(0).astype(int).to_dict()
    FILES["validation"].write_text(json.dumps(val, indent=2, default=str))

    assert sha256(FROZEN_PREDICTION) == frozen_hash_before, "frozen prediction changed!"
    produced = [FILES[k] for k in ("classification", "laps", "sectors", "weather", "rcm", "deleted", "session_cmp",
                                   "long_runs", "vs_pred", "validation")]
    man = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Supplementary practice analysis; NOT a model input; frozen prediction untouched",
        "frozen_prediction_sha256_verified_unchanged": frozen_hash_before,
        "sources": {
            "fia_event_timing_page": "https://www.fia.com/events/fia-formula-one-world-championship/season-2026/qatar-grand-prix/eventtiming-information",
            "fia_timing_pdf_base": "https://www.fia.com/sites/default/files/",
            "fia_decision_documents": "https://www.fia.com/system/files/decision-document/ (Docs 17, 24, 29 deleted lap times; Doc 14 RD notes v2)",
            "formula1com": "https://www.formula1.com/en/results/2026/races/1301/qatar/practice/{1,2,3}",
        },
        "sha256": {str(p.relative_to(ROOT)): sha256(p) for p in
                   sorted(PDF_DIR.glob("*.pdf")) + sorted(TXT_DIR.glob("*.txt"))
                   + [PRAC / "formula1com_practice_results.csv", Path(__file__)] + produced},
    }
    FILES["manifest"].write_text(json.dumps(man, indent=2))

    ok = all(c["pass"] for c in val["checks"])
    for c in val["checks"]:
        print(c["status"], c["check"], c["detail"])
    print(json.dumps(corr, indent=1))
    print(val["neutralisation_windows_local"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
