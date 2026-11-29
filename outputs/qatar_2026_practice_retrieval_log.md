# Qatar 2026 — Practice data retrieval log (FastF1 diagnosis)

Investigation run 2026-11-29, 16:30–16:50 UTC (after the race had started; practice data is pre-race information).

## 1. Environment
| Item | Value |
|---|---|
| Python | project virtual environment `.venv/bin/python`, CPython 3.13.3 |
| FastF1 (project) | **3.8.3** (released 2026-04-29) |
| Latest FastF1 | 3.10.0 (2026-11-28). PyPI lists 3.9.0, 3.9.1, 3.9.2, 3.10.0 after 3.8.3 |
| Cache | `data/cache/` (`fastf1.Cache.enable_cache`), HTTP cache `data/cache/fastf1_http_cache.sqlite` |
| Collection script | `src/qatar_collect.py`, which logged only `DataNotLoadedError` (it caught the symptom, not the cause) |
| Cache contents | `data/cache/2026/2026-11-29_Qatar_Grand_Prix/` and `…_Las_Vegas_Grand_Prix/` hold **no files**. `…_Singapore_Grand_Prix/2026-10-09_Practice_1/` holds full live-timing pickles (retrieved in October) |

## 2. Event identification — correct
`fastf1.get_event_schedule(2026)` → Round 22, `EventName` "Qatar Grand Prix", `EventDate` 2026-11-29, `EventFormat` conventional, sessions "Practice 1/2/3", "Qualifying", "Race".

`fastf1.get_session(2026, "Qatar Grand Prix", "FP1"|"FP2"|"FP3")` resolves correctly:

| Session | Start (UTC) | api_path |
|---|---|---|
| FP1 | 2026-11-27 13:30 | `/static/2026/2026-11-29_Qatar_Grand_Prix/2026-11-27_Practice_1/` |
| FP2 | 2026-11-27 17:00 | `…/2026-11-27_Practice_2/` |
| FP3 | 2026-11-28 14:30 | `…/2026-11-28_Practice_3/` |

## 3. Standard FastF1 workflow, each session tested independently (project env, project cache)
`session.load(laps=True, telemetry=False, weather=True, messages=True)` behaves identically for FP1, FP2 and FP3:

| Component | Result |
|---|---|
| Event / session identification | OK |
| Session info (`SessionInfo`) | FAIL — `SessionNotAvailableError` |
| Driver list | FAIL — `SessionNotAvailableError` |
| `session.results` | empty frame `(0, 22)` |
| Timing / laps (`_extended_timing_data`, `timing_app_data`) | FAIL — `SessionNotAvailableError`; `session.laps` → `DataNotLoadedError` |
| Tyre compound / stint (part of timing app data) | FAIL (same cause) |
| Weather | FAIL — `SessionNotAvailableError` |
| Race-control messages | FAIL — `SessionNotAvailableError` |
| Track status / session status | FAIL — `SessionNotAvailableError` |
| Telemetry | not requested |

Exact errors (all components, all three sessions):
```
_api  DEBUG  Falling back to livetiming mirror (https://livetiming-mirror.fastf1.dev)
fastf1._api.SessionNotAvailableError: No data for this session! If this session only finished recently, please try again in a few minutes.
...
fastf1.exceptions.DataNotLoadedError: The data you are trying to access has not been loaded yet. See `Session.load`
```

## 4. Direct HTTP probes (2026-11-29 ~16:32 UTC)
| URL | HTTP |
|---|---|
| `https://livetiming.formula1.com/static/2026/Index.json` | **401** |
| `…/static/2026/2026-11-29_Qatar_Grand_Prix/2026-11-27_Practice_1/Index.json` | **401** |
| `…/2026-11-27_Practice_1/SessionInfo.json`, `…/TimingData.jsonStream` | **401** |
| `…/static/2026/2026-10-11_Singapore_Grand_Prix/2026-10-09_Practice_1/SessionInfo.json` (loaded fine in October) | **401** |
| `…/static/2026/2026-11-21_Las_Vegas_Grand_Prix/2026-11-21_Race/SessionInfo.json` | **401** |
| `https://livetiming-mirror.fastf1.dev/static/2026/Index.json` and the Qatar path | 404 |

## 5. Root cause
**Formula 1 put the live-timing archive behind authentication in October 2026.** From the FastF1 v3.9.0 release notes (2026-10-24): *"FastF1 now supports login with an F1TV Access account (or higher plan). This became necessary after Formula 1 added a requirement for authentication to their data APIs in October 2026."*

FastF1 3.8.3 has no authentication support, so every live-timing request returns 401. The FastF1 mirror has no 2026 data, and FastF1 surfaces this as `SessionNotAvailableError`, then `DataNotLoadedError`.

It is **not** an event-name, session-identifier, cache or "session finished too recently" problem.

The same cause explains why lap data was missing for 2026 R17–R21 in the original pipeline. Classification results (positions) still load because they come from the separate Jolpica (Ergast-compatible) API, which needs no login.

## 6. Version-compatibility test
A **separate scratch venv** (session scratchpad, not the project `.venv`) had FastF1 3.10.0 and a **fresh, separate cache**; the project cache was neither deleted nor reused. Result:
```
transport WARNING  Failed to authenticate with Formula 1 account, continuing without authentication:
No F1 account credentials available. Set the environment variables F1_USERNAME and F1_PASSWORD.
core WARNING  Failed to load driver list and session results!
results (0, 22); laps -> DataNotLoadedError
```
Upgrading alone does not recover the data. FastF1 ≥ 3.9.0 **plus a signed-in F1TV Access (or higher) account** is required. That needs the account holder's own credentials, so this investigation did not attempt it.

How you could recover via FastF1 yourself (not done here):
1. `pip install "fastf1>=3.9"` in an environment of your choice (it changes the project environment, so it is your decision).
2. Run `python -m fastf1 auth f1tv --authenticate` interactively (or set `F1_USERNAME`/`F1_PASSWORD` in your own shell).

Tokens expire after about 4 days.

## 7. Alternative official source — recovered
The FIA publishes per-session timing PDFs on the event page
`https://www.fia.com/events/fia-formula-one-world-championship/season-2026/qatar-grand-prix/eventtiming-information`,
under `https://www.fia.com/sites/default/files/2026_22_qat_f1_p{1,2,3}_timing_{first,second,third}practicesession{classification,bestsectortimes,laptimes,maximumspeeds,ontrackanalysis,racecontrolmessages,weatherreport}_v01.pdf`. All 21 PDFs downloaded with HTTP 200 at 16:33 UTC.

Also downloaded from FIA decision documents (HTTP 200):
- Docs 17, 24, 29 (FP1–FP3 deleted lap times)
- Doc 14 (Race Director's notes v2; archived, not used in the analysis)

Cross-check: formula1.com `…/results/2026/races/1301/qatar/practice/{1,2,3}`.

Archived under `data/raw/qatar_2026/practice/` (PDFs, extracted text, formula1.com table). SHA256 values are in `outputs/qatar_2026_practice_manifest.json`.
