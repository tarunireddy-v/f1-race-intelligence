# Qatar 2026 — Status, caveats and errata (read this first)

This page is the authoritative summary of how the Qatar 2026 artifacts should be interpreted. Where an older Qatar document conflicts with it, **this page takes precedence**. The affected older documents now carry short "Update"/"Correction" notes pointing here. Their original statements are kept for the record, and no frozen prediction file was changed.

## 1. The prediction is NOT a genuine pre-race prediction
- **The frozen prediction was generated at 16:11:12 UTC on 29 Nov 2026, after the scheduled race start of 16:00:00 UTC** (FastF1 schedule; FIA Doc 44).
- The file name `outputs/predictions/qatar_2026_pre_race_prediction.csv` refers to the **information cutoff**, not to when it was generated. The file's own `prediction_label` column says *"PRE-RACE INFORMATION ONLY — generated AFTER scheduled race start; NOT a pre-race freeze"*.
- Do not present it as a pre-race forecast.

## 2. No race-session data entered the frozen prediction
- **Inputs:** 2024 R1 – 2026 R21 race and qualifying history; Qatar qualifying classification; FIA Doc 44 Final Starting Grid (published 15:00 UTC).
- `src/qatar_collect.py` contains a hard guard that refuses to load the Qatar race session.
- The training dataset contains no 2026 R22 rows. This is asserted inside `src/predict_qatar.py` and re-checked by a local integrity audit script that is not published.
- Web lookups made during generation (grid, qualifying times, tyre rules) were restricted to pre-race content.

## 3. Practice data came from official FIA timing documents, not FastF1
- **Why FastF1 failed:** since October 2026 the F1 live-timing archive requires an F1TV Access login (HTTP 401). The project's FastF1 3.8.3 has no login support, so it returned no FP1–FP3 laps, weather or messages. Lap data for 2026 R17–R21 is missing for the same reason. Full diagnosis: `outputs/qatar_2026_practice_retrieval_log.md`.
- **What was recovered:** all three sessions from the FIA Event & Timing PDFs (classification, every lap, best sectors, race-control messages, weather). They were parsed by `src/qatar_practice_fia.py` and cross-validated against formula1.com.
- **Not available:** tyre compounds and fuel loads.
- **Practice data is supplementary analysis only.** It was produced after the prediction was frozen and is not a model input.

**Errata: these statements are superseded by the FIA recovery**
- `docs/qatar_2026_methodology.md` §2 "Features": "practice pace (unavailable), long runs (unavailable)". They were unavailable *via FastF1* at prediction time; they were later recovered from FIA documents and are still not model inputs.
- `docs/qatar_2026_integrity_audit.md` (internal, kept local) "Known limitations": "No practice, long-run, weather or race-control data (unavailable from FastF1)". Same correction: available from FIA documents.
- `outputs/qatar_2026_data_audit.md` (internal, kept local) "Not available" table, row "FP1, FP2, FP3 timing / long runs". Same correction. That table correctly describes the state at 16:11 UTC, when the prediction was frozen.

## 4. The post-race evaluation uses a PROVISIONAL classification
- **No official classification existed** when `outputs/qatar_2026_post_race_evaluation.md` was produced (17:38 UTC). FIA had published no race classification, formula1.com showed "No results available", and FastF1/Jolpica results were empty.
- **Source used:** the order transcribed from two independent media reports (The Race, Pit Debrief), which agree on all 22 positions. Details are in `data/raw/qatar_2026/race_result_provisional/SOURCES.md` (local, gitignored).
- **A stewards' summons for Stroll (car 18) was pending,** so the order could still change.

## 5. Check the official classification before presenting final race metrics
- Once FIA/formula1.com publish the official classification, save it as a CSV with the same columns and run:
  `python -m src.qatar_post_race_final_eval --classification <official.csv> --label official`
- This writes new `_official`-suffixed files and never overwrites the provisional ones or any frozen artifact.
- **Do not use `python -m src.qatar_post_race_eval --use-race-data`** (an earlier local helper, not published). It is superseded: it writes to `outputs/qatar_2026_post_race_evaluation.md` **without an overwrite guard** and would replace the provisional report. `docs/qatar_2026_methodology.md` §"Reproducibility" has been corrected accordingly.

## 6. No practice-informed experimental model was generated
- Historical practice coverage is insufficient. The legacy `fp1_results.csv`/`fp2_results.csv` cover 2024–2025 (FP2 without sprint weekends) but **only 2026 R1**, leaving 20 of 21 regulation-era rounds without practice data.
- Backfilling those rounds would need the same F1TV-authenticated access.
- Training a model with Qatar-only features would be invalid, so `outputs/predictions/qatar_2026_experimental_practice_informed_prediction.csv` **does not exist by design**.

## Reproducibility note
- The pipeline reads small inputs under `data/raw/qatar_2026/`: official grid CSV, qualifying CSV, R17–R21 results and the provisional classification. `data/raw/` is gitignored, so these are not in the repository unless added explicitly.
- Their SHA256 values are recorded in `outputs/qatar_2026_freeze_manifest.json` and `outputs/qatar_2026_practice_manifest.json`.
- Official sources for regenerating them are listed in `outputs/qatar_2026_starting_grid_audit.md` and `outputs/qatar_2026_practice_retrieval_log.md`.
