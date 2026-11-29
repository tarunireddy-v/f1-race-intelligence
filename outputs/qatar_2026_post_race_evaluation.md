# Qatar 2026 — Post-race evaluation (PROVISIONAL classification)

**Evaluated:** 2026-11-29 17:38 UTC with `python -m src.qatar_post_race_final_eval`.
**Prediction status:** the frozen prediction was generated at **16:11:12 UTC, 11 minutes after the scheduled 16:00 UTC race start**. It used only pre-race information and loaded no race-session data, but it is **not a genuine pre-race prediction** and is not presented as one.
**Integrity:** the frozen prediction, experimental predictions and practice comparison were SHA256-verified against their manifests before and after the evaluation. Nothing was retrained or modified.

## 1. Race classification and sources
At evaluation time **no official classification existed**:
- FIA decision documents ended at Doc 45 (Stroll summons, "alleged unsafe act").
- The FIA timing page race section was empty.
- formula1.com showed "No results available".
- FastF1/Jolpica returned an empty frame.

The comparison therefore uses a **provisional media classification** from two independent sources that agree on all 22 positions:
- [The Race](https://www.the-race.com/formula-1/f1-2026-qatar-grand-prix-race-result-with-post-race-penalties/): order, teams, gaps.
- [Pit Debrief](https://www.pitdebrief.com/post/2026-f1-qatar-gp-race-results/): order.

Stored in `data/raw/qatar_2026/race_result_provisional/` with `SOURCES.md`.

| Pos | Driver | Team | Gap | | Pos | Driver | Team | Gap |
|---|---|---|---|---|---|---|---|---|
| 1 | ANT | Mercedes | 57 laps | | 12 | HUL | Audi | +1 lap |
| 2 | RUS | Mercedes | +31.476 | | 13 | COL | Alpine | +1 lap |
| 3 | PIA | McLaren | +33.017 | | 14 | GAS | Alpine | +1 lap |
| 4 | VER | Red Bull | +34.254 | | 15 | SAI | Williams | +1 lap |
| 5 | NOR | McLaren | +39.131 | | 16 | CAM | Haas | +1 lap |
| 6 | HAM | Ferrari | +57.518 | | 17 | ALB | Williams | +2 laps |
| 7 | LEC | Ferrari | +58.001 | | 18 | PER | Cadillac | +2 laps |
| 8 | HAD | Red Bull | +59.323 | | 19 | BOT | Cadillac | +3 laps |
| 9 | LAW | Racing Bulls | +1 lap | | DNF | ALO | Aston Martin | — |
| 10 | BOR | Audi | +1 lap | | DNF | STR | Aston Martin | — |
| 11 | BEA | Haas | +1 lap | | DNF | LIN | Racing Bulls | — |

- Laps completed by retirees, retirement causes, points and official status (provisional/final) were **not published** in either source.
- A stewards' summons for Stroll (Doc 45) was pending, so a post-race change is possible.
- Re-run with `--classification <official csv> --label official` once FIA/F1 publish; this writes `_official`-suffixed files and overwrites nothing.

## 2. Methodology
- **Retirements are never given a finishing position.**
  - **PRIMARY:** the 19 classified finishers. Every method's order (RF, experimental models, baselines, practice) is re-ranked 1..19 within those drivers, with ties broken by official grid, and compared with the actual classified positions. This removes the arbitrary offset that retired drivers otherwise create in predicted positions.
  - **SECONDARY:** frozen published positions 1–22 vs actual positions for the 19 finishers, without re-ranking.
  - **SENSITIVITY:** all 22 drivers, retirements *explicitly tied* at 21.0, the mean of places 20–22. This is an assumption, so it is reported only as sensitivity.
- **Metrics:** MAE, RMSE, Spearman, exact matches, within ±1/±3, top-5/top-10 overlap, winner, podium overlap and podium exact order.
- **Baselines:** qualifying position and the FIA Doc 44 starting grid. The experimental GB/XGB/Ridge ranks are taken from the frozen files, not retrained.

## 3. Frozen RF prediction accuracy and baselines (`qatar_2026_baseline_comparison.csv`)

**PRIMARY (19 classified, re-ranked):**

| Method | MAE | RMSE | Spearman | Exact | Top-5 | Top-10 | Winner | Podium |
|---|---|---|---|---|---|---|---|---|
| **RF POST — frozen primary** | **1.158** | 1.556 | 0.960 | 7 | **5/5** | 9/10 | **✓ ANT** | 2/3 |
| Experimental XGB | **1.053** | 1.487 | 0.963 | 8 | 4/5 | 10/10 | ✗ (RUS) | 2/3 |
| Experimental Ridge | 1.158 | 1.622 | 0.956 | 7 | 5/5 | 9/10 | ✓ | 2/3 |
| Experimental GB | 1.368 | 1.717 | 0.951 | 5 | 4/5 | 9/10 | ✗ (RUS) | 2/3 |
| Baseline: starting grid | 1.263 | 1.556 | 0.960 | 4 | 4/5 | 9/10 | ✗ (RUS) | 2/3 |
| Baseline: qualifying | 1.368 | 1.686 | 0.953 | 4 | 4/5 | 9/10 | ✗ (RUS) | 2/3 |

**SECONDARY (published positions, 19 classified):** RF MAE 1.632, grid 1.684, qualifying 1.789, XGB 1.526.
**SENSITIVITY (22, DNFs tied at 21):** RF MAE 2.000, Spearman 0.897; grid 2.182; qualifying 2.273; XGB 2.000.

Findings:
- **The RF called the winner correctly** (Antonelli, from P2). It is the only primary-model call that differs from grid order at the front, and every grid-based method missed it.
- **Its top 5 was right as a set** (ANT, RUS, NOR, VER, PIA), and VER's predicted P4 (from P6 on the grid) was exact.
- **Podium:** 2 of 3. It had NOR P3; PIA finished P3 and NOR P5.
- **The RF beat both baselines on MAE** in all three evaluation views, by **0.1–0.2 places** in the primary view.
- **XGB had the lowest MAE but missed the winner.** RF and Ridge tie at 1.158.
- **This is one race.** Differences of 0.1–0.3 places in MAE are within single-race noise and are not evidence that one method is better.
- Historical test MAE (≈3.1 over R17–R21) is not comparable: there, retirements were scored at their classified positions and nothing was re-ranked.

## 4. Individual prediction errors (`qatar_2026_prediction_vs_actual.csv`)
- **Exact (re-ranked):** ANT P1, RUS P2, VER P4, LAW P9, ALB P17, PER P18, BOT P19.
- **Within ±2:** 17 of 19 classified drivers.
- **Underperformed the prediction by 3 places:**
  - **COL:** predicted P10 (raised from P14 on the grid), finished P13. The model's rolling-form uplift didn't materialise, and practice had flagged this (see §5).
  - **GAS:** predicted P12, finished P14 (re-ranked 11 → 14).
- **Better than predicted (2 places, re-ranked):** PIA (5 → 3), BOR, BEA, HUL.
- **Worse than predicted:** NOR (3 → 5), HAD (6 → 8).
- **Retirements:** LIN was predicted P11 (from P8), ALO P19, STR P20.

**Race context (media reports only, not verified against official documents):**
- **Russell:** debris under the car and a slower repair stop handed the lead to Antonelli, so the RF's ANT-over-RUS call partly coincided with an incident rather than pure pace. Both sources report this.
- **VSC around lap 11:** the leaders pitted under it, per Pit Debrief.
- **Leclerc:** lost time to a jammed wheel gun (Pit Debrief), and The Race reports Ferrari "suffered issues in the pits and with communication". Despite this, HAM P6 and LEC P7 sit within one place of the predicted P7/P8.
- **Hadjar:** reported front-wing damage, consistent with his drop to P8.
- **Lindblad:** ran through gravel traps while fighting Lawson. The cause of his retirement is unconfirmed.
- **Strategy:** two-stop races were enforced by the 27-lap tyre limit, as expected.

## 5. Practice information vs actual (`qatar_2026_practice_vs_actual.csv`)
**Same 19 classified drivers, same re-ranking:**

| Indicator | MAE | Spearman | Exact | Winner |
|---|---|---|---|---|
| RF POST (frozen) | **1.158** | **0.960** | 7 | ✓ |
| FP2 position | 1.263 | 0.932 | 8 | ✓ |
| FP3 position | 1.368 | 0.947 | 4 | ✓ |
| Mean single-lap rank (FP1–FP3) | 1.368 | 0.933 | 7 | ✓ |
| FP1 position | 1.789 | 0.895 | 7 | ✓ |

**FP2 long run:** available for only 13 classified drivers, so it is compared on that subset only.

| Indicator (13-driver subset) | MAE | Spearman | Exact |
|---|---|---|---|
| RF POST (frozen) | **0.462** | **0.973** | 9 |
| FP2 long-run median | 0.615 | 0.956 | 8 |
| Grid | 0.769 | 0.962 | — |
| Qualifying | 0.923 | 0.951 | — |

**What practice got right that the model missed:**
- **Colapinto:** practice rank 13, actual 13; RF had 10. This was the one clear contradiction flagged in the pre-analysis.
- **The Bortoleto–Hülkenberg order.**
- **Norris lower than the RF placed him** (practice rank 5, actual 5; RF 3).
- **Leclerc ahead of the RF's ranking.**

Practice was also fastest-ranked for Antonelli in every session, consistent with the winner.

**What practice got wrong:**
- **Hadjar:** practice rank 3, actual 8, though his race was affected by reported wing damage.
- **Piastri:** practice single-lap rank 6, but he finished P3. The RF had him 5th, so it was also wrong, but closer.
- **Gasly.**
- **Hamilton above Leclerc:** practice favoured Leclerc; Hamilton finished ahead.

**Per-driver:** the RF was closer for 10 drivers, practice for 5, and 4 were ties.

**Conclusion:** practice data gave useful *qualitative* warnings (Colapinto most clearly), but on this race **no practice indicator was more accurate than the frozen RF**. That includes the FP2 long-run order on its own subset. This is not evidence that adding practice to the model would improve accuracy; no practice-informed model exists or was built.

## 6. Limitations
1. **Timing:** the prediction was generated at 16:11 UTC, after lights-out. It is not a genuine pre-race prediction, even though no race-session data entered it.
2. **Provisional classification:** the results are unofficial media transcriptions. Official laps, statuses and points are missing, and a pending Stroll stewards' matter could alter the order.
3. **Sample size:** a single race. Metric differences between methods are small and statistically uninformative.
4. **Retirements:** 3 of 22 drivers are excluded from the primary metrics. Results depend on the retirement-handling choice, so all three views are reported.
5. **Race context:** incident explanations come from two media reports and are unverified.
6. **Practice:** compound and fuel are unknown, and long runs cover only 14 drivers (13 classified).

## 7. Files and integrity
**New:**
- `src/qatar_post_race_final_eval.py`
- `outputs/qatar_2026_post_race_evaluation.md` (this file)
- `outputs/qatar_2026_prediction_vs_actual.csv`
- `outputs/qatar_2026_baseline_comparison.csv`
- `outputs/qatar_2026_practice_vs_actual.csv`
- `data/raw/qatar_2026/race_result_provisional/` (classification CSV and `SOURCES.md`)

**Verified unchanged** (by script hash checks and a full re-hash of all 274 pre-existing files):
- the frozen prediction CSV/JSON, experimental predictions, freeze manifest, model comparison and training dataset;
- the practice analysis files;
- all Hungary and Singapore files.

An earlier local helper (`src/qatar_post_race_eval.py`, superseded and not published) was **not run**. It would load FastF1 results, which were empty, and it can overwrite this report.
