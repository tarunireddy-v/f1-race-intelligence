# Qatar 2026 — Practice pace analysis (supplementary)

> **Supplementary analysis only.** The frozen primary prediction (`outputs/predictions/qatar_2026_pre_race_prediction.csv`) is unchanged; its SHA256 was verified before and after this analysis.
> Practice data is pre-race information. The analysis itself was produced on 2026-11-29 after the race had started, and **no race data was used**.
> Data: FIA timing documents (1,582 laps over FP1–FP3), cross-validated against formula1.com. FastF1 could not be used (see `qatar_2026_practice_retrieval_log.md`).

## What can and cannot be measured
- **Measured:** best laps, gaps, best sectors, every lap time, pit-in laps, deleted laps, red-flag/VSC windows, session weather summaries.
- **Not available:** tyre compounds, fuel loads, per-lap sectors, telemetry.
  - Every long-run figure is therefore **compound-unknown and fuel-uncorrected**.
  - Two drivers' long-run medians can differ because of tyre choice or fuel rather than pace.
  - **Compound-specific pace and tyre usage across sessions cannot be analysed** from these sources.
- **Conditions differ by session** (FP1 16:30 daylight, track ≤31.9 °C; FP2 20:00 night, ≤28.1 °C, 73–80 % humidity; FP3 17:30, ≤29.8 °C). Only within-session comparisons are made.
- **FP2 matches the 19:00 race start best** (night, cooler track), so it is the primary long-run session.

## A. Single-lap pace
Gap % is to the session-fastest lap. Teammate Δ is best lap minus teammate's best lap (negative = faster). Sector times are FIA best sectors; the ideal lap is their sum.

| Driver | FP1 pos / gap % | FP2 pos / gap % | FP3 pos / gap % | FP3 S1 / S2 / S3 | FP3 ideal | FP2 teammate Δ | FP3 teammate Δ |
|---|---|---|---|---|---|---|---|
| ANT | P1 / 0.00 | P1 / 0.00 | P1 / 0.00 | 30.256 / 27.935 / 24.209 | 1:22.400 | -0.127 | -0.249 |
| RUS | P2 / 0.61 | P2 / 0.15 | P2 / 0.30 | 30.324 / 27.724 / 24.344 | 1:22.392 | +0.127 | +0.249 |
| VER | P6 / 1.10 | P5 / 0.60 | P3 / 0.62 | 30.579 / 27.704 / 24.627 | 1:22.910 | -0.007 | -0.177 |
| HAD | P3 / 0.79 | P6 / 0.61 | P4 / 0.83 | 30.650 / 27.766 / 24.671 | 1:23.087 | +0.007 | +0.177 |
| LEC | P7 / 1.51 | P7 / 1.23 | P5 / 0.98 | 30.606 / 28.114 / 24.488 | 1:23.208 | -0.117 | -0.568 |
| NOR | P4 / 1.02 | P3 / 0.54 | P6 / 1.05 | 30.508 / 27.977 / 24.783 | 1:23.268 | -0.027 | -0.021 |
| PIA | P5 / 1.03 | P4 / 0.57 | P7 / 1.08 | 30.614 / 27.986 / 24.666 | 1:23.266 | +0.027 | +0.021 |
| LIN | P9 / 1.66 | P10 / 1.77 | P8 / 1.52 | 30.955 / 27.843 / 24.853 | 1:23.651 | +0.122 | -0.408 |
| HAM | P8 / 1.63 | P8 / 1.37 | P9 / 1.67 | 30.781 / 28.290 / 24.671 | 1:23.742 | +0.117 | +0.568 |
| LAW | P14 / 2.86 | P9 / 1.62 | P10 / 2.01 | 31.047 / 28.083 / 24.929 | 1:24.059 | -0.122 | +0.408 |
| HUL | P13 / 2.67 | P13 / 2.16 | P11 / 2.18 | 31.060 / 28.222 / 24.915 | 1:24.197 | +0.257 | -0.034 |
| BOR | P11 / 2.21 | P11 / 1.85 | P12 / 2.22 | 30.775 / 28.083 / 24.722 | 1:23.580 | -0.257 | +0.034 |
| BEA | P17 / 3.06 | P18 / 3.51 | P13 / 2.36 | 30.961 / 28.403 / 24.979 | 1:24.343 | +0.034 | -0.287 |
| GAS | P10 / 1.99 | P12 / 2.03 | P14 / 2.40 | 31.038 / 28.251 / 25.092 | 1:24.381 | -0.969 | -0.257 |
| CAM | P15 / 2.97 | P17 / 3.47 | P15 / 2.71 | 31.094 / 28.514 / 25.022 | 1:24.630 | -0.034 | +0.287 |
| COL | P12 / 2.63 | P15 / 3.20 | P16 / 2.72 | 30.956 / 28.294 / 25.279 | 1:24.529 | +0.969 | +0.257 |
| ALO | — | P19 / 3.57 | P17 / 3.27 | 31.305 / 28.306 / 25.485 | 1:25.096 | -0.602 | -0.669 |
| SAI | P18 / 3.33 | P16 / 3.32 | P18 / 3.37 | 31.267 / 28.606 / 25.304 | 1:25.177 | +0.563 | -0.144 |
| ALB | P16 / 2.97 | P14 / 2.65 | P19 / 3.54 | 31.384 / 28.518 / 25.419 | 1:25.321 | -0.563 | +0.144 |
| STR | P20 / 3.84 | P20 / 4.30 | P20 / 4.08 | 31.596 / 28.631 / 25.500 | 1:25.727 | +0.602 | +0.669 |
| BOT | P22 / 4.44 | P21 / 5.20 | P21 / 4.68 | 31.568 / 28.902 / 25.533 | 1:26.003 | -0.117 | -0.649 |
| PER | P21 / 4.17 | P22 / 5.34 | P22 / 5.47 | 31.882 / 29.055 / 25.833 | 1:26.770 | +0.117 | +0.649 |
| CRA | P19 / 3.71 | — | — | — / — / — | — | — | — |

Observations:
- **Mercedes swept P1–P2 in all three sessions.** ANT was fastest every time, and RUS's FP3 ideal lap (1:22.392) is marginally better than ANT's.
- **Red Bull and McLaren** are the next group, about 0.5–1.1 % off. In FP3 Red Bull led McLaren (VER P3, HAD P4 vs NOR P6, PIA P7). VER posted the best FP3 sector 2 (27.704).
- **Ferrari** is a step behind (1.0–1.7 %). LEC beat HAM in every session and by 0.568 s in FP3.
- **Midfield:** Racing Bulls, Audi and Alpine are tightly packed. BEA (Haas) improved strongly in FP3 (P13) after P17/P18 on Friday.

## B. Long-run pace
**Filtering.** A lap is *representative* only if it is:
1. not an out-lap — not lap 1, not the lap after a pit-in ("P") lap, and not the lap after any lap containing garage time (≥ 180 s) or spanning a red flag;
2. not a pit-in lap;
3. not deleted for track limits (stewards' documents);
4. not overlapping a red-flag, VSC/SC or post-chequered window from race-control messages (padded ±60 s for minute-resolution timestamps);
5. ≤ 112 % of the driver's session best, which removes cool-down, garage and traffic laps;
6. ≤ 103 % of the median of the other qualifying laps in its stint, which removes traffic and mistakes.

A **long run** is a stint with **≥ 6 representative laps**. The table shows each driver's run with the most representative laps.

*Net progression* is the slope of lap time vs lap number. It **mixes tyre degradation (+) with fuel burn-off (−)** and cannot separate them without fuel and compound data.

**FP3 contains no long runs.** Every FP3 stint had fewer than 6 representative laps (qualifying preparation). FP1 has only two qualifying long runs (ANT, and PIA flagged as low-consistency).

| Session | Rank | Driver | Laps (stint) | Rep. laps | Median | Mean | Std | Net progression s/lap | Gap to best median | Start (local) | Consistency |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FP1 | 1 | PIA | 17–30 (14) | 7 | 1:28.313 | 1:28.104 | 2.121 | +0.852 | +0.000 | 17:10:42 | LOW consistency (std > 1.5 s) |
| FP1 | 2 | ANT | 19–28 (10) | 7 | 1:28.538 | 1:28.591 | 0.245 | +0.064 | +0.225 | 17:13:17 | ok |
| FP2 | 1 | ANT | 13–26 (14) | 9 | 1:28.408 | 1:28.376 | 0.805 | +0.166 | +0.000 | 20:47:35 | ok |
| FP2 | 2 | RUS | 14–27 (14) | 12 | 1:28.740 | 1:29.127 | 1.047 | +0.129 | +0.332 | 20:47:25 | ok |
| FP2 | 3 | NOR | 12–24 (13) | 10 | 1:29.065 | 1:29.213 | 0.589 | +0.065 | +0.657 | 20:48:23 | ok |
| FP2 | 4 | VER | 12–25 (14) | 11 | 1:29.106 | 1:29.025 | 0.525 | +0.084 | +0.698 | 20:48:00 | ok |
| FP2 | 5 | HAD | 13–27 (15) | 11 | 1:29.186 | 1:29.405 | 0.632 | -0.048 | +0.778 | 20:47:48 | ok |
| FP2 | 6 | PIA | 11–25 (15) | 11 | 1:29.450 | 1:29.421 | 0.648 | +0.168 | +1.042 | 20:47:28 | ok |
| FP2 | 7 | LIN | 13–27 (15) | 12 | 1:29.736 | 1:29.734 | 0.383 | +0.074 | +1.328 | 20:48:06 | ok |
| FP2 | 8 | LAW | 12–26 (15) | 11 | 1:29.853 | 1:29.856 | 0.588 | +0.103 | +1.445 | 20:47:40 | ok |
| FP2 | 9 | BOR | 14–25 (12) | 10 | 1:30.007 | 1:30.093 | 0.483 | +0.111 | +1.599 | 20:48:16 | ok |
| FP2 | 10 | HUL | 11–22 (12) | 9 | 1:31.039 | 1:30.685 | 0.649 | +0.176 | +2.631 | 20:47:10 | ok |
| FP2 | 11 | SAI | 11–25 (15) | 10 | 1:31.184 | 1:31.096 | 0.495 | +0.112 | +2.776 | 20:47:06 | ok |
| FP2 | 12 | ALB | 15–31 (17) | 8 | 1:31.359 | 1:31.374 | 0.650 | +0.145 | +2.950 | 20:51:48 | ok |
| FP2 | 13 | CAM | 18–27 (10) | 6 | 1:31.724 | 1:31.593 | 0.414 | +0.159 | +3.316 | 20:55:58 | ok |
| FP2 | 14 | BOT | 13–23 (11) | 8 | 1:32.966 | 1:32.793 | 0.899 | +0.143 | +4.558 | 20:53:35 | ok |

Interpretation (FP2):
- All FP2 long runs began **after the final red-flag restart (20:47–20:56 local)**, so they share one track-condition window. This is the most like-for-like comparison available.
- **Mercedes leads on long-run pace too:** ANT 1:28.41, RUS +0.33 s.
- **NOR, VER, HAD and PIA are within 0.36 s of each other** (+0.66 to +1.04 s to ANT). Their order is within what compound or fuel differences could explain.
- **Racing Bulls (LIN, LAW) are about 1.3–1.4 s off**, ahead of Audi (BOR +1.6, HUL +2.6), then Williams (SAI, ALB ~+2.8–3.0), Haas (CAM +3.3) and Cadillac (BOT +4.6).
- **Ferrari (LEC, HAM), Alpine (GAS, COL), BEA, Aston Martin (ALO, STR) and PER have no qualifying FP2 long run.** Their race pace is unmeasured here.
- Net progression is small and positive for most drivers (+0.06 to +0.18 s/lap over 10–17 laps); HAD is −0.05. Under the 27-lap set limit, these stints are well inside a full race stint.

## C. Tyre analysis
- **Not possible from available data.** FIA documents carry no compound information, and FastF1 tyre data is behind authentication.
- Known from the Pirelli preview: C1/C2/C3, a 27-lap maximum per set, and a minimum of two stops.
- The net progression above is not compound-attributed degradation.

## D. Comparison with the frozen prediction
Spearman correlation between the frozen `predicted_position` and practice indicators:

| Indicator | Spearman | n |
|---|---|---|
| FP1 position | 0.951 | 21 |
| FP2 position | 0.958 | 22 |
| FP3 position | 0.939 | 22 |
| Mean single-lap gap % rank (FP1–FP3) | 0.964 | 22 |
| FP2 long-run rank (within the 14 drivers with a long run) | 0.978 | 14 |
| *(reference) official grid* | 0.968 | 22 |

| Pred | Driver | Grid | FP1 | FP2 | FP3 | Practice single-lap rank | FP2 long-run rank (subset) | Pred rank in subset | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | ANT | 2 | 1 | 1 | 1 | 1 | 1 | 1 | consistent (≤2) |
| 2 | RUS | 1 | 2 | 2 | 2 | 2 | 2 | 2 | consistent (≤2) |
| 3 | NOR | 3 | 4 | 3 | 6 | 5 | 3 | 3 | consistent (≤2) |
| 4 | VER | 6 | 6 | 5 | 3 | 4 | 4 | 4 | consistent (≤2) |
| 5 | PIA | 4 | 5 | 4 | 7 | 6 | 6 | 5 | consistent (≤2) |
| 6 | HAD | 5 | 3 | 6 | 4 | 3 | 5 | 6 | minor difference (3) |
| 7 | HAM | 9 | 8 | 8 | 9 | 8 | — | — | consistent (≤2) |
| 8 | LEC | 7 | 7 | 7 | 5 | 7 | — | — | consistent (≤2) |
| 9 | LAW | 10 | 14 | 9 | 10 | 12 | 8 | 7 | minor difference (3) |
| 10 | COL | 14 | 12 | 15 | 16 | 14 | — | — | CONTRADICTS (≥4) |
| 11 | LIN | 8 | 9 | 10 | 8 | 9 | 7 | 8 | consistent (≤2) |
| 12 | GAS | 12 | 10 | 12 | 14 | 11 | — | — | consistent (≤2) |
| 13 | BOR | 13 | 11 | 11 | 12 | 10 | 9 | 9 | minor difference (3) |
| 14 | BEA | 11 | 17 | 18 | 13 | 15 | — | — | consistent (≤2) |
| 15 | HUL | 15 | 13 | 13 | 11 | 13 | 10 | 10 | consistent (≤2) |
| 16 | CAM | 18 | 15 | 17 | 15 | 16 | 13 | 11 | consistent (≤2) |
| 17 | SAI | 16 | 18 | 16 | 18 | 18 | 11 | 12 | consistent (≤2) |
| 18 | ALB | 17 | 16 | 14 | 19 | 17 | 12 | 13 | consistent (≤2) |
| 19 | ALO | 19 | — | 19 | 17 | 19 | — | — | consistent (≤2) |
| 20 | STR | 20 | 20 | 20 | 20 | 20 | — | — | consistent (≤2) |
| 21 | PER | 22 | 21 | 22 | 22 | 22 | — | — | consistent (≤2) |
| 22 | BOT | 21 | 22 | 21 | 21 | 21 | 14 | 14 | consistent (≤2) |

The verdict uses the largest absolute difference among the single-lap rank and the FP2 long-run rank (compared within the long-run subset).

**Practice data broadly supports the prediction.**
- **Supports ANT P1 over pole-sitter RUS.** ANT was fastest in all three sessions and had the best FP2 long run. The prediction's narrow ANT/RUS margin therefore has independent practice support, though RUS's FP3 ideal lap and pole show the gap is small.
- **Supports VER P4 from P6 on the grid.** His FP2 long run matched NOR and he was P3 in FP3.
- **Ferrari at P7/P8 is supported, but the order within the team is not.** LEC was ahead of HAM in all three sessions (by 0.568 s in FP3), while the model has HAM P7 and LEC P8. The difference is small, within "consistent (≤2)".
- **Contradicts COL P10** (predicted up from P14). He was P12/P15/P16 in practice with no long run, and slower than teammate GAS in all three sessions. The model's promotion came from rolling-form features, not Qatar pace.
- **Minor differences:**
  - HAD's single-lap pace (rank 3) is stronger than his predicted P6.
  - LAW (P14 in FP1) was weaker on single laps but matched LIN on the FP2 long run.
  - BOR's practice was slightly stronger than his predicted P13.

## Limitations
- Compound and fuel unknown.
- FP2 runs are about 10–17 laps in cooler night conditions.
- No Ferrari, Alpine or Aston Martin long runs.
- The 3 % stint filter and 112 % ceiling are judgement calls; the parameters are recorded in `src/qatar_practice_fia.py`.
- Practice indicators were **not** used to change any prediction.
