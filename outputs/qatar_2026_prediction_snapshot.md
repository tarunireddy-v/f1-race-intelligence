# Qatar 2026 — Prediction snapshot

> **Label: PRE-RACE INFORMATION ONLY — generated AFTER the scheduled race start. NOT a pre-race freeze.**
> Generated **2026-11-29 16:11:12 UTC**. Race start (FastF1 schedule) was **16:00:00 UTC**, so this file was produced about 11 minutes after lights-out.
> Inputs are restricted to information published before the start: history through 2026 R21, Qatar qualifying, and FIA Doc 44 (15:00 UTC).
> No Qatar race-session data was loaded (the collector has a hard guard), and the race outcome had not been read at generation time.
> The prediction is frozen; checksums are in `outputs/qatar_2026_freeze_manifest.json`.

**Primary model:** `RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42)` with a median imputer. This is the existing project primary, with unchanged hyperparameters.
**Features (11, POST-qualifying, identical to `src.train.POST_QUALIFYING_FEATURES`):** avg_finish_last_3, avg_finish_last_5, avg_quali_last_3, points_last_5, dnf_rate_last_5, constructor_avg_finish_last_3, constructor_points_last_5, is_2026, grid_position (= **official final grid**), qualifying_position, gap_to_pole_s.
**Trained on:** 1,420 rows / 69 races (2024 R1 → 2026 R21). Target: `finishing_position`.
**Ranking:** predicted position = unique rank of the RF raw score (ascending). Ties are broken by official grid, then driver code; no ties occurred.

## Predicted finishing order

| Pred | Driver | Team | Quali | Penalty | Final grid | RF raw score | GB | XGB | Ridge |
|---|---|---|---|---|---|---|---|---|---|
| 1 | ANT (Kimi Antonelli) | Mercedes | P2 | — | P2 | 3.20 | 3 | 3 | 1 |
| 2 | RUS (George Russell) | Mercedes | P1 | — | P1 | 3.44 | 1 | 1 | 3 |
| 3 | NOR (Lando Norris) | McLaren | P3 | — | P3 | 5.39 | 4 | 5 | 2 |
| 4 | VER (Max Verstappen) | Red Bull Racing | P6 | — | P6 | 7.03 | 2 | 2 | 4 |
| 5 | PIA (Oscar Piastri) | McLaren | P4 | — | P4 | 7.26 | 6 | 6 | 5 |
| 6 | HAD (Isack Hadjar) | Red Bull Racing | P5 | — | P5 | 7.91 | 5 | 7 | 6 |
| 7 | HAM (Lewis Hamilton) | Ferrari | P9 | — | P9 | 8.88 | 8 | 4 | 8 |
| 8 | LEC (Charles Leclerc) | Ferrari | P7 | — | P7 | 9.16 | 7 | 8 | 7 |
| 9 | LAW (Liam Lawson) | Racing Bulls | P10 | — | P10 | 10.52 | 9 | 9 | 10 |
| 10 | COL (Franco Colapinto) | Alpine | P14 | — | P14 | 11.68 | 11 | 13 | 14 |
| 11 | LIN (Arvid Lindblad) | Racing Bulls | P8 | — | P8 | 12.15 | 10 | 10 | 9 |
| 12 | GAS (Pierre Gasly) | Alpine | P12 | — | P12 | 12.33 | 13 | 12 | 11 |
| 13 | BOR (Gabriel Bortoleto) | Audi | P13 | — | P13 | 12.76 | 12 | 11 | 13 |
| 14 | BEA (Oliver Bearman) | Haas F1 Team | P11 | — | P11 | 13.03 | 14 | 14 | 12 |
| 15 | HUL (Nico Hulkenberg) | Audi | P16 | — | P15 | 13.72 | 15 | 15 | 15 |
| 16 | CAM (Rafael Camara) | Haas F1 Team | P15 | +3 (Doc 36) | P18 | 14.54 | 16 | 17 | 18 |
| 17 | SAI (Carlos Sainz) | Williams | P17 | — | P16 | 15.97 | 17 | 16 | 16 |
| 18 | ALB (Alexander Albon) | Williams | P18 | — | P17 | 16.63 | 18 | 19 | 17 |
| 19 | ALO (Fernando Alonso) | Aston Martin | P19 | — | P19 | 17.10 | 19 | 18 | 19 |
| 20 | STR (Lance Stroll) | Aston Martin | P20 | — | P20 | 18.77 | 22 | 22 | 20 |
| 21 | PER (Sergio Perez) | Cadillac | P22 | +5 (LV Doc 61) | P22 | 18.78 | 20 | 20 | 22 |
| 22 | BOT (Valtteri Bottas) | Cadillac | P21 | — | P21 | 18.99 | 21 | 21 | 21 |

GB, XGB and Ridge columns are **experimental** ranks (`outputs/predictions/qatar_2026_experimental_model_predictions.csv`), not the prediction.

## Reading the result
- The RF puts **ANT ahead of pole-sitter RUS**: 3.20 vs 3.44, a margin far smaller than the model's typical error (test MAE ≈ 3.1). ANT leads the 2026 championship (371 pts) with a better recent form than RUS (avg finish last 3: 4.0 vs 6.3). GB and XGB keep RUS first, so treat P1 as a near coin-flip between the Mercedes drivers.
- **VER P6 → P4** and **HAM P9 → P7** reflect strong recent form (VER avg finish 1.33 over the last 3 races, with two Lusail wins in 2024/2025).
- **COL P14 → P10** and **LIN P8 → P11** are the largest movers. These come from rolling team/driver averages and carry no Qatar-specific pace information.
- Câmara is predicted P16 from P18, but has only 2 prior 2026 starts, so his form features are thin.
- Lusail's 27-lap tyre cap forces at least two stops for every driver. This is **not** a model input; it adds strategy variance the model can't see.

## Validation context (see `outputs/qatar_2026_model_comparison.csv`)
On the held-out 2026 R17–R21 test, the primary RF scored MAE 3.09 (raw score) / 3.18 (rank), against 3.47 for the qualifying-order baseline and 3.98 for the grid baseline. On validation (R13–R16) it was level with the qualifying baseline (3.42 vs 3.42). The gain over the qualifying order is therefore small, rests on 5 test races, and is **not** established as robust.
