# Qatar 2026 — Starting grid & penalty audit

**Event:** FORMULA 1 QATAR AIRWAYS QATAR GRAND PRIX 2026, Round 22, Lusail International Circuit
**Grid status:** **OFFICIAL — verified against FIA Final Starting Grid (Doc 44)**

## Sources (retrieved 2026-11-29, ~16:05–16:10 UTC)

| Source | Identity | Published | Archived copy / SHA256 |
|---|---|---|---|
| FIA Doc 44 — Final Starting Grid | Stewards → All Teams | 29 Nov 2026 18:00 local (AST, UTC+3) = 15:00 UTC — **before** 16:00 UTC race start | `data/raw/qatar_2026/fia_documents/doc44_final_starting_grid.pdf` · `8c8a2d7d…44dc` |
| FIA Doc 39 — Provisional Starting Grid | Stewards → All Teams | 28 Nov 2026 23:35 local | `doc39_provisional_starting_grid.pdf` · `5a2067bf…2682` |
| FIA Doc 36 — Infringement Car 51, unnecessarily impeding Car 5 | Stewards → TGR Haas F1 Team | 28 Nov 2026 22:58 local | `doc36_infringement_car51_impeding_car5.pdf` · `8b581056…1605` |
| formula1.com results — Qatar starting grid | https://www.formula1.com/en/results/2026/races/1301/qatar/starting-grid | n/a | not archived (cross-check) |
| formula1.com article "OFFICIAL 2026 QATAR GRAND PRIX GRID" | https://www.formula1.com/en/latest/article/official-grid-who-starts-where-in-qatar-after-camara-and-perez-penalties.3azM74UqadmNHBcFAOlNSX | 29 Nov 2026 15:05 UTC | not archived (cross-check) |
| FastF1 Qualifying classification | `fastf1.get_session(2026, 22, 'Q').results` | n/a | `data/raw/qatar_2026/qatar_2026_qualifying.csv` |
| Q1/Q2/Q3 segment times | crash.net and planetf1.com full qualifying tables (28 Nov 2026) — identical to each other and to Doc 44 grid-sheet times | n/a | encoded in `qatar_2026_official_starting_grid.csv` |

FIA document listing: https://www.fia.com/documents/championships/fia-formula-one-world-championship-14/season/season-2026-2072
PDF URLs: `https://www.fia.com/system/files/decision-document/2026_qatar_grand_prix_-_final_starting_grid.pdf`,
`…_-_provisional_starting_grid.pdf`, `…_-_infringement_-_car_51_-_unnecessarily_impeding_of_car_5.pdf`.

## Penalties

| Car | Driver | Places | Reason (verbatim from FIA) | Document | Effect |
|---|---|---|---|---|---|
| 51 | Rafael Câmara (TGR Haas F1 Team) | 3 | "Car 51 unnecessarily impeded Car 5 in turn 16." Breach of Art. B4.1.1. "Drop of 3 grid positions for the next Race in which the driver participates." | Qatar Doc 36 | Q15 → grid **P18** |
| 11 | Sergio Pérez (Cadillac Formula 1 Team) | 5 | "5 place grid penalty - Causing a collision" | 2026 Las Vegas GP Stewards Doc 61 (cited on Qatar Doc 44; the Las Vegas PDF itself was **not** retrieved) | Q22 → grid **P22** (already last; penalty has no positional effect) |

The reported claims (Câmara Q15 → P18; Pérez five places from Las Vegas → P22) are **confirmed** by FIA Doc 44.

**Promotions:** Hülkenberg Q16 → P15, Sainz Q17 → P16, Albon Q18 → P17 (each moves up one place when Câmara drops behind them).

**No double application.** The pipeline uses Doc 44's `final_grid_position` directly. `src.predict_qatar.validate_grid` independently re-derives the grid from qualifying order + documented penalties and asserts equality with Doc 44 (PASS). Doc 39 (provisional) and Doc 44 (final) list identical orders.

## Full grid

| Driver | No. | Team (FIA) | Quali | Best lap (min Q1–Q3) | Original grid | Penalty | Final grid |
|---|---|---|---|---|---|---|---|
| RUS | 63 | Mercedes-AMG PETRONAS F1 Team | 1 | 1:21.695 | 1 | — | 1 |
| ANT | 12 | Mercedes-AMG PETRONAS F1 Team | 2 | 1:21.823 | 2 | — | 2 |
| NOR | 1 | McLaren Mastercard F1 Team | 3 | 1:22.175 | 3 | — | 3 |
| PIA | 81 | McLaren Mastercard F1 Team | 4 | 1:22.245 | 4 | — | 4 |
| HAD | 6 | Oracle Red Bull Racing | 5 | 1:22.291 | 5 | — | 5 |
| VER | 3 | Oracle Red Bull Racing | 6 | 1:22.332 | 6 | — | 6 |
| LEC | 16 | Scuderia Ferrari HP | 7 | 1:22.955 | 7 | — | 7 |
| LIN | 41 | Visa Cash App Racing Bulls F1 Team | 8 | 1:23.032 | 8 | — | 8 |
| HAM | 44 | Scuderia Ferrari HP | 9 | 1:23.108 | 9 | — | 9 |
| LAW | 30 | Visa Cash App Racing Bulls F1 Team | 10 | 1:23.127 (Q2) | 10 | — | 10 |
| BEA | 87 | TGR Haas F1 Team | 11 | 1:23.367 | 11 | — | 11 |
| GAS | 10 | BWT Alpine F1 Team | 12 | 1:23.568 | 12 | — | 12 |
| BOR | 5 | Audi Revolut F1 Team | 13 | 1:23.654 | 13 | — | 13 |
| COL | 43 | BWT Alpine F1 Team | 14 | 1:23.659 | 14 | — | 14 |
| CAM | 51 | TGR Haas F1 Team | 15 | 1:23.863 | 15 | +3 (Doc 36) | **18** |
| HUL | 27 | Audi Revolut F1 Team | 16 | 1:23.867 (Q1) | 16 | — | **15** |
| SAI | 55 | Atlassian Williams F1 Team | 17 | 1:24.370 | 17 | — | **16** |
| ALB | 23 | Atlassian Williams F1 Team | 18 | 1:24.552 | 18 | — | **17** |
| ALO | 14 | Aston Martin Aramco F1 Team | 19 | 1:24.710 | 19 | — | 19 |
| STR | 18 | Aston Martin Aramco F1 Team | 20 | 1:25.250 | 20 | — | 20 |
| BOT | 77 | Cadillac Formula 1 Team | 21 | 1:25.363 | 21 | — | 21 |
| PER | 11 | Cadillac Formula 1 Team | 22 | 1:25.799 | 22 | +5 (LV Doc 61) | 22 |

Note: Doc 44 prints each driver's time from their final segment (e.g. HUL 1:23.899 in Q2). The model's `qualifying_best_lap_s` uses min(Q1, Q2, Q3), giving HUL 1:23.867 and LAW 1:23.127, to match how R17–R21 history was built. `qualifying_position` is the official classification and is never derived from lap times.

## Checks (all PASS)
The same grid checks run inside `src/predict_qatar.py` (`validate_grid`) on every run. The full integrity audit script (`src/qatar_pre_race_audit.py`) is kept local and not published.
- 22 drivers, matching the FIA Doc 44 grid and the FastF1 entry list (car numbers, qualifying order).
- `final_grid_position` unique P1–P22; `qualifying_position` unique P1–P22.
- 11 constructors × 2 drivers; FastF1 team names map to the training-data constructor names via `src.features.CONSTRUCTOR_NORMALIZATION`.
- Re-derived grid equals Doc 44.
- No pit-lane starts recorded on Doc 44.
