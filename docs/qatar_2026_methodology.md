# Qatar 2026 — Methodology (and audit of the existing project methodology)

## 1. Existing project audit (from code and reports, not from memory)

### Architecture
| Module | Role |
|---|---|
| `src/data_loader.py` | FastF1 loading; `extract_race_results`, `extract_qualifying_results`, `collect_event_sessions` (pure, returns frames) |
| `src/features.py` | V1 feature engineering; constructor normalisation; DNF definition; leakage spot checks |
| `src/train.py` | Model zoo (`get_models`), pipelines, chronological splits, metrics; writes `outputs/model_results.csv` |
| `src/predict_hungary.py`, `src/predict_hungary_final.py` | Hungary pre-quali / final; teammate-gap and avg-gap-to-pole candidate features |
| `src/predict_singapore.py`, `src/singapore_config.py`, `src/weekend_sessions.py`, `src/circuit_history.py`, `src/singapore_pre_race_audit.py` | Singapore staged pipeline (A–E) and the Ridge experiment |
| `src/extend_season_rounds.py` | **Appends rows to `data/raw/*.csv` in place.** Qatar therefore does not call it, nor `predict_singapore.rebuild_modeling_through_r16` (which writes into `data/processed/`). |
| `src/event_identity.py` | Canonical venue fix (2026 R16 "Bahrain GP" held at Sepang) |

**Models are trained from scratch on every run.** `models/` is empty, and the code contains no pickle/joblib.

### Models actually implemented
| Estimator | Hyperparameters | Status |
|---|---|---|
| `RandomForestRegressor` | n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1 | **Primary** (Hungary and Singapore final rank columns `rf_*`) |
| `GradientBoostingRegressor` | n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42 | Comparison / agreement |
| `XGBRegressor` (xgboost 3.3.0 installed) | n_estimators=200, max_depth=4, learning_rate=0.1, objective=reg:squarederror, random_state=42 | Comparison / agreement |
| `Ridge` (median imputer + StandardScaler) | alpha from {0.01…1000}, chosen on an inner chronological val (2026 R11–R13) → 100 | **Experimental** — Singapore only (`src/singapore_pre_race_audit.py`) |

All tree models sit in `Pipeline([SimpleImputer(median), model])`, with the imputer fitted on training rows only.

### Features (`src/train.py`)
- **PRE (8):** avg_finish_last_3, avg_finish_last_5, avg_quali_last_3, points_last_5 (sum), dnf_rate_last_5, constructor_avg_finish_last_3, constructor_points_last_5, is_2026.
- **POST (11):** PRE + grid_position, qualifying_position, gap_to_pole_s.
- **Target:** `finishing_position` (FastF1 classified Position; retirements carry their classified order).
- **Driver/constructor encoding:** no one-hot or IDs. Identity enters only through rolling statistics.
- **Excluded:** `driver_previous_circuit_finish` and `driver_circuit_avg_finish` (computed, but excluded by `EXCLUDED_FROM_FEATURES`).
- **Rolling:** `shift(1)` before every window, grouped by driver or constructor and sorted by (season, round). The current race never enters its own features. This is verified by `features.validate_leakage` and Singapore `test_rolling_features_exclude_current_race`.
- **DNF:** Retired / Did not start / Disqualified.
- **Hungary variant:** the final Hungary forecast added `teammate_quali_gap_s` (12 features), selected on the same validation split. Singapore Stage E used the 11 POST features.

### Evaluation as implemented (verified figures)
| Report | Split | Result |
|---|---|---|
| `outputs/model_results.csv` (Hungary) | train 2024+2025+2026 R1–7 (1,112 rows) / val 2026 R8–10 (66 rows) | RF POST MAE **3.070**; GB 3.271; XGB 3.344; **quali baseline 2.818**; grid baseline 3.030 |
| same | secondary: train 2024 / val 2025 (479 / 479) | RF POST 3.249; GB 3.263; XGB 3.364 |
| `outputs/singapore_2026_post_model_validation_comparison.csv` | train <2026 R14 (1,244) / val 2026 R14–16 (66) | Ridge 3.607; RF 3.632; GB 3.727; XGB 3.853; **quali 3.625**; grid 3.667 |

Weaknesses found:
1. **No separate test set** in either Hungary or Singapore. Validation results guided feature and model choices and were then reported as the evaluation.
2. The validation sets are tiny (3 races, 66 rows).
3. On both earlier splits the RF did **not** beat the qualifying-order baseline; Hungary's documentation already says so.
4. Metrics are computed on raw regression scores, while baselines are integer positions. This is slightly apples-to-oranges, so Qatar reports both.
5. R² and Spearman were not reported for Hungary.

No target leakage was found. The splits are chronological at race level, `verify_no_overlap` is enforced, and imputers are fitted inside each pipeline.

## 2. Qatar implementation

### Data and cutoff
History is 2024 R1 → 2026 R21: protected raw CSVs (read-only) plus R17–R21 fetched into `data/raw/qatar_2026/`. Qatar inputs are the qualifying classification and the FIA Doc 44 final grid (15:00 UTC). The Qatar race session is never loaded (`qatar_collect._guard`).

### Features
These are exactly the existing 11 POST features, built with the unmodified `src.features` functions. `grid_position` is the **official final starting grid** (Doc 44), which matches its training definition: FastF1 `GridPosition`, the actual start slot after penalties. `qualifying_position` stays a separate column.

> **Update (see `docs/qatar_2026_status_and_limitations.md`):** practice pace and long runs were unavailable *via FastF1* when the prediction was frozen. They were later recovered from official FIA timing documents for supplementary analysis only (`src/qatar_practice_fia.py`). They are still not model inputs, and no practice-informed model was built.

**Not model inputs (supplementary only):** practice pace (unavailable via FastF1 at prediction time), long runs (same), tyre rules, Lusail history, championship standings, teammate qualifying gap. None of these has a compatible, complete training definition in the existing feature set, so the feature columns are unchanged.

### Chronological race-level evaluation (new: train / validation / test)
| Split | Races | Rows | Use |
|---|---|---|---|
| TRAIN | 2024 R1–24, 2025 R1–24, 2026 R1–R12 | 1,222 | fit |
| VALIDATION | 2026 R13–R16 | 88 | model comparison, Ridge alpha (selected 100) |
| TEST | 2026 R17–R21 | 110 | models refit on TRAIN+VAL, scored **once** |
| INFERENCE | 2026 R22 Qatar | 22 | models refit on all 1,420 rows |

Metrics: MAE / RMSE / R² on raw scores, plus MAE / RMSE on within-race ranks; mean per-race Spearman; exact-position accuracy; top-5 overlap; winner accuracy; podium hit rate. Baselines use the same rows: qualifying position, and starting grid (pit-lane start → back of the field).

### Results (from `outputs/qatar_2026_model_comparison.csv`)
| Model | Train MAE | Val MAE | Test MAE (score) | Test MAE (rank) | Test RMSE | Test R² | Test Spearman | Exact | Top-5 |
|---|---|---|---|---|---|---|---|---|---|
| **RF POST (primary)** | 2.260 | 3.421 | **3.086** | **3.182** | 3.959 | 0.611 | 0.789 | 0.109 | 0.72 |
| Ridge POST (α=100) | 3.108 | 3.413 | 3.113 | 3.236 | 3.977 | 0.607 | 0.775 | 0.118 | 0.76 |
| GB POST | 2.069 | 3.401 | 3.334 | 3.364 | 4.196 | 0.563 | 0.759 | 0.136 | 0.72 |
| XGB POST | 1.629 | 3.542 | 3.312 | 3.473 | 4.155 | 0.571 | 0.747 | 0.109 | 0.64 |
| Qualifying baseline | — | 3.420 | 3.473 | 3.473 | 4.610 | 0.472 | 0.736 | 0.100 | 0.72 |
| Grid baseline | — | 3.705 | 3.982 | 3.982 | 5.555 | 0.233 | 0.617 | 0.118 | 0.68 |

PRE-configuration rows are in the CSV; they are worse than POST on validation.

Interpretation:
- On **validation**, RF POST is level with the qualifying baseline (3.421 vs 3.420).
- On **test**, it beats it by about 0.3–0.4 positions MAE.
- With 5 test races, that gain is suggestive, not conclusive.
- Training MAE (2.26) is far below validation/test, so the RF partly memorises training data. Training MAE is not evidence of generalisation.
- On test, the grid baseline picked 4 of 5 winners against the RF's 2 of 5.
- The RF stays primary because it is the existing primary. Ridge comes very close (test 3.11), but it was not auto-promoted.

### Feature importance (`outputs/qatar_2026_feature_importance.csv`)
RF impurity importance: qualifying_position 0.44, gap_to_pole_s 0.16, grid_position 0.13; everything else ≤ 0.05. Test permutation importance (MAE increase) puts the same three on top (0.85 / 0.64 / 0.26).

### Ranking
`predicted_position` is the unique ascending rank of `rf_raw_score`, with ties broken by official grid and then driver code. Raw scores are preserved.

### Reproducibility
- `python -m src.qatar_collect --history` / `--weekend`
- `python -m src.predict_qatar` (refuses to overwrite an existing freeze manifest)
- `python -m src.qatar_pre_race_audit` (local integrity audit; needs the local protected-file checksum baseline, which is not published)
- Practice analysis (supplementary): `python -m src.qatar_practice_fia`, which needs the FIA timing PDFs/text under `data/raw/qatar_2026/practice/`
- After the race: `python -m src.qatar_post_race_final_eval --classification <official.csv> --label official`

> **Correction:** an earlier version of this section said to run `python -m src.qatar_post_race_eval --use-race-data`. **Do not use that helper.** It is superseded and writes to `outputs/qatar_2026_post_race_evaluation.md` without an overwrite guard. Use `src.qatar_post_race_final_eval`, which verifies the frozen-prediction checksum and never overwrites existing files. See `docs/qatar_2026_status_and_limitations.md` §5.

Refitting the primary model reproduces the raw scores exactly (`primary_refit_reproducible: true`). Environment: Python 3.13, scikit-learn 1.9.0, pandas 2.3.3, numpy 2.4.6, FastF1 3.8.3.
