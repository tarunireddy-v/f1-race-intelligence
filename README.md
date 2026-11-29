# 🏎️ F1 Race Intelligence — 2026

A machine learning project that predicts Formula 1 race finishing positions using historical race data, driver performance and qualifying information.

This project explores how machine learning can be applied to Formula 1, from collecting historical data and engineering performance features to training prediction models and evaluating their results across different race weekends.

## 🚀 Project Overview

F1 Race Intelligence uses historical Formula 1 race and qualifying data to predict how drivers are expected to finish a Grand Prix.

The project focuses on:

- Historical driver and constructor performance.
- Recent race finishing positions and qualifying results.
- Driver points and DNF trends.
- Starting-grid and qualifying information.
- Machine learning models for race-position prediction.
- Comparing predictions against qualifying-order and starting-grid baselines.

The pipeline has been developed and extended across three selected races from the 2026 Formula 1 season: Hungary, Singapore and Qatar.

## 📊 Data Sources

- **FastF1:** Historical Formula 1 race and qualifying results.
- **Historical race data:** Driver finishing positions, points, DNFs and constructor performance.
- **Qualifying data:** Qualifying positions, lap times and gaps to pole.
- **FIA timing documents:** Official Qatar practice-session classifications and lap-time information.

## 🏁 How It Works

The project follows a machine learning workflow:

1. **Data Collection:** Collect historical race and qualifying information using FastF1 and other available sources.
2. **Data Preprocessing:** Clean and organise driver, constructor and race information.
3. **Feature Engineering:** Create rolling performance features using previous race results and qualifying history.
4. **Model Training:** Train and compare different machine learning regression models.
5. **Prediction:** Estimate each driver's expected finishing position.
6. **Evaluation:** Compare model predictions against actual or provisional race results and baseline approaches.

### Features Used

The prediction pipeline uses features such as:

- Driver's recent finishing positions.
- Recent qualifying performance.
- Points scored in recent races.
- Driver DNF frequency.
- Constructor's recent finishing performance.
- Current regulation-era indicator.
- Starting-grid position.
- Qualifying position and gap to pole.

Rolling historical features are shifted to ensure that information from the race being predicted is not used to generate its own prediction.

## 🤖 Machine Learning Models

The project explores the following models:

- **Random Forest Regressor:** Primary prediction model.
- **Gradient Boosting Regressor:** Comparison model.
- **XGBoost Regressor:** Comparison model.
- **Ridge Regression:** Experimental model.

Models are evaluated using chronological, race-level validation rather than random row splits.

Mean Absolute Error (MAE) is used as the primary evaluation metric, alongside RMSE and rank correlation where applicable.

Predictions are also compared against two simple baselines:

- Qualifying-order baseline.
- Starting-grid baseline.

## 🏎️ Race Predictions

### 1. Hungarian Grand Prix — Round 11

The initial implementation of the race prediction pipeline.

- Developed the historical data collection and feature engineering workflow.
- Trained Random Forest, Gradient Boosting and XGBoost models.
- Generated a post-qualifying race prediction.
- Compared machine learning performance against qualifying order and starting grid.

**Validation result:**

| Model | MAE |
|---|---:|
| Random Forest | 3.070 |
| Qualifying baseline | 2.818 |

The qualifying baseline performed better than the Random Forest model, highlighting the difficulty of improving on qualifying performance in Formula 1.

📄 [Final forecast](docs/hungary_2026_final_forecast.md) · [Prediction snapshot](outputs/hungary_2026_prediction_snapshot.md)

### 2. Singapore Grand Prix — Round 17

Extended the pipeline with a staged prediction workflow for a sprint weekend.

- Explored multiple prediction stages using information available at different points of the race weekend.
- Added further driver and constructor performance analysis.
- Compared Random Forest, Gradient Boosting, XGBoost and experimental Ridge regression.
- Investigated the influence of qualifying and starting-grid information.

**Validation result:**

| Model | MAE |
|---|---:|
| Ridge Regression | 3.607 |
| Random Forest | 3.632 |
| Qualifying baseline | 3.625 |

The results were approximately comparable, with Ridge performing marginally better than the qualifying baseline.

📄 [Methodology](docs/singapore_2026_methodology.md) · [Prediction snapshot](outputs/singapore_2026_prediction_snapshot_for_github.md)

### 3. Qatar Grand Prix — Round 22

Extended the project with a separate race-specific pipeline, FIA practice-data extraction and post-race analysis.

- Built a dedicated Qatar prediction workflow.
- Generated and preserved a prediction using the official final starting grid.
- Recovered FP1, FP2 and FP3 timing information from official FIA documents.
- Compared practice performance with the original model prediction.
- Evaluated the frozen prediction against a provisional race classification.

**Provisional evaluation result** (19 classified finishers; the 3 retirements are excluded):

| Metric | Result |
|---|---:|
| Random Forest MAE | 1.16 |
| Starting-grid baseline MAE | 1.26 |
| Qualifying baseline MAE | 1.37 |
| Spearman correlation | 0.96 |
| Exact position matches | 7 |
| Drivers within two positions | 17 / 19 |

The Random Forest prediction outperformed both the qualifying-order and starting-grid baselines in this provisional evaluation.

*Note: The Qatar prediction was generated 11 minutes after the scheduled race start, using pre-race information only. No race-session data was used. The post-race evaluation is based on a provisional classification and is subject to revision.*

📄 [Status & limitations (read first)](docs/qatar_2026_status_and_limitations.md) · [Methodology](docs/qatar_2026_methodology.md) · [Prediction snapshot](outputs/qatar_2026_prediction_snapshot.md) · [Post-race evaluation](outputs/qatar_2026_post_race_evaluation.md)

## 🔍 Qatar Practice Analysis

Recovered FP1, FP2 and FP3 data from official FIA timing documents and analysed driver pace, fastest laps, sector performance and FP2 long runs.

Practice analysis was kept separate from the prediction model due to limited historical practice-data availability.

📄 [Practice pace analysis](outputs/qatar_2026_practice_pace_analysis.md)

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data collection | FastF1, FIA timing documents |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost |
| Statistics | SciPy |
| Version control | Git, GitHub |

## 📁 Repository Structure

```text
F1-Race-Intelligence/
│
├── src/
│   ├── Shared data collection and feature engineering
│   ├── Model training and prediction
│   └── Race-specific prediction pipelines
│
├── data/
│   └── processed/
│       └── Historical and race-specific datasets
│
├── docs/
│   └── Race context and methodology
│
├── outputs/
│   ├── predictions/
│   ├── model comparisons
│   ├── practice analysis
│   └── post-race evaluations
│
├── README.md
└── requirements.txt
```

## 🔧 Getting Started

Clone the repository:

```bash
git clone https://github.com/tarunireddy-v/f1-race-intelligence.git
cd f1-race-intelligence
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

For race-specific prediction and reproduction instructions, refer to the corresponding methodology documents in the `docs/` directory.

Raw data and local cache files are excluded from the repository. Some race-specific inputs must be collected or supplied separately before reproducing a prediction.

## 📜 Disclaimer

This is an independent educational and portfolio project. It is not affiliated with Formula 1, the FIA or any Formula 1 team.

Formula 1 names and related data belong to their respective owners. Predictions are not betting advice.