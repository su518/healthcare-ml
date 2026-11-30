# Healthcare ML (Synthea)

**Business question:** Which patients drive the highest healthcare costs, which claims look unusual, and did COVID-19 vaccination relate to infection in a synthetic patient population?

This project turns Synthea (synthetic electronic health record) data into patient-level features, two models and a cohort analysis. Synthea contains no real patient data, so it is safe to share and rerun.

## What it does

| Step | What it does | Code |
|---|---|---|
| 1. Patient age | Calendar-accurate age, calculated at death date for deceased patients and at a reference date otherwise | `src/healthcare_ml/utils.py` |
| 2. Feature engineering | Counts conditions, encounters and medications per patient and joins them to the patient table | `src/healthcare_ml/features.py` |
| 3. Cost regression + anomaly flags | Random Forest regression predicting outstanding claim cost from claim transactions, then flags the 10 claims with the largest prediction error for review | `src/healthcare_ml/modeling.py` |
| 4. High-cost patient classifier | Random Forest classifier labelling the top 25% of patients by total encounter cost, evaluated with ROC/AUC and feature importances | `src/healthcare_ml/modeling.py` |
| 5. COVID-19 cohort analysis | Compares infection rates between vaccinated and unvaccinated patients | `src/healthcare_ml/modeling.py` |

## Tools

Python (Pandas, NumPy, scikit-learn, matplotlib)

## Data

Download a Synthea CSV export and place these files in a `data/` folder (or set the `DATA_DIR` environment variable):

- Required: `patients.csv`, `conditions.csv`, `encounters.csv`, `medications.csv`
- Optional: `claims.csv` and `claims_transactions.csv` (cost regression), `immunizations.csv` (COVID analysis)

Any optional step is skipped automatically if its file is missing.

## Running it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/run_pipeline.py
```

## Outputs

Written to a `reports/` folder:

- `top_anomalous_claims.csv` — the 10 claims with the largest regression error
- `roc_curve.png` — ROC curve for the high-cost patient classifier
- `feature_importances.csv` — which patient features drive the classifier
- `covid_vax_infection_summary.csv` — patient counts and infection rate by vaccination group

## Limitations

- Synthea data is simulated, so findings describe the simulation and not real patients.
- Both models use simple feature sets and Random Forest defaults, and the project has not been tuned. Treat the metrics as a baseline.
- The COVID comparison is descriptive. It does not control for age, conditions or exposure.
