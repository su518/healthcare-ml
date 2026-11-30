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

## Results

Run on a small Synthea sample of 105 patients, so treat every number below as a demonstration of the method, not a finding.

**High-cost patient classifier** (top 25% of patients by total encounter cost)
- ROC AUC of 0.93 on a held-out test set of roughly 20 patients.
- Feature importance: `encounter_count` 0.53, `medication_count` 0.15, `income` 0.13, `condition_count` 0.11, `age` 0.08. Encounter count dominates, which is expected because the label is built from encounter costs.

![ROC curve for the high-cost patient classifier](docs/roc_curve.png)

**COVID-19 vaccination vs infection** (descriptive)

| Group | Patients | Infected | Infection rate |
|---|---|---|---|
| Vaccinated | 72 | 7 | 9.7% |
| Unvaccinated | 33 | 3 | 9.1% |

The two rates are close, and with 10 infections in total, no conclusion can be drawn from this difference.

**Claim anomalies:** The two claims with the largest prediction error (about $4,500 and $1,500) stand out clearly. The next claims in the top 10 have no error, because few claims in the sample have a non-zero outstanding balance.

## Limitations

- Synthea data is simulated, so findings describe the simulation and not real patients.
- The cost regression scores almost perfectly because the outstanding balance it predicts is mostly the claim amount minus payments, and both are model inputs (target leakage). Treat it as a pipeline check, not a predictive result; a useful version would drop those inputs.
- The sample is small (105 patients), so the test set is only about 20 patients and the AUC will change a lot between runs. A larger Synthea export would give more stable results.
- Claim anomaly scores are computed on the same data the model was trained on, so they show which claims the model fits worst, not how it would perform on new claims.
- Both models use simple feature sets and Random Forest defaults, and the project has not been tuned. Treat the metrics as a baseline.
- The COVID comparison is descriptive. It does not control for age, conditions or exposure.
