# Healthcare ML (Synthea)

**Business question:** Which patients drive the highest healthcare costs, which claims look unusual, and did COVID-19 vaccination relate to infection in a synthetic patient population?

This project turns Synthea (synthetic electronic health record) data into patient-level features, two models and a cohort analysis. Synthea contains no real patient data, so it is safe to share and rerun.

## What it does

| Step | What it does | Code |
|---|---|---|
| 1. Patient age | Calendar-accurate age, calculated at death date for deceased patients and at a reference date otherwise | `src/healthcare_ml/utils.py` |
| 2. Feature engineering | Counts conditions, encounters and medications per patient and joins them to the patient table | `src/healthcare_ml/features.py` |
| 3. Claim charge regression + anomaly flags | Random Forest regression predicting the total charge per claim from claim attributes known up front (provider, department, claim type, number of diagnoses, secondary insurance, service month and year), then flags the 10 claims whose charge differs most from the out-of-fold prediction | `src/healthcare_ml/modeling.py` |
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

- `top_anomalous_claims.csv` — the 10 claims with the largest gap between actual and predicted charge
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

**Claim charge regression and anomaly flags** (run on the 106-patient download, 12,654 claims)
- Held-out R² of 0.06 and RMSE of about $3,580, against a mean charge of about $1,209. Claim attributes known up front explain very little of the charge, because most of the cost depends on which procedures were billed, and that is not available when the claim is created.
- The 10 flagged claims are the largest charges the model could not explain. The top one is a $103,958 charge predicted at about $20,700, so the flags point to real high-cost outliers.

## Limitations

- Synthea data is simulated, so findings describe the simulation and not real patients.
- An earlier version predicted the outstanding balance, which is almost always zero and is mostly the claim amount minus payments, so it scored near-perfectly through target leakage. The model now predicts the total charge from inputs known up front and has a deliberately low R²; treat it as a baseline for flagging unusual claims.
- The sample is small (105 patients), so the test set is only about 20 patients and the AUC will change a lot between runs. A larger Synthea export would give more stable results.
- Anomaly scores come from 5-fold out-of-fold predictions, so each claim is scored by a model that did not see it.
- Both models use simple feature sets and Random Forest defaults, and the project has not been tuned. Treat the metrics as a baseline.
- The COVID comparison is descriptive. It does not control for age, conditions or exposure.
