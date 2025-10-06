# Healthcare ML (Synthea)

End-to-end, project built from Synthea EHR-like data:
- **Calendar-accurate patient age** (handles death dates)
- **Patient-level feature engineering** (conditions, encounters, meds)
- **Cost regression + anomaly detection** for claims
- **High-cost patient classifier** with ROC/AUC + importances
- **COVID-19 vaccination vs infection** cohort analysis

## Quickstart
```bash
# (recommended) create env
python -m venv .venv
# mac/linux
source .venv/bin/activate
# windows powershell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
