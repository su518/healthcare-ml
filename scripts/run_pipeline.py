#!/usr/bin/env python
# Ensure we can import from ./src
import sys, pathlib
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from pathlib import Path
import pandas as pd
from healthcare_ml.utils import get_data_dir, calculate_age
from healthcare_ml.features import build_patient_metrics
from healthcare_ml.modeling import (
    fit_cost_regression,
    fit_high_cost_classifier,
    covid_vax_infection_summary,
)

def main():
    data_dir = get_data_dir()
    print(f"[INFO] DATA_DIR = {data_dir}")

    # Required
    patients     = pd.read_csv(data_dir / "patients.csv")
    conditions   = pd.read_csv(data_dir / "conditions.csv")
    encounters   = pd.read_csv(data_dir / "encounters.csv")
    medications  = pd.read_csv(data_dir / "medications.csv")

    # Optional
    claims_path = data_dir / "claims.csv"
    trx_path    = data_dir / "claims_transactions.csv"
    imm_path    = data_dir / "immunizations.csv"

    claims = pd.read_csv(claims_path) if claims_path.exists() else None
    transactions = pd.read_csv(trx_path) if trx_path.exists() else None
    immunizations = pd.read_csv(imm_path) if imm_path.exists() else None

    # --- DEBUG: show shapes ---
    print(f"[INFO] patients={patients.shape}, conditions={conditions.shape}, encounters={encounters.shape}, medications={medications.shape}")
    if claims is not None and transactions is not None:
        print(f"[INFO] claims={claims.shape}, claims_transactions={transactions.shape}")

    # Patient age + metrics
    patients = calculate_age(patients, reference_date="2025-01-01")
    metrics = build_patient_metrics(patients, conditions, encounters, medications)
    print(f"[INFO] metrics built -> {metrics.shape}")

    out_dir = Path(__file__).resolve().parents[1] / "reports"

    # --- Quick regression preflight to catch join/filter issues ---
    if transactions is not None and claims is not None:
        # normalize join keys and probe
        tx_ids = transactions["CLAIMID"].astype(str).str.strip()
        cl_ids = claims["Id"].astype(str).str.strip()
        matched = tx_ids.drop_duplicates().isin(cl_ids).sum()
        out_col = "OUTSTANDING1" if "OUTSTANDING1" in claims.columns else ("OUTSTANDING" if "OUTSTANDING" in claims.columns else None)
        print(f"[CHECK] unique CLAIMIDs in transactions: {tx_ids.nunique()} ; matched in claims: {matched}")
        print(f"[CHECK] outstanding column detected: {out_col}")

        reg_out = fit_cost_regression(transactions, claims, out_dir)
        print(f"[RESULT] Regression -> R2: {reg_out['r2']}, RMSE: {reg_out['rmse']:.2f}")
        print(f"[RESULT] Anomalies CSV: {reg_out['anomalies_csv']}")
    else:
        print("[SKIP] Cost regression: claims/transactions not found.")

    # High-cost classifier
    clf_out = fit_high_cost_classifier(patients, encounters, metrics, out_dir)
    print(f"[RESULT] Classifier AUC: {clf_out['auc']}")
    if clf_out['roc_png']:
        print(f"[RESULT] ROC: {clf_out['roc_png']}")
    print(f"[RESULT] Importances: {clf_out['importances_csv']}")

    # COVID analysis
    if immunizations is not None:
        summary = covid_vax_infection_summary(patients, immunizations, conditions)
        summary_path = out_dir / "covid_vax_infection_summary.csv"
        summary.to_csv(summary_path, index=False)
        print(f"[RESULT] COVID vax/infection summary -> {summary_path}")
    else:
        print("[SKIP] COVID analysis: immunizations not found.")

if __name__ == "__main__":
    main()

