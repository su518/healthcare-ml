from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve, auc
import matplotlib.pyplot as plt

# ---- Regression: outstanding claim cost + anomaly detection ----
def fit_cost_regression(transactions: pd.DataFrame, claims: pd.DataFrame, out_dir: Path) -> dict:
    # normalize join keys (avoid mismatches)
    transactions = transactions.copy()
    claims = claims.copy()
    transactions["CLAIMID"] = transactions["CLAIMID"].astype(str).str.strip()
    claims["Id"] = claims["Id"].astype(str).str.strip()

    # aggregate by CLAIMID
    grouped = transactions.groupby('CLAIMID').agg({'AMOUNT':'sum','PAYMENTS':'sum'})
    denom = grouped['PAYMENTS'].replace(0, np.nan)
    grouped['AMOUNT_PER_PAYMENT'] = (grouped['AMOUNT'] / denom).fillna(0)

    # detect outstanding column name
    out_col = "OUTSTANDING1" if "OUTSTANDING1" in claims.columns else (
              "OUTSTANDING" if "OUTSTANDING" in claims.columns else None)
    if out_col is None:
        raise KeyError("Neither OUTSTANDING1 nor OUTSTANDING found in claims.csv")

    claims_subset = claims.set_index('Id')[['PATIENTID','PROVIDERID','STATUS1', out_col]]
    data = grouped.join(claims_subset, how='left').fillna(0)

    # encode categoricals
    for col in ['STATUS1','PROVIDERID']:
        if col in data.columns and data[col].dtype == 'object':
            data[col] = pd.factorize(data[col])[0]

    # features/target
    features = ['AMOUNT','PAYMENTS','AMOUNT_PER_PAYMENT','STATUS1','PROVIDERID']
    X = data[features]
    y = pd.to_numeric(data[out_col], errors='coerce').fillna(0)

    n = len(X)
    model = RandomForestRegressor(random_state=42)

    if n < 4:
        model.fit(X, y)
        y_hat = model.predict(X)
        r2 = float('nan')
        rmse = float(np.sqrt(mean_squared_error(y, y_hat)))
    else:
        test_n = min(max(2, int(np.ceil(0.2 * n))), n - 1)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_n, random_state=42)
        model.fit(X_train, y_train)
        y_hat = model.predict(X_test)
        r2 = float(r2_score(y_test, y_hat)) if len(y_test) >= 2 else float('nan')
        rmse = float(np.sqrt(mean_squared_error(y_test, y_hat)))

    # anomalies on all rows
    y_pred_all = model.predict(X)
    residuals = (y - y_pred_all).abs()
    anomalies = residuals.nlargest(10)
    anomalous_claims = data.loc[anomalies.index].copy()
    anomalous_claims['Residual_Error'] = anomalies

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "top_anomalous_claims.csv"
    anomalous_claims[['PATIENTID','PROVIDERID', out_col, 'Residual_Error']]\
        .sort_values('Residual_Error', ascending=False)\
        .to_csv(csv_path, index=True)

    return {"model": model, "r2": r2, "rmse": rmse, "anomalies_csv": str(csv_path)}

# ---- Classification: high-cost patients ----
def fit_high_cost_classifier(patients: pd.DataFrame, encounters: pd.DataFrame, metrics: pd.DataFrame, out_dir: Path) -> dict:
    if "Id" in patients.columns:
        patients = patients.set_index("Id")
    patients.index.name = "PATIENT"

    patients['INCOME'] = pd.to_numeric(patients.get('INCOME', 0), errors='coerce').fillna(0)
    if 'AGE' not in patients.columns:
        from .utils import calculate_age
        patients = calculate_age(patients, reference_date='2025-01-01')

    if 'PATIENT' in metrics.columns:
        metrics = metrics.set_index('PATIENT')
    metrics.index.name = 'PATIENT'
    for col in ['condition_count','medication_count','encounter_count']:
        if col not in metrics.columns: metrics[col] = 0

    features = patients[['AGE','INCOME']].rename(columns={'AGE':'age','INCOME':'income'}).join(
        metrics[['condition_count','medication_count','encounter_count']], how='left'
    ).fillna(0)

    encounters['TOTAL_CLAIM_COST'] = pd.to_numeric(encounters['TOTAL_CLAIM_COST'], errors='coerce').fillna(0)
    cost_per_patient = encounters.groupby('PATIENT')['TOTAL_CLAIM_COST'].sum()
    threshold = cost_per_patient.quantile(0.75)
    labels = (cost_per_patient >= threshold).astype(int).rename('high_cost')

    data = features.join(labels, how='inner')
    X = data[['age','income','condition_count','medication_count','encounter_count']].fillna(0)
    y = data['high_cost']

    vc = y.value_counts()
    stratify = y if (len(vc)==2 and vc.min()>=2) else None

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=stratify, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:,1]
    auc_score = float(roc_auc_score(y_test, y_prob))

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = float(auc(fpr, tpr))

    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8,6))
    plt.plot(fpr, tpr, lw=2, label=f'ROC (AUC={roc_auc:.2f})')
    plt.plot([0,1],[0,1], linestyle='--', lw=1, label='Random')
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title('High-Cost Classifier ROC')
    plt.legend(loc='lower right')
    fig_path = out_dir / "roc_curve.png"
    plt.tight_layout(); plt.savefig(fig_path); plt.close()

    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    imp_path = out_dir / "feature_importances.csv"
    importances.to_csv(imp_path, header=["importance"])

    return {"model": model, "auc": auc_score, "roc_png": str(fig_path), "importances_csv": str(imp_path)}

# ---- COVID vaccination vs infection analysis ----
def covid_vax_infection_summary(patients: pd.DataFrame, immunizations: pd.DataFrame, conditions: pd.DataFrame) -> pd.DataFrame:
    if "Id" in patients.columns:
        patients = patients.set_index("Id")
    patients.index.name = "PATIENT"
    all_patients = set(patients.index.astype(str))

    vax_pat = r'(covid|sars[\s-]*cov[\s-]*2)'
    covid_vax = immunizations[immunizations['DESCRIPTION'].str.contains(vax_pat, case=False, na=False)]
    vaccinated_patients = set(covid_vax['PATIENT'].astype(str).unique())

    unvaccinated_patients = all_patients - vaccinated_patients

    cond_pat = r'(covid|sars[\s-]*cov[\s-]*2|coronavirus 2 \((?:disorder)\)|u07\.1)'
    covid_conditions = conditions[conditions['DESCRIPTION'].str.contains(cond_pat, case=False, na=False)]
    covid_positive_patients = set(covid_conditions['PATIENT'].astype(str).unique())

    def safe_rate(n, d):
        return float(n / d * 100.0) if d else float('nan')

    vaccinated_count = len(vaccinated_patients)
    unvaccinated_count = len(unvaccinated_patients)
    vaccinated_infected = len(vaccinated_patients & covid_positive_patients)
    unvaccinated_infected = len(unvaccinated_patients & covid_positive_patients)

    return pd.DataFrame({
        'group': ['vaccinated','unvaccinated'],
        'n_patients': [vaccinated_count, unvaccinated_count],
        'n_infected': [vaccinated_infected, unvaccinated_infected],
        'infection_rate_%': [safe_rate(vaccinated_infected, vaccinated_count), safe_rate(unvaccinated_infected, unvaccinated_count)]
    })
