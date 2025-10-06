from __future__ import annotations
import pandas as pd

def build_patient_metrics(patients: pd.DataFrame, conditions: pd.DataFrame, encounters: pd.DataFrame, medications: pd.DataFrame) -> pd.DataFrame:
    """Aggregate patient-level counts and join to patients by patient ID."""
    condition_counts  = conditions.groupby("PATIENT").size().rename("condition_count")
    encounter_counts  = encounters.groupby("PATIENT").size().rename("encounter_count")
    medication_counts = medications.groupby("PATIENT").size().rename("medication_count")

    # ensure patient ID index
    if "Id" in patients.columns:
        patients = patients.set_index("Id")
    patients.index.name = "PATIENT"

    to_join = [condition_counts, medication_counts]
    if "encounter_count" not in patients.columns:
        to_join.append(encounter_counts)

    data = patients.join(to_join, how="left")
    return data
