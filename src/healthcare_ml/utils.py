from __future__ import annotations
from pathlib import Path
from typing import Optional
import pandas as pd
import os

def get_data_dir(env_var: str = "DATA_DIR", default: Optional[str] = None) -> Path:
    """
    Resolve the data directory:
      1) If ENV var DATA_DIR is set, use it
      2) else if `default` is provided, use it
      3) else use <project_root>/data  (two levels up from this file)
    """
    val = os.getenv(env_var)
    if val:
        return Path(val)
    if default is not None:
        return Path(default)
    return Path(__file__).resolve().parents[2] / "data"

def calculate_age(df: pd.DataFrame, reference_date: str | None = None) -> pd.DataFrame:
    """
    Calendar-accurate age. If DEATHDATE exists, compute age at death;
    otherwise compute age at `reference_date` (or today if not given).
    """
    df = df.copy()
    dob = pd.to_datetime(df.get("BIRTHDATE"), errors="coerce")
    ref = (pd.Timestamp.today().normalize()
           if reference_date is None
           else pd.to_datetime(reference_date).normalize())
    if "DEATHDATE" in df.columns:
        dod = pd.to_datetime(df["DEATHDATE"], errors="coerce")
        ref_eff = dod.fillna(ref)
    else:
        ref_eff = pd.Series(ref, index=df.index)

    before_bday = (
        (ref_eff.dt.month < dob.dt.month) |
        ((ref_eff.dt.month == dob.dt.month) & (ref_eff.dt.day < dob.dt.day))
    ).astype(int)

    age = ref_eff.dt.year - dob.dt.year - before_bday
    df["AGE"] = age.astype("Int64")
    return df
