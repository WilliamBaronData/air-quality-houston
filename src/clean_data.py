"""
clean_data.py
=============
Cleaning pipeline for air quality + health data.
Adds health risk score and ML-ready features.

USAGE:
  python src/clean_data.py
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from schema import CANONICAL_COLS, FEATURE_WEIGHTS, HOUSTON_INDUSTRIAL_ZIPS

PROC_DIR = PROJECT_ROOT / "data" / "processed"


def load_raw(path):
    print(f"  Loading: {path.name} ({path.stat().st_size // 1024} KB)")
    df = pd.read_csv(path, low_memory=False)
    print(f"  {len(df):,} rows x {len(df.columns)} cols")
    return df


def remove_duplicates(df):
    before = len(df)
    df = df.drop_duplicates()
    n = before - len(df)
    if n:
        print(f"  Removed {n:,} duplicates")
    return df


def drop_critical_nulls(df):
    critical = [c for c in ["zip_code","aqi","date"] if c in df.columns]
    before = len(df)
    df = df.dropna(subset=critical)
    n = before - len(df)
    if n:
        print(f"  Dropped {n:,} rows with null critical fields")
    return df


def engineer_dates(df):
    if "date" in df.columns:
        df["date"]  = pd.to_datetime(df["date"], errors="coerce")
        df["year"]  = df["date"].dt.year.astype("Int64")
        df["month"] = df["date"].dt.month.astype("Int64")
        month_to_season = {
            12:"Winter",1:"Winter",2:"Winter",
            3:"Spring",4:"Spring",5:"Spring",
            6:"Summer",7:"Summer",8:"Summer",
            9:"Fall",10:"Fall",11:"Fall",
        }
        df["season"] = df["month"].map(month_to_season)
    return df


def clip_outliers(df):
    """Clip physically impossible values."""
    if "aqi"  in df.columns: df["aqi"]  = df["aqi"].clip(0, 500)
    if "pm25" in df.columns: df["pm25"] = df["pm25"].clip(0, 500)
    if "pm10" in df.columns: df["pm10"] = df["pm10"].clip(0, 600)
    if "ozone"in df.columns: df["ozone"]= df["ozone"].clip(0, 200)
    return df


def add_industrial_flag(df):
    if "zip_code" in df.columns:
        df["industrial_zone"] = df["zip_code"].astype(str).isin(HOUSTON_INDUSTRIAL_ZIPS)
    return df


def calculate_health_risk_score(df):
    """
    Composite Health Risk Score (0-100).

    Components:
      AQI score        35% — normalized EPA AQI
      PM2.5 score      25% — fine particulate (most dangerous)
      Ozone score      15% — ground level ozone
      Industrial zone  15% — proximity to industrial sites
      Elderly pop      10% — vulnerable population %

    Interviewers often ask: why PM2.5 over PM10?
    Answer: PM2.5 penetrates deeper into lungs, crosses
    blood-brain barrier, stronger correlation with mortality.
    """
    aqi_norm  = (df["aqi"].clip(0,300)  / 300  * 100) if "aqi"   in df.columns else 0
    pm25_norm = (df["pm25"].clip(0,150) / 150  * 100) if "pm25"  in df.columns else 0
    oz_norm   = (df["ozone"].clip(0,150)/ 150  * 100) if "ozone" in df.columns else 0
    ind_score = df["industrial_zone"].astype(float) * 100 if "industrial_zone" in df.columns else 0
    age_score = (df["age_65_plus_pct"].clip(0,30) / 30 * 100) if "age_65_plus_pct" in df.columns else 0

    df["health_risk_score"] = (
        aqi_norm  * FEATURE_WEIGHTS["aqi"] +
        pm25_norm * FEATURE_WEIGHTS["pm25"] +
        oz_norm   * FEATURE_WEIGHTS["ozone"] +
        ind_score * FEATURE_WEIGHTS["industrial_zone"] +
        age_score * FEATURE_WEIGHTS["age_65_plus_pct"]
    ).clip(0, 100).round(1)

    df["risk_category"] = pd.cut(
        df["health_risk_score"],
        bins=[0, 25, 50, 75, 100],
        labels=["Low","Moderate","High","Critical"],
        include_lowest=True,
    ).astype(str)

    return df


def add_ml_features(df):
    """Add engineered features for ML model."""
    # AQI rolling average per ZIP (3-month)
    if "aqi" in df.columns and "zip_code" in df.columns:
        df = df.sort_values(["zip_code","date"])
        df["aqi_3mo_avg"] = (
            df.groupby("zip_code")["aqi"]
              .transform(lambda x: x.rolling(3, min_periods=1).mean())
              .round(1)
        )
        df["aqi_trend"] = (
            df.groupby("zip_code")["aqi"]
              .transform(lambda x: x.diff().fillna(0))
              .round(1)
        )

    # PM2.5 to PM10 ratio (industrial indicator)
    if "pm25" in df.columns and "pm10" in df.columns:
        df["pm_ratio"] = (df["pm25"] / df["pm10"].replace(0, np.nan)).round(3)

    # High risk flag
    if "health_risk_score" in df.columns:
        df["high_risk_flag"] = df["health_risk_score"] >= 60

    return df


def validation_report(df):
    print("\n" + "-"*52)
    print("  DATASET VALIDATION REPORT")
    print("-"*52)
    print(f"  Total records      : {len(df):,}")
    if "year" in df.columns:
        print(f"  Years              : {sorted(df['year'].dropna().unique().tolist())}")
    if "zip_code" in df.columns:
        print(f"  ZIP codes          : {df['zip_code'].nunique()}")
    if "aqi" in df.columns:
        print(f"  AQI range          : {df['aqi'].min():.1f} - {df['aqi'].max():.1f}")
        print(f"  AQI mean           : {df['aqi'].mean():.1f}")
    if "pm25" in df.columns:
        print(f"  PM2.5 mean         : {df['pm25'].mean():.2f} ug/m3")
    if "health_risk_score" in df.columns:
        print(f"  Risk score range   : {df['health_risk_score'].min():.1f} - {df['health_risk_score'].max():.1f}")
        dist = df["risk_category"].value_counts().to_dict()
        print(f"  Risk distribution  : {dist}")
    if "industrial_zone" in df.columns:
        n_ind = df["industrial_zone"].sum()
        print(f"  Industrial records : {n_ind:,}")
    print("-"*52 + "\n")


def run_pipeline():
    print("="*58)
    print("  Air Quality Cleaner — Houston MSA")
    print("="*58 + "\n")

    input_path  = PROC_DIR / "air_quality_houston.csv"
    output_path = PROC_DIR / "air_quality_clean.csv"

    if not input_path.exists():
        print("  Input not found. Run first: python src/load_data.py")
        sys.exit(1)

    df = (
        load_raw(input_path)
        .pipe(remove_duplicates)
        .pipe(drop_critical_nulls)
        .pipe(engineer_dates)
        .pipe(clip_outliers)
        .pipe(add_industrial_flag)
        .pipe(calculate_health_risk_score)
        .pipe(add_ml_features)
    )

    df.to_csv(output_path, index=False)
    validation_report(df)
    print(f"  Clean dataset saved -> {output_path.name}\n")
    return df


if __name__ == "__main__":
    run_pipeline()
