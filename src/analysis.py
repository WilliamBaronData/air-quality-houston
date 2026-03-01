"""
analysis.py
===========
Reusable analysis functions for Air Quality & Health Risk dashboard.

USAGE:
  from analysis import load_clean_data, get_kpis
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

PROC_DIR = PROJECT_ROOT / "data" / "processed"

# EPA AQI benchmarks
AQI_BENCHMARK = 100  # Moderate threshold
PM25_STANDARD = 12.0 # EPA annual standard ug/m3
PM25_24H      = 35.0 # EPA 24-hour standard ug/m3


def load_clean_data():
    path = PROC_DIR / "air_quality_clean.csv"
    if not path.exists():
        raise FileNotFoundError(
            "Clean data not found.\n"
            "Run: python src/load_data.py && python src/clean_data.py"
        )
    return pd.read_csv(path, low_memory=False)


def load_zip_predictions():
    path = PROC_DIR / "zip_predictions.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, low_memory=False)


# ── KPIs ──────────────────────────────────────────────────────────────────────

def get_kpis(df):
    """Compute all dashboard KPI cards."""
    avg_aqi        = df["aqi"].mean()                if "aqi"               in df.columns else 0
    max_aqi        = df["aqi"].max()                 if "aqi"               in df.columns else 0
    avg_pm25       = df["pm25"].mean()               if "pm25"              in df.columns else 0
    critical_zips  = int((df["risk_category"] == "Critical").sum()) if "risk_category" in df.columns else 0
    high_risk_days = int(df["aqi"].gt(AQI_BENCHMARK).sum())         if "aqi"           in df.columns else 0
    total_resp     = int(df["respiratory_cases"].sum())              if "respiratory_cases" in df.columns else 0
    industrial_pct = df["industrial_zone"].mean() * 100             if "industrial_zone"   in df.columns else 0
    zip_count      = df["zip_code"].nunique()        if "zip_code"          in df.columns else 0
    year_range     = f"{int(df['year'].min())}–{int(df['year'].max())}" if "year" in df.columns and len(df) else "N/A"
    worst_zip      = (df.groupby("zip_code")["aqi"].mean()
                        .idxmax()                    if "zip_code"          in df.columns else "N/A")
    avg_risk       = df["health_risk_score"].mean()  if "health_risk_score" in df.columns else 0
    exceed_pm25    = int(df["pm25"].gt(PM25_24H).sum()) if "pm25"           in df.columns else 0

    return {
        "avg_aqi":           round(avg_aqi, 1),
        "max_aqi":           round(max_aqi, 1),
        "avg_pm25":          round(avg_pm25, 2),
        "critical_records":  critical_zips,
        "high_risk_days":    high_risk_days,
        "total_resp_cases":  total_resp,
        "industrial_pct":    f"{industrial_pct:.1f}%",
        "zip_count":         zip_count,
        "year_range":        year_range,
        "worst_zip":         worst_zip,
        "avg_risk_score":    round(avg_risk, 1),
        "pm25_exceedances":  exceed_pm25,
    }


# ── Trend analysis ────────────────────────────────────────────────────────────

def get_aqi_trend(df):
    """Monthly AQI trend with rolling average."""
    df = df.copy()
    monthly = (
        df.groupby(["year","month"])
          .agg(avg_aqi=("aqi","mean"), avg_pm25=("pm25","mean"),
               avg_ozone=("ozone","mean"), records=("aqi","count"))
          .reset_index()
    )
    monthly["period"] = (
        monthly["year"].astype(int).astype(str) + "-" +
        monthly["month"].astype(int).astype(str).str.zfill(2)
    )
    monthly = monthly.sort_values("period").reset_index(drop=True)
    monthly["aqi_3mo"] = monthly["avg_aqi"].rolling(3, min_periods=1).mean().round(1)
    return monthly


def get_annual_trend(df):
    """Annual summary for trend charts."""
    return (
        df.groupby("year")
          .agg(avg_aqi=("aqi","mean"), avg_pm25=("pm25","mean"),
               avg_risk=("health_risk_score","mean"),
               critical_count=("risk_category", lambda x: (x=="Critical").sum()),
               resp_cases=("respiratory_cases","sum"),
               high_risk_days=("aqi", lambda x: x.gt(AQI_BENCHMARK).sum()))
          .round(2)
          .reset_index()
          .sort_values("year")
    )


# ── Pollutant analysis ────────────────────────────────────────────────────────

def get_pollutant_summary(df):
    """Summary stats for each pollutant."""
    pollutants = ["aqi","pm25","pm10","ozone","co","no2","so2"]
    available  = [p for p in pollutants if p in df.columns]
    summary = df[available].agg(["mean","max","min","std"]).round(3).T
    summary.columns = ["Mean","Max","Min","Std"]
    return summary.reset_index().rename(columns={"index":"Pollutant"})


def get_seasonal_aqi(df):
    """AQI by season — answers: when is air quality worst?"""
    return (
        df.groupby("season")
          .agg(avg_aqi=("aqi","mean"), avg_pm25=("pm25","mean"),
               avg_risk=("health_risk_score","mean"),
               records=("aqi","count"))
          .round(2)
          .reset_index()
          .sort_values("avg_aqi", ascending=False)
    )


# ── Geographic analysis ───────────────────────────────────────────────────────

def get_zip_risk_summary(df):
    """Risk summary per ZIP code for map visualization."""
    return (
        df.groupby("zip_code")
          .agg(avg_aqi=("aqi","mean"), avg_pm25=("pm25","mean"),
               avg_risk=("health_risk_score","mean"),
               critical_count=("risk_category", lambda x: (x=="Critical").sum()),
               industrial=("industrial_zone","first"),
               latitude=("latitude","mean"),
               longitude=("longitude","mean"),
               resp_cases=("respiratory_cases","sum"),
               records=("aqi","count"))
          .round(2)
          .reset_index()
          .sort_values("avg_risk", ascending=False)
    )


def get_industrial_vs_residential(df):
    """Compare industrial vs residential zones."""
    return (
        df.groupby("industrial_zone")
          .agg(avg_aqi=("aqi","mean"), avg_pm25=("pm25","mean"),
               avg_risk=("health_risk_score","mean"),
               resp_cases=("respiratory_cases","sum"),
               records=("aqi","count"))
          .round(2)
          .reset_index()
    )


# ── Health correlation ────────────────────────────────────────────────────────

def get_health_correlation(df):
    """Correlation between air quality and health outcomes."""
    cols = ["aqi","pm25","ozone","health_risk_score",
            "respiratory_cases","asthma_er_visits","copd_cases","cardiovascular"]
    available = [c for c in cols if c in df.columns]
    return df[available].corr().round(3)


def get_top_risk_zips(df, top_n=15):
    """Top ZIP codes by health risk score."""
    zip_summary = get_zip_risk_summary(df)
    return zip_summary.head(top_n)


if __name__ == "__main__":
    df  = load_clean_data()
    kpi = get_kpis(df)
    print("\n  Air Quality KPIs:")
    for k, v in kpi.items():
        print(f"    {k:<25}: {v}")

    annual = get_annual_trend(df)
    print("\n  Annual AQI Trend:")
    print(annual[["year","avg_aqi","avg_pm25","avg_risk","resp_cases"]].to_string(index=False))
