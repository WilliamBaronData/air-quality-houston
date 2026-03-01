"""
ml_model.py
===========
Health Risk Prediction Model using Scikit-learn.

MODEL: Random Forest Classifier
TARGET: risk_category (Low / Moderate / High / Critical)
FEATURES: AQI, PM2.5, PM10, Ozone, industrial_zone, age_65_plus_pct,
          aqi_3mo_avg, aqi_trend, pm_ratio, month, season

USAGE:
  python src/ml_model.py
"""

import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

PROC_DIR   = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Features used for prediction
FEATURES = [
    "aqi", "pm25", "pm10", "ozone", "co", "no2", "so2",
    "industrial_zone", "age_65_plus_pct",
    "aqi_3mo_avg", "aqi_trend", "pm_ratio", "month",
]

TARGET = "risk_category"


def load_clean_data():
    path = PROC_DIR / "air_quality_clean.csv"
    if not path.exists():
        print("  Run first: python src/clean_data.py")
        sys.exit(1)
    return pd.read_csv(path, low_memory=False)


def prepare_features(df):
    """Prepare feature matrix X and target vector y."""
    df = df.copy()

    # Encode industrial_zone as int
    df["industrial_zone"] = df["industrial_zone"].astype(bool).astype(int)

    # Season encoding
    season_map = {"Winter":0, "Spring":1, "Summer":2, "Fall":3}
    if "season" in df.columns:
        df["season_enc"] = df["season"].map(season_map).fillna(0)

    # Select only available features
    available = [f for f in FEATURES if f in df.columns]
    X = df[available].fillna(df[available].median())

    # Encode target
    le = LabelEncoder()
    y  = le.fit_transform(df[TARGET].fillna("Low"))

    return X, y, le, available


def train_model(df):
    """Train Random Forest and save model."""
    print("  Preparing features...")
    X, y, le, features = prepare_features(df)

    print(f"  Features used: {features}")
    print(f"  Training samples: {len(X):,}")
    print(f"  Classes: {list(le.classes_)}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train model
    print("\n  Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc    = (y_pred == y_test).mean()
    print(f"\n  Test Accuracy: {acc:.2%}")

    # Cross validation
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    print(f"  CV Accuracy:   {cv_scores.mean():.2%} (+/- {cv_scores.std():.2%})")

    # Classification report
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Feature importance
    importance = pd.DataFrame({
        "feature":   features,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    print("\n  Feature Importances:")
    print(importance.to_string(index=False))

    # Save model + encoder + features
    joblib.dump({
        "model":    model,
        "encoder":  le,
        "features": features,
        "accuracy": acc,
        "cv_mean":  cv_scores.mean(),
    }, MODELS_DIR / "risk_model.pkl")

    print(f"\n  Model saved -> models/risk_model.pkl")
    return model, le, features, importance


def predict_zip_risk(df):
    """
    Generate risk predictions per ZIP code for dashboard map.
    Aggregates by ZIP and predicts current risk level.
    """
    model_path = MODELS_DIR / "risk_model.pkl"
    if not model_path.exists():
        print("  Model not found. Run train first.")
        return None

    saved   = joblib.load(model_path)
    model   = saved["model"]
    le      = saved["encoder"]
    features= saved["features"]

    # Aggregate to ZIP level (latest year)
    latest_year = df["year"].max()
    df_recent   = df[df["year"] == latest_year].copy()
    df_recent["industrial_zone"] = df_recent["industrial_zone"].astype(bool).astype(int)

    zip_agg = (
        df_recent.groupby("zip_code")
        .agg({f: "mean" for f in features if f in df_recent.columns})
        .reset_index()
    )
    zip_agg = zip_agg.fillna(zip_agg.median(numeric_only=True))

    available = [f for f in features if f in zip_agg.columns]
    X_zip     = zip_agg[available]

    predictions     = model.predict(X_zip)
    probabilities   = model.predict_proba(X_zip)
    confidence      = probabilities.max(axis=1)

    zip_agg["predicted_risk"]       = le.inverse_transform(predictions)
    zip_agg["prediction_confidence"]= confidence.round(3)

    # Add coordinates
    coord_df = df_recent.groupby("zip_code")[["latitude","longitude"]].mean().reset_index()
    zip_agg  = zip_agg.merge(coord_df, on="zip_code", how="left")

    out = PROC_DIR / "zip_predictions.csv"
    zip_agg.to_csv(out, index=False)
    print(f"  ZIP predictions saved -> {out.name}")
    print(f"  {len(zip_agg)} ZIP codes predicted")

    return zip_agg


if __name__ == "__main__":
    print("="*58)
    print("  ML Health Risk Model — Houston MSA")
    print("="*58 + "\n")

    df = load_clean_data()

    print("  STEP 1: Train model")
    model, le, features, importance = train_model(df)

    print("\n  STEP 2: Generate ZIP predictions")
    zip_preds = predict_zip_risk(df)

    print("\n  Pipeline complete!")
