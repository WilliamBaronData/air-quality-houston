"""
schema.py
=========
Single source of truth for Air Quality & Health Risk project.
Defines canonical column names for EPA, health, and ZIP code data.
"""

# Canonical column names
CANONICAL_COLS = {
    # Location
    "zip_code":          "string",
    "county":            "string",
    "city":              "string",
    "latitude":          "float64",
    "longitude":         "float64",
    # Air quality (EPA AQI)
    "date":              "datetime64[ns]",
    "aqi":               "float64",
    "pm25":              "float64",
    "pm10":              "float64",
    "ozone":             "float64",
    "co":                "float64",
    "no2":               "float64",
    "so2":               "float64",
    "main_pollutant":    "string",
    "aqi_category":      "string",
    # Health outcomes
    "respiratory_cases": "Int64",
    "asthma_er_visits":  "Int64",
    "copd_cases":        "Int64",
    "cardiovascular":    "Int64",
    "total_population":  "Int64",
    "age_65_plus_pct":   "float64",
    # Derived
    "year":              "Int64",
    "month":             "Int64",
    "season":            "string",
    "health_risk_score": "float64",
    "risk_category":     "string",
    "industrial_zone":   "bool",
}

# EPA AQI category mapping
AQI_CATEGORIES = {
    (0,   50):  "Good",
    (51,  100): "Moderate",
    (101, 150): "Unhealthy for Sensitive Groups",
    (151, 200): "Unhealthy",
    (201, 300): "Very Unhealthy",
    (301, 500): "Hazardous",
}

# EPA API column mapping → canonical
EPA_MAP = {
    "Date":              "date",
    "AQI":               "aqi",
    "Category":          "aqi_category",
    "Defining Parameter":"main_pollutant",
    "zip":               "zip_code",
    "county":            "county",
    "Latitude":          "latitude",
    "Longitude":         "longitude",
}

# Houston area ZIP codes by industrial zone
HOUSTON_INDUSTRIAL_ZIPS = [
    "77001","77002","77011","77012","77013",
    "77015","77016","77017","77020","77022",
    "77029","77049","77050","77078","77087",
    "77536","77547","77571","77587","77651",
]

# Risk score weights for ML features
FEATURE_WEIGHTS = {
    "aqi":               0.35,
    "pm25":              0.25,
    "ozone":             0.15,
    "industrial_zone":   0.15,
    "age_65_plus_pct":   0.10,
}

# Houston area counties
HOUSTON_COUNTIES = [
    "Harris", "Fort Bend", "Montgomery",
    "Brazoria", "Galveston", "Liberty",
    "Chambers", "Waller",
]
