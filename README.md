# 🌫️ Air Quality & Health Risk Dashboard

**OSHA Compliance & Risk Analytics | Data Science Portfolio**

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange)](https://scikit-learn.org)
[![Plotly Dash](https://img.shields.io/badge/Plotly_Dash-2.x-purple)](https://dash.plotly.com)
[![License](https://img.shields.io/badge/License-Restricted-red)](#license)

## Overview

**OSHA Compliance & Risk Analytics | Data Science Portfolio**

Interactive dashboard analyzing EPA air quality data and predicting
health risk levels across Houston Metropolitan Area ZIP codes.
Applicable to any industry subject to environmental health regulations —
energy, manufacturing, construction, pharmaceuticals, healthcare,
aerospace, and data centers.

![Dashboard Preview](assets/screenshots/dashboard_preview.png)

## Business Questions Answered

- 🗺️ Where are the highest air quality risks? (ZIP code map)
- 🏭 Do industrial zones drive higher health risk?
- 📈 What is the AQI trend over time?
- ☀️ Which season has the worst air quality?
- 🤖 What is the predicted risk for each ZIP code? (ML model)

## KPIs Included

| KPI | Description |
|-----|-------------|
| Avg AQI | EPA Air Quality Index average |
| Avg PM2.5 | Fine particulate matter (ug/m3) |
| High Risk Days | Days exceeding EPA Moderate threshold |
| PM2.5 Exceedances | Days exceeding EPA 24-hour standard |
| Respiratory Cases | Estimated health outcomes |
| Industrial Zone % | Proportion of industrial area records |

## ML Model

| Detail | Value |
|--------|-------|
| Algorithm | Random Forest Classifier |
| Target | Risk Category (Low/Moderate/High/Critical) |
| Accuracy | 96.25% |
| CV Accuracy | 95.98% (+/- 1.55%) |
| Top Feature | Industrial Zone (34.7% importance) |

## Project Structure
```
air_quality_houston/
├── src/
│   ├── schema.py        # Single source of truth — column names
│   ├── load_data.py     # EPA download + synthetic fallback
│   ├── clean_data.py    # Cleaning + health risk score
│   ├── analysis.py      # KPI functions
│   └── ml_model.py      # Random Forest training + ZIP predictions
├── dashboard/
│   └── app.py           # Plotly Dash + Mapbox interactive map
├── data/                # git ignored
├── models/              # git ignored
└── requirements.txt
```

## How to Run
```bash
# 1. Clone
git clone https://github.com/WilliamBaronData/air-quality-houston.git
cd air-quality-houston

# 2. Virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run pipeline
python src/load_data.py
python src/clean_data.py
python src/ml_model.py

# 5. Launch dashboard
python dashboard/app.py
# Open: http://127.0.0.1:8051
```

## Data Sources

- **EPA AQS API** — https://aqs.epa.gov/data/api
- Houston MSA ZIP codes — Harris County and surrounding counties
- Years: 2019–2023

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| Pandas | Data pipeline |
| Scikit-learn | Random Forest ML model |
| Plotly Dash | Interactive dashboard |
| Mapbox | Geographic visualization |
| OpenPyXL | Excel exports |

## License

© 2025 William Baron. All rights reserved.

This project is shared for portfolio and educational purposes only.
Commercial use, redistribution, or claiming authorship is prohibited
without explicit written permission from the author.

---
*Project 2 of 3 — HSE Data Science Portfolio*
*Previous: OSHA Accident Analysis Dashboard*
*Next: Real-time Occupational Health Monitoring System*
