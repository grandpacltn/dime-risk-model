# Dime Logistics: Late-Delivery Risk Model

Data Science workstream (Group 2): **Matthew Ogoh**

## Problem
Dime Logistics' on-time delivery fell from **86% (Q1 2026) to 73% (Q3 2026)**. This project finds why, and builds a model that flags shipments at risk of being late **at the moment of pickup**, so hub supervisors can act early.

## Key findings
- The decline is concentrated at **Calgary (HB04)** and **Winnipeg (HB06)**, where staff on shift fell to ~60% of schedule from June and overtime tripled (staffing vs late-rate correlation: **−0.79**).
- **Not** winter weather (winter 14.1% late vs summer 26.6%) and **not** carrier type (contracted and own fleet worsened equally).

## Model results (trained Jan–Jun, tested on unseen Jul–Sep)
| Model | ROC-AUC | Precision (top 20%) | Recall (top 20%) |
|---|---|---|---|
| Naive: hub's past late rate | 0.76 | 0.61 | 0.53 |
| **Logistic regression (selected)** | **0.94** | **0.86** | **0.65** |

| Gradient boosting | 0.91 | 0.82 | 0.62 |

Reviewing the riskiest 20% of shipments each day catches **65% of late deliveries**. Validation: no leakage, stable across Jul–Sep (AUC 0.94–0.95), similar recall across customer segments, driver experience and carriers.

**Estimated uplift:** +3.4 to +8.6 on-time points (73.4% → 77–82%), depending on how many flagged shipments are saved. Reaching 90% also needs staffing restored at Calgary and Winnipeg.

## Project structure
```
dime-risk-model/
├── data/
│   ├── raw/                  # 10 CSV extracts + data dictionary (as at 5 Oct 2026)
│   └── processed/            # shipments_clean.csv, model_dataset.csv, data_quality_log.csv
├── notebooks/
│   ├── 01_data_cleaning.ipynb       # cleaning + target (DIME-26)
│   ├── 02_eda.ipynb                 # early predictors / root cause (DIME-26)
│   ├── 03_features.ipynb            # decision-time features + leakage review (DIME-27)

│   ├── 04_modelling.ipynb           # baseline vs candidate (DIME-27)
│   └── 05_validation_scoring.ipynb  # validation (DIME-28) + risk scores & uplift (DIME-29)
├── models/
│   ├── dime_risk_model.joblib       # saved model
│   └── features.json                # feature list, typical values, risk-band cut-offs
├── outputs/                  # charts and CSVs for the team / Jira
├── dime_features.py          # shared feature code (used by notebooks + API)
├── app.py                    # FastAPI scoring API
└── requirements.txt
```

## Definitions
- **Late** = delivered after **18:00 local time** on the promised delivery date (Delivered shipments only).
- **Decision point** = pickup. Only information known at pickup is used (no delay log, later scans or current-week staffing).
- **Time zones:** source timestamps are hub-local. The API accepts ISO 8601 with a time zone (e.g. UTC `Z`) and converts to the origin hub's local time.


## How to run
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```
1. Run the notebooks **in order (01 → 05)**. Notebook 04 saves the model to `models/`.
2. Start the API:
```bash
uvicorn app:app --reload
```
3. Open **http://127.0.0.1:8000/docs** and try `POST /predict`:
```json
{
  "shipment_id": "SH-0007863",
  "lane_id": "LN011",

  "service_level": "Express",
  "carrier_id": "CR02",
  "promised_transit_days": 3,
  "weight_kg": 4.0,
  "parcel_count": 1,
  "pickup_datetime": "2026-09-01T18:39:00"
}
```
Response:
```json
{
  "shipment_id": "SH-0007863",
  "risk_score": 99.8,
  "risk_band": "High",
  "driver_1": "Route / lane",
  "driver_2": "Destination hub staffing",

  "recommended_action": "Use earliest linehaul departure on the lane; consider routing via nearest primary hub"
}
```

## Limitations
- 9 months of data (Jan–Sep 2026); no full winter season or holiday peak in the test period.
- Weather uses same-day actuals as a proxy for the forecast available at pickup.
- Staffing is weekly and lagged one week; sudden mid-week absences are not captured.
- The intervention "save rate" behind the uplift is an assumption; a pilot must measure it.
- Probabilities are not calibrated, so decisions use risk bands (High = top 10%, Medium = next 10%).
- Proof of concept on supplied extracts, not live scoring.