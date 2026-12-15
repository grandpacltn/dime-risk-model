# Dime Logistics: Late-Delivery Risk Model

**Role:** Data Scientist (Consultant)  ·  **Engagement:** 3 weeks  ·  **Stack:** Python, pandas, scikit-learn, FastAPI, AWS Elastic Beanstalk, Amazon CloudFront

## Live demo
**Web app:** https://d14up85yaly3pg.cloudfront.net
**API docs:** https://d14up85yaly3pg.cloudfront.net/docs

Enter a shipment as it is picked up, or load a sample September 2026 shipment, to get its risk score, risk band, top risk drivers and the recommended supervisor action. Deployed on AWS Elastic Beanstalk (Python 3.12, single instance) behind Amazon CloudFront for HTTPS.

## Engagement overview
Dime Logistics, a Canadian intercity courier operating 10 hubs and 40 lanes, saw on-time delivery fall from **86% in Q1 2026 to 73% in Q3 2026**. Existing reporting showed only network-wide averages, so managers could not see which hubs, lanes or handoffs were driving the decline. Leadership suspected winter weather and contracted carriers, but this had not been tested.

I worked as the Data Scientist in a cross-functional consulting team spanning four disciplines:

| Discipline | Responsibility |
|---|---|
| Project Management | Plan, budget, risks, executive presentation |
| Business Analysis | KPI definitions, stakeholder requirements, supervisor workflow |
| Data Analysis | Data preparation, root-cause analysis, Power BI dashboard |
| **Data Science (me)** | **Risk target, predictive model, validation, explained risk scores, uplift estimates, scoring app** |

**Client deliverables:** a performance dashboard, a daily at-risk shipment watchlist, and a costed improvement recommendation for leadership.

## My scope
1. **Define the risk target and test early predictors:** agree what "late" means and test the suspected causes against the data.
2. **Build a baseline and a candidate model:** predict late-delivery risk at the moment of pickup.
3. **Validate the model:** leakage, stability, fairness and explainability.
4. **Deliver explained risk scores and an intervention framework:** scores, reasons and actions for the supervisor watchlist, plus uplift assumptions for the cost-benefit case.
5. **Package the model as a web app and API**, deployed on AWS.

## Key findings
- **The decline was concentrated, not network-wide.** Calgary (12% → 62% late) and Winnipeg (27% → 66% late) drove most of it, while several hubs improved.
- **Staffing was the main driver.** From June, staff on shift at Calgary and Winnipeg fell to ~60% of schedule and overtime roughly tripled. Staffing fill rate vs late rate (hub-month): correlation **−0.79**.
- **The leadership hypotheses did not hold.** Winter was *better* than summer (14.1% vs 26.6% late), and contracted and own-fleet carriers deteriorated by the same amount.

## Approach

### 1. Data preparation and target definition
- Cleaned 10 operational extracts (~9,000 shipments, Jan–Sep 2026): duplicates, mixed date formats, inconsistent categories, impossible records. Every step was logged.
- **Target:** late = delivered after **18:00 local time** on the promised date. Validated by reproducing the client's reported figures (85.9% on time in Q1, 73.4% in Q3).
- **Time zones:** source timestamps carried no offset. Reading them as hub-local reproduces the reported KPIs (a UTC reading does not), consistent with evaluating SLA cutoffs in local time.

### 2. Decision-time features (no leakage)
- 27 features available **at pickup**: lane, hubs, distance, corridor, service level and promise, carrier, shipment size, pickup timing, weather, **previous-week** staffing at both hubs, recent hub volume.
- Excluded with documented reasons: delivery outcome, post-pickup scans, delay log (only exists for late shipments), current-week staffing, and driver/customer attributes (fairness).

### 3. Modelling
Time-based split: **trained on Jan–Jun, tested on unseen Jul–Sep** (the decline period).

| Model | ROC-AUC | Precision (top 20%) | Recall (top 20%) |
|---|---|---|---|
| Naive: hub's historical late rate | 0.76 | 0.61 | 0.53 |
| **Logistic regression (selected)** | **0.94** | **0.86** | **0.65** |
| Gradient boosting (candidate) | 0.91 | 0.82 | 0.62 |

The transparent logistic regression outperformed the more complex candidate and was selected for accuracy and explainability.

### 4. Validation
- **Leakage:** passed. The delay log alone would score AUC 0.93 (86.5% of late shipments appear in it, 0% of on-time), confirming why it was excluded.
- **Stability:** AUC 0.94–0.95 in each test month, while the late rate rose from 21% to 32%.
- **Fairness:** recall of 62–71% across customer segments, account types, driver-experience bands and carrier types.
- **Explainability:** route/lane and service promise drive most of the score, followed by destination and origin hub staffing. Weather contributes almost nothing, consistent with the root-cause analysis.

### 5. Explained risk scores and interventions
- Every shipment receives a **0–100 risk score**, a **risk band** (High = top 10%, Medium = next 10%, Low) and its **top two risk drivers**, mapped to a recommended supervisor action.
- High-band shipments were **93.5% late**, Medium 78.8%, Low 11.7%. Reviewing High + Medium (20% of volume) covers **65% of late deliveries**.

| Risk driver | Recommended action |
|---|---|
| Destination hub staffing | Pre-alert destination hub; schedule first-wave sort |
| Origin hub staffing | Prioritise in sort; request overtime or temporary cover |
| Route / lane | Earliest linehaul departure; consider alternative routing |
| Service promise | Confirm feasibility; reset customer expectation early |
| Carrier | Escalate to carrier; switch to own-fleet capacity |

### 6. Uplift estimate for the cost-benefit case
Uplift = late rate × share of late shipments caught × intervention save rate (save rate assumed; to be measured in a pilot).

| Scenario (top 20% reviewed) | Save rate | On-time uplift | On-time after |
|---|---|---|---|
| Conservative | 20% | +3.4 pts | ~77% |
| Central | 35% | +6.0 pts | ~79% |
| Optimistic | 50% | +8.6 pts | ~82% |

**Recommendation:** the watchlist limits day-to-day impact, but reaching the 90% target requires **restoring staffing at Calgary and Winnipeg**. The two should be pursued together, with a pilot to measure the true save rate.

## Web app and scoring API
The model is served by a **FastAPI** application with a web interface for supervisors and a JSON API for operational systems. Timestamps can be sent in ISO 8601 with a time zone (e.g. UTC) and are converted to the origin hub's local time.

| Endpoint | Purpose |
|---|---|
| `GET /` | Web app: check a shipment's delivery risk |
| `POST /predict` | Score one shipment |
| `POST /predict_batch` | Score several shipments |
| `GET /health` | Service and model status |
| `GET /docs` | Interactive API documentation |

**Example request: `POST /predict`**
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
**Response**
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

## Repository structure
```
dime-risk-model/
├── data/
│   ├── raw/                  # operational extracts + data dictionary
│   └── processed/            # cleaned shipments, model dataset, data-quality log
├── notebooks/
│   ├── 01_data_cleaning.ipynb       # cleaning + target definition
│   ├── 02_eda.ipynb                 # root-cause / early predictors
│   ├── 03_features.ipynb            # decision-time features + leakage review
│   ├── 04_modelling.ipynb           # baseline vs candidate
│   └── 05_validation_scoring.ipynb  # validation, risk scores, interventions, uplift
├── models/                   # saved model + feature metadata and risk-band cut-offs
├── outputs/                  # charts and result tables
├── static/index.html         # web interface
├── dime_features.py          # shared feature engineering (notebooks + app)
├── app.py                    # FastAPI application
├── Procfile                  # start command for AWS Elastic Beanstalk
└── requirements.txt
```

## Run locally
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
uvicorn app:app --reload
```
Open http://127.0.0.1:8000. To reproduce the analysis, run the notebooks in order (01 → 05); notebook 04 saves the model to `models/`.

## Deployment
Deployed to **AWS Elastic Beanstalk** (Python 3.12 platform, single instance) from a source bundle of this repository:
```bash
git archive --format=zip -o dime-deploy.zip HEAD
```
The `Procfile` starts the app with `uvicorn app:app --host 0.0.0.0 --port 8000`. Package versions are pinned in `requirements.txt` to match the environment the model was trained in.

Served over **HTTPS through an Amazon CloudFront distribution** in front of the Elastic Beanstalk environment (HTTP-only origin, caching disabled, all HTTP methods forwarded so the scoring endpoints work).

## Limitations
- Nine months of data; no holiday peak or full winter season in the test period.
- Same-day weather actuals used as a proxy for the forecast available at pickup.
- Staffing is weekly and lagged one week; sudden mid-week absences are not captured.
- The intervention save rate is an assumption pending a pilot.
- Probabilities are uncalibrated; decisions use risk bands rather than raw probabilities.
- Proof of concept on supplied extracts; not integrated with live operational systems.

## Author
**Matthew Ogoh**, Data Scientist