"""Shared feature code for the Dime late-delivery risk model.
Used by notebooks 03-05 and app.py. Every feature is known at the DECISION POINT: pickup."""
from pathlib import Path
import numpy as np
import pandas as pd

CAT = ["Service_Level", "Origin_Hub_ID", "Destination_Hub_ID", "Carrier_ID", "Carrier_Type", "Corridor",
       "Typical_Linehaul_Mode", "pickup_dow"]
NUM = ["Promised_Transit_Days", "promise_minus_std", "Distance_km", "Weight_kg", "Parcel_Count", "pickup_hour",
       "orig_snow_cm", "orig_wind_kph", "orig_temp_c", "orig_severe", "dest_snow_cm", "dest_wind_kph", "dest_temp_c",
       "dest_severe", "orig_fill_prev_wk", "orig_overtime_prev_wk", "dest_fill_prev_wk", "dest_overtime_prev_wk",
       "orig_pickups_prev7d"]
FEATURES = CAT + NUM

# Groups of features, used to explain a risk score in plain English
GROUPS = {
    "Origin hub staffing": ["orig_fill_prev_wk", "orig_overtime_prev_wk"],
    "Destination hub staffing": ["dest_fill_prev_wk", "dest_overtime_prev_wk"],
    "Weather": ["orig_snow_cm", "orig_wind_kph", "orig_temp_c", "orig_severe",
                "dest_snow_cm", "dest_wind_kph", "dest_temp_c", "dest_severe"],
    "Route / lane": ["Origin_Hub_ID", "Destination_Hub_ID", "Corridor", "Distance_km", "Typical_Linehaul_Mode"],
    "Carrier": ["Carrier_ID", "Carrier_Type"],
    "Service promise": ["Service_Level", "Promised_Transit_Days", "promise_minus_std"],
    "Hub volume": ["orig_pickups_prev7d"],
    "Shipment & timing": ["Weight_kg", "Parcel_Count", "pickup_hour", "pickup_dow"],
}

# Intervention framework: which supervisor action suits which risk driver
ACTIONS = {
    "Origin hub staffing": "Prioritise in origin sort queue; request overtime / temp cover at origin hub",
    "Destination hub staffing": "Pre-alert destination hub; schedule first-wave sort & out-for-delivery",
    "Weather": "Check forecast; book earlier linehaul departure; notify customer proactively",
    "Route / lane": "Use earliest linehaul departure on the lane; consider routing via nearest primary hub",
    "Carrier": "Escalate to carrier account manager; move to own-fleet capacity if available",
    "Service promise": "Confirm promise is achievable; if not, set expectation with customer now",
    "Hub volume": "Smooth load: move to earlier sort wave or overflow hub",
    "Shipment & timing": "Late-day pickup: flag for next first-wave departure",
    "None notable": "Monitor only",
}


def parse_dt(series):
    """Dates come as 2026-01-13 10:03:00 or 16/05/2026 11:05. Handle both."""
    series = pd.Series(series)
    out = pd.to_datetime(series, format="ISO8601", errors="coerce")
    uk = out.isna() & series.notna()
    if uk.any():
        out[uk] = pd.to_datetime(series[uk], dayfirst=True, format="mixed", errors="coerce")
    return out


def clean_code(series):
    """' hb01' -> 'HB01'"""
    return pd.Series(series).astype("string").str.strip().str.upper()


def load_reference(raw_dir):
    """Load the reference tables needed to build features."""
    raw = Path(raw_dir)
    lanes = pd.read_csv(raw / "Lane_Master.csv")
    carriers = pd.read_csv(raw / "Carrier_Master.csv")

    weather = pd.read_csv(raw / "Weather_Daily.csv")
    weather["Hub_ID"] = clean_code(weather["Hub_ID"])
    weather["Weather_Date"] = parse_dt(weather["Weather_Date"])
    weather = weather.drop_duplicates(["Hub_ID", "Weather_Date"])

    staffing = pd.read_csv(raw / "Hub_Staffing_Weekly.csv")
    staffing["Hub_ID"] = clean_code(staffing["Hub_ID"])
    staffing["Week_Start"] = parse_dt(staffing["Week_Start"])
    staffing["staff_fill_rate"] = staffing["Actual_Avg_Headcount"] / staffing["Scheduled_Headcount"]

    pickups = pd.read_csv(raw / "Shipments.csv", usecols=["Shipment_ID", "Origin_Hub_ID", "Pickup_DateTime"])
    pickups = pickups.drop_duplicates("Shipment_ID")
    pickups["Origin_Hub_ID"] = clean_code(pickups["Origin_Hub_ID"])
    pickups["pickup_date"] = parse_dt(pickups["Pickup_DateTime"]).dt.normalize()
    return {"lanes": lanes, "carriers": carriers, "weather": weather, "staffing": staffing, "pickups": pickups}


def build_features(ship, ref):
    """Add all decision-time features. `ship` needs: Lane_ID, Service_Level, Carrier_ID,
    Promised_Transit_Days, Weight_kg, Parcel_Count, pickup_dt."""
    df = ship.copy()
    df["Lane_ID"] = clean_code(df["Lane_ID"])
    df["Carrier_ID"] = clean_code(df["Carrier_ID"])
    df["Service_Level"] = df["Service_Level"].astype("string").str.strip().str.title()
    df["pickup_dt"] = pd.to_datetime(df["pickup_dt"])
    df["pickup_date"] = df["pickup_dt"].dt.normalize()
    df["week_start"] = df["pickup_date"] - pd.to_timedelta(df["pickup_date"].dt.weekday, unit="D")

    # Lane and carrier details
    lane_cols = ["Lane_ID", "Origin_Hub_ID", "Destination_Hub_ID", "Distance_km", "Corridor",
                 "Typical_Linehaul_Mode", "Standard_Promised_Days"]
    df = df.drop(columns=[c for c in ["Origin_Hub_ID", "Destination_Hub_ID"] if c in df.columns])
    df = df.merge(ref["lanes"][lane_cols], on="Lane_ID", how="left")
    df = df.merge(ref["carriers"][["Carrier_ID", "Carrier_Type"]], on="Carrier_ID", how="left")
    df["promise_minus_std"] = df["Promised_Transit_Days"] - df["Standard_Promised_Days"]

    # Weather on the pickup day at origin and destination
    w = ref["weather"]
    for side, hub_col in [("orig", "Origin_Hub_ID"), ("dest", "Destination_Hub_ID")]:
        df = df.merge(w.rename(columns={"Hub_ID": hub_col, "Weather_Date": "pickup_date",
                                        "Snowfall_cm": f"{side}_snow_cm", "Max_Wind_kph": f"{side}_wind_kph",
                                        "Avg_Temp_C": f"{side}_temp_c", "Severe_Weather_Flag": f"{side}_severe"}),
                      on=[hub_col, "pickup_date"], how="left")

    # Staffing from the PREVIOUS week (this week's figures aren't final until the week ends)
    st = ref["staffing"][["Hub_ID", "Week_Start", "staff_fill_rate", "Overtime_Hours"]].copy()
    st["week_start"] = st["Week_Start"] + pd.Timedelta(days=7)
    st = st.drop(columns="Week_Start")
    for side, hub_col in [("orig", "Origin_Hub_ID"), ("dest", "Destination_Hub_ID")]:
        df = df.merge(st.rename(columns={"Hub_ID": hub_col, "staff_fill_rate": f"{side}_fill_prev_wk",
                                         "Overtime_Hours": f"{side}_overtime_prev_wk"}),
                      on=[hub_col, "week_start"], how="left")

    # Pickups at the origin hub in the 7 days BEFORE the pickup day
    vol = ref["pickups"].groupby(["Origin_Hub_ID", "pickup_date"]).size().rename("n").reset_index()
    parts = []
    for hub, g in vol.groupby("Origin_Hub_ID"):
        s = g.set_index("pickup_date")["n"].asfreq("D", fill_value=0)
        idx = pd.date_range(s.index.min(), max(s.index.max(), df["pickup_date"].max()) + pd.Timedelta(days=1))
        s = s.reindex(idx, fill_value=0)
        prev7 = s.rolling(7, min_periods=1).sum().shift(1).fillna(0)
        parts.append(pd.DataFrame({"Origin_Hub_ID": hub, "pickup_date": prev7.index, "orig_pickups_prev7d": prev7.values}))
    df = df.merge(pd.concat(parts), on=["Origin_Hub_ID", "pickup_date"], how="left")

    df["pickup_hour"] = df["pickup_dt"].dt.hour
    df["pickup_dow"] = df["pickup_dt"].dt.day_name().str[:3]
    return df


def explain(model, X, typical):
    """Risk score + how much each feature group adds to it (swap group for typical values, see how far risk falls)."""
    p0 = model.predict_proba(X[FEATURES])[:, 1]
    contrib = pd.DataFrame(index=X.index)
    for gname, cols in GROUPS.items():
        Xn = X[FEATURES].copy()
        for c in cols:
            Xn[c] = typical[c]
        contrib[gname] = p0 - model.predict_proba(Xn)[:, 1]
    return p0, contrib


def top_drivers(contrib, k=2, min_effect=0.01):
    return contrib.apply(lambda r: [g for g in r.sort_values(ascending=False).index[:k] if r[g] > min_effect], axis=1)


def risk_band(p, cuts):
    return np.select([p >= cuts["high"], p >= cuts["medium"]], ["High", "Medium"], "Low")