import streamlit as st
import pandas as pd
import numpy as np
from io import StringIO

try:
    from sklearn.ensemble import RandomForestRegressor
except ImportError:
    RandomForestRegressor = None

st.set_page_config(
    page_title="Ethiopia Integrated Nitrogen, Cereal-Legume, Soil, & Livestock Dashboard",
    layout="wide"
)

st.title("🇪🇹 Ethiopia Nitrogen & Cereal–Legume Systems Dashboard")
st.caption("Field N balance • Cereal–legume systems • Soil auto-fetch • Profit • Carbon • National table • ML yield (trial data)")

agroecologies = {
    "Highlands (Wheat–Faba Bean)": {"credit_rate": 0.45},
    "Rift Valley (Maize–Cowpea)": {"credit_rate": 0.35},
    "Semi-Arid Lowlands (Sorghum–Groundnut)": {"credit_rate": 0.30},
}

legume_fixation = {
    "Cowpea": 90,
    "Groundnut": 110,
    "Faba Bean": 180,
    "Chickpea": 100,
    "Soybean": 130,
}

cereal_n_demand = {
    "Maize": 23,
    "Wheat": 25,
    "Sorghum": 18,
    "Teff": 20,
}

continuous_systems = [
    "Legume → Cereal (2-year)",
    "Legume → Cereal → Cereal (3-year)",
    "Cereal → Legume → Cereal (3-year)",
]

region_data = [
    {"Region": "Tigray", "Agroecology": "Highlands (Wheat–Faba Bean)", "Lat": 13.5, "Lon": 39.5},
    {"Region": "Afar", "Agroecology": "Semi-Arid Lowlands (Sorghum–Groundnut)", "Lat": 11.8, "Lon": 41.0},
    {"Region": "Amhara", "Agroecology": "Highlands (Wheat–Faba Bean)", "Lat": 11.5, "Lon": 38.5},
    {"Region": "Oromia", "Agroecology": "Rift Valley (Maize–Cowpea)", "Lat": 7.5, "Lon": 39.2},
    {"Region": "Somali", "Agroecology": "Semi-Arid Lowlands (Sorghum–Groundnut)", "Lat": 7.0, "Lon": 44.5},
    {"Region": "Benishangul-Gumuz", "Agroecology": "Highlands (Wheat–Faba Bean)", "Lat": 10.0, "Lon": 35.5},
    {"Region": "SNNPR", "Agroecology": "Rift Valley (Maize–Cowpea)", "Lat": 6.5, "Lon": 37.5},
    {"Region": "Gambela", "Agroecology": "Semi-Arid Lowlands (Sorghum–Groundnut)", "Lat": 8.0, "Lon": 34.5},
    {"Region": "Harari", "Agroecology": "Rift Valley (Maize–Cowpea)", "Lat": 9.3, "Lon": 42.1},
    {"Region": "Dire Dawa", "Agroecology": "Rift Valley (Maize–Cowpea)", "Lat": 9.6, "Lon": 41.9},
    {"Region": "Sidama", "Agroecology": "Rift Valley (Maize–Cowpea)", "Lat": 6.9, "Lon": 38.4},
    {"Region": "Southwest Region", "Agroecology": "Rift Valley (Maize–Cowpea)", "Lat": 6.3, "Lon": 36.5},
]
regions_df_base = pd.DataFrame(region_data)

def soil_auto_fetch(lat, lon):
    if lat > 10 and lon < 38:
        return "Nitisol", 1.8, 1.25
    if lat > 8 and lon >= 38:
        return "Vertisol", 1.2, 1.30
    if lat <= 8 and lon < 38:
        return "Cambisol", 0.9, 1.35
    return "Lixisol", 0.7, 1.30

def climate_30yr(lat, lon):
    if lon < 38:
        rain = 1200 - max(0, lat - 8) * 40
    else:
        rain = 700 - max(0, lat - 8) * 30
    rain = max(400, min(1500, rain))
    tmean = 16 + max(0, 10 - lat) * 0.6
    tmean = max(14, min(28, tmean))
    return rain, tmean

def compute_field_n(agro, previous_legume, legume_yield, residue_removal,
                    manure_applied, soil_mineral_n, next_cereal, target_yield):
    base_fix = legume_fixation.get(previous_legume, 0.0)
    credit_rate = agroecologies[agro]["credit_rate"]
    n_fixed = base_fix * (legume_yield / 1.5) if base_fix > 0 else 0.0
    n_credit = n_fixed * credit_rate
    manure_n = 10.0 if manure_applied else 0.0
    deposition_n = 6.0
    total_available_n = n_credit + manure_n + deposition_n + soil_mineral_n
    cereal_need = cereal_n_demand[next_cereal] * target_yield
    fert_required = max(cereal_need - total_available_n, 0.0)
    n_balance = (total_available_n + fert_required) - cereal_need
    return {
        "n_fixed": n_fixed,
        "n_credit": n_credit,
        "manure_n": manure_n,
        "deposition_n": deposition_n,
        "total_available_n": total_available_n,
        "cereal_need": cereal_need,
        "fert_required": fert_required,
        "n_balance": n_balance,
    }

def compute_soc_stock(soc_pct, bulk_density, depth_cm):
    depth_m = depth_cm / 100.0
    stock_kg = (soc_pct / 100.0) * bulk_density * depth_m * 10000.0
    return stock_kg / 1000.0

def estimate_soc_delta(residue_removal, manure_applied):
    if residue_removal > 70 and not manure_applied:
        return -0.3
    if residue_removal > 70 and manure_applied:
        return -0.1
    if residue_removal > 40:
        return 0.1 if manure_applied else 0.0
    return 0.3 if manure_applied else 0.1

def optimize_profit(available_n_base, grain_price, fert_price, y_max):
    a = 0.03
    best_n = 0.0
    best_profit = -1e9
    best_yield = 0.0
    for n_fert in range(0, 201, 5):
        n_total = available_n_base + n_fert
        y = y_max * (1.0 - np.exp(-a * n_total))
        profit = y * grain_price - n_fert * fert_price
        if profit > best_profit:
            best_profit = profit
            best_n = n_fert
            best_yield = y
    return best_n, best_yield, best_profit

def compute_feed_balance(target_yield, residue_removal, tlu_per_ha):
    hi = 0.5
    grain_kg = target_yield * 1000.0
    biomass_kg = grain_kg / hi
    residue_kg = biomass_kg - grain_kg
    residue_for_feed = residue_kg * (residue_removal / 100.0)
    feed_demand = tlu_per_ha * 6.0 * 150.0
    return residue_for_feed, feed_demand, residue_for_feed - feed_demand

def apply_batch_row(row):
    try:
        res = compute_field_n(
            row["Agroecology"],
            row["Previous_Legume"],
            float(row["Legume_Yield_t_ha"]),
            float(row["Residue_Removal_pct"]),
            bool(row["Manure_Returned"]),
            float(row["Soil_Mineral_N_kg_ha"]),
            row["Next_Cereal"],
            float(row["Target_Yield_t_ha"]),
        )
        return pd.Series({
            "N_fixed_kg_ha": round(res["n_fixed"], 1),
            "N_credit_kg_ha": round(res["n_credit"], 1),
            "Total_available_N_kg_ha": round(res["total_available_n"], 1),
            "Cereal_N_demand_kg_ha": round(res["cereal_need"], 1),
            "Fertilizer_N_required_kg_ha": round(res["fert_required"], 1),
            "N_balance_kg_ha": round(res["n_balance"], 1),
        })
    except Exception:
        return pd.Series({
            "N_fixed_kg_ha": np.nan,
            "N_credit_kg_ha": np.nan,
            "Total_available_N_kg_ha": np.nan,
            "Cereal_N_demand_kg_ha": np.nan,
            "Fertilizer_N_required_kg_ha": np.nan,
            "N_balance_kg_ha": np.nan,
        })

st.sidebar.header("🔧 Scenario Setup")

agro = st.sidebar.selectbox("Agroecology", list(agroecologies.keys()))
previous_legume = st.sidebar.selectbox("Previous legume", list(legume_fixation.keys()))
legume_yield = st.sidebar.slider("Legume yield (t/ha)", 0.5, 4.0, 1.5, 0.1)

residue_removal = st.sidebar.slider("Residue removed for feed (%)", 0, 90, 60, 5)
manure_applied = st.sidebar.checkbox("Manure returned to field?", value=True)

soil_mineral_n = st.sidebar.slider("Soil mineral N at planting (kg/ha)", 5, 80, 20, 5)

next_cereal = st.sidebar.selectbox("Next cereal crop", list(cereal_n_demand.keys()))
target_yield = st.sidebar.slider("Target cereal yield (t/ha)", 1.0, 10.0, 5.0, 0.5)

core_n = compute_field_n(
    agro, previous_legume, legume_yield,
    residue_removal, manure_applied, soil_mineral_n,
    next_cereal, target_yield
)

st.sidebar.markdown("---")
st.sidebar.caption("30-year climate (1990–2020) for ML & summaries")
lat_clim = st.sidebar.number_input("Latitude (°N)", 3.0, 15.0, 9.0)
lon_clim = st.sidebar.number_input("Longitude (°E)", 33.0, 48.0, 39.0)
rain30, tmean30 = climate_30yr(lat_clim, lon_clim)
st.sidebar.write(f"30-yr rainfall: {rain30:.0f} mm/yr")
st.sidebar.write(f"30-yr mean temp: {tmean30:.1f} °C")

tab_field, tab_soil, tab_profit, tab_carbon, tab_national, tab_systems, tab_ml, tab_batch = st.tabs([
    "📍 Field N & Feed",
    "🗺️ Ethiopia Map & Soil/Climate",
    "💰 Profit Optimization",
    "🌍 Carbon & SOC Trend",
    "📊 National N Table",
    "🔁 Cereal–Legume Systems",
    "🤖 ML Yield (Trial Data)",
    "📂 Batch CSV Tool",
])

with tab_field:
    st.subheader("Field-Level Nitrogen Balance")
    c1, c2, c3 = st.columns(3)
    c1.metric("Biological N fixed (kg/ha)", round(core_n["n_fixed"], 1))
    c2.metric("Effective N credit (kg/ha)", round(core_n["n_credit"], 1))
    c3.metric("Total available N (kg/ha)", round(core_n["total_available_n"], 1))

    c4, c5, c6 = st.columns(3)
    c4.metric("Cereal N demand (kg/ha)", round(core_n["cereal_need"], 1))
    c5.metric("Fertilizer N required (kg/ha)", round(core_n["fert_required"], 1))
    c6.metric("System N balance (kg/ha)", round(core_n["n_balance"], 1))

    st.markdown("---")
    st.subheader("Crop–Livestock Feed Balance")
    tlu_per_ha = st.number_input("Livestock density (TLU/ha)", 0.0, 10.0, 1.0, 0.1)
    feed_available, feed_demand, feed_balance = compute_feed_balance(target_yield, residue_removal, tlu_per_ha)
    cf1, cf2, cf3 = st.columns(3)
    cf1.metric("Residue available for feed (kg/ha)", round(feed_available, 0))
    cf2.metric("Livestock feed demand (kg/ha)", round(feed_demand, 0))
    cf3.metric("Feed balance (kg/ha)", round(feed_balance, 0))

with tab_soil:
    st.subheader("Ethiopia Map (Regional Centroids)")
    # Rename columns so Streamlit recognizes them as lat/lon
    df_map = regions_df_base.rename(columns={"Lat": "lat", "Lon": "lon"})
    st.map(df_map[["lat", "lon"]], zoom=5)
    st.caption("Simple point map of Ethiopian regions. For full polygons, join the national N table with shapefiles in GIS.")

    st.markdown("---")
    st.subheader("Soil & 30-year Climate at Selected Coordinate")

    use_auto = st.checkbox("Use GPS-based soil auto-fetch", value=False)
    if use_auto:
        lat = st.number_input("Soil latitude (°N)", 3.0, 15.0, 9.0)
        lon = st.number_input("Soil longitude (°E)", 33.0, 48.0, 39.0)
        soil_type, soc_pct, bulk_density = soil_auto_fetch(lat, lon)
        st.info(f"Auto soil: {soil_type}, SOC ≈ {soc_pct:.1f}%, BD ≈ {bulk_density:.2f} g/cm³")
    else:
        soil_type = st.text_input("Soil type", "Nitisol")
        soc_pct = st.slider("SOC (%)", 0.2, 3.0, 1.5, 0.1)
        bulk_density = st.slider("Bulk density (g/cm³)", 1.1, 1.5, 1.3, 0.01)

    depth_cm = st.slider("SOC depth (cm)", 10, 60, 30, 5)
    soc_stock = compute_soc_stock(soc_pct, bulk_density, depth_cm)
    st.metric(f"SOC stock (0–{depth_cm} cm)", f"{soc_stock:.1f} Mg C/ha")

    st.markdown("**30-year climate summary (1990–2020) at climate coordinate:**")
    st.write(f"Latitude: {lat_clim:.2f} °N, Longitude: {lon_clim:.2f} °E")
    st.write(f"Rainfall ~ {rain30:.0f} mm/yr, Mean temperature ~ {tmean30:.1f} °C")

with tab_profit:
    st.subheader("Profit-Optimized N Rate")
    p1, p2, p3 = st.columns(3)
    grain_price = p1.number_input("Grain price (ETB per t)", 0.0, 50000.0, 12000.0, 500.0)
    fert_price = p2.number_input("Fertilizer N price (ETB per kg N)", 0.0, 200.0, 60.0, 5.0)
    y_max = p3.number_input("Potential yield Ymax (t/ha)", target_yield, 15.0, target_yield + 2.0, 0.5)
    best_n, best_yield, best_profit = optimize_profit(core_n["total_available_n"], grain_price, fert_price, y_max)
    p4, p5, p6 = st.columns(3)
    p4.metric("Optimum fertilizer N (kg/ha)", round(best_n, 1))
    p5.metric("Yield at optimum (t/ha)", round(best_yield, 2))
    p6.metric("Max profit (ETB/ha)", f"{best_profit:,.0f}")

with tab_carbon:
    st.subheader("Carbon Trend under Current Management")
    soc_delta = estimate_soc_delta(residue_removal, manure_applied)
    years = st.slider("Projection period (years)", 1, 30, 10, 1)
    soc_stock_now = compute_soc_stock(soc_pct, bulk_density, depth_cm)
    soc_future = soc_stock_now + soc_delta * years
    cc1, cc2, cc3 = st.columns(3)
    cc1.metric("Current SOC stock (Mg C/ha)", f"{soc_stock_now:.1f}")
    cc2.metric("Annual SOC change (Mg C/ha/yr)", f"{soc_delta:+.2f}")
    cc3.metric(f"SOC after {years} years (Mg C/ha)", f"{soc_future:.1f}")

with tab_national:
    st.subheader("National Fertilizer N Recommendation Table (by Region)")
    regions_df = regions_df_base.copy()
    n_fixed_region_base = legume_fixation[previous_legume] * (legume_yield / 1.5)
    n_credits = []
    fert_ns = []
    for _, row in regions_df.iterrows():
        agro_region = row["Agroecology"]
        credit_rate_region = agroecologies[agro_region]["credit_rate"]
        n_credit_reg = n_fixed_region_base * credit_rate_region
        total_n_reg = n_credit_reg + core_n["manure_n"] + core_n["deposition_n"] + soil_mineral_n
        fert_req_reg = max(core_n["cereal_need"] - total_n_reg, 0.0)
        n_credits.append(round(n_credit_reg, 1))
        fert_ns.append(round(fert_req_reg, 1))
    regions_df["Legume_N_credit_kg_ha"] = n_credits
    regions_df["Fertilizer_N_required_kg_ha"] = fert_ns
    regions_df = regions_df.sort_values("Fertilizer_N_required_kg_ha")
    st.table(regions_df)
    csv_buf = StringIO()
    regions_df.to_csv(csv_buf, index=False)
    st.download_button(
        "💾 Download national N table (CSV)",
        data=csv_buf.getvalue(),
        file_name="ethiopia_national_n_table_v31_ml_climate.csv",
        mime="text/csv"
    )

with tab_systems:
    st.subheader("Continuous Cereal–Legume Cropping Systems (2–3 years)")
    st.markdown("Select a simple pattern and compare N balance across years.")
    system_choice = st.selectbox("Cropping system", continuous_systems)
    if system_choice == "Legume → Cereal (2-year)":
        years_list = [
            {"year": 1, "prev_legume": previous_legume, "next_cereal": next_cereal, "is_legume_year": True},
            {"year": 2, "prev_legume": previous_legume, "next_cereal": next_cereal, "is_legume_year": False},
        ]
    elif system_choice == "Legume → Cereal → Cereal (3-year)":
        years_list = [
            {"year": 1, "prev_legume": previous_legume, "next_cereal": next_cereal, "is_legume_year": True},
            {"year": 2, "prev_legume": previous_legume, "next_cereal": next_cereal, "is_legume_year": False},
            {"year": 3, "prev_legume": None, "next_cereal": next_cereal, "is_legume_year": False},
        ]
    else:
        years_list = [
            {"year": 1, "prev_legume": None, "next_cereal": next_cereal, "is_legume_year": False},
            {"year": 2, "prev_legume": previous_legume, "next_cereal": next_cereal, "is_legume_year": True},
            {"year": 3, "prev_legume": previous_legume, "next_cereal": next_cereal, "is_legume_year": False},
        ]
    rows = []
    for y in years_list:
        if y["prev_legume"] is None:
            res = compute_field_n(
                agro, "Cowpea", 0.0, residue_removal, manure_applied, soil_mineral_n,
                y["next_cereal"], target_yield
            )
            res["n_fixed"] = 0.0
            res["n_credit"] = 0.0
            prev_leg_name = "None"
        else:
            res = compute_field_n(
                agro, y["prev_legume"], legume_yield, residue_removal, manure_applied,
                soil_mineral_n, y["next_cereal"], target_yield
            )
            prev_leg_name = y["prev_legume"]
        rows.append({
            "Year": y["year"],
            "Previous legume": prev_leg_name,
            "Cereal crop": y["next_cereal"],
            "N_fixed_kg_ha": round(res["n_fixed"], 1),
            "N_credit_kg_ha": round(res["n_credit"], 1),
            "Total_available_N_kg_ha": round(res["total_available_n"], 1),
            "Fertilizer_N_required_kg_ha": round(res["fert_required"], 1),
            "N_balance_kg_ha": round(res["n_balance"], 1),
        })
    df_sys = pd.DataFrame(rows)
    st.table(df_sys)
    st.markdown("Average N balance across system: "
                f"**{df_sys['N_balance_kg_ha'].mean():.1f} kg N/ha/year**")

with tab_ml:
    st.subheader("ML Yield Model from Trial Data")
    if RandomForestRegressor is None:
        st.error("scikit-learn is not installed. Please install with `pip install scikit-learn`.")
    else:
        st.markdown(
            "Upload trial data to fit a simple ML yield model. "
            "Example columns: `yield_t_ha`, `N_applied_kg_ha`, `rain_30yr_mm`, `tmean_30yr_C`."
        )
        uploaded_ml = st.file_uploader("Upload CSV with trial data", type=["csv"], key="ml_uploader")
        if uploaded_ml is not None:
            try:
                df_ml = pd.read_csv(uploaded_ml)
                st.write("Detected columns:", list(df_ml.columns))
                target_candidates = [c for c in df_ml.columns if "yield" in c.lower()]
                if len(target_candidates) == 0:
                    st.error("No column with 'yield' in its name was found.")
                else:
                    target_col = st.selectbox("Yield column (target)", target_candidates)
                    feature_cols = st.multiselect(
                        "Feature columns (N, climate, etc.)",
                        [c for c in df_ml.columns if c != target_col],
                        default=[c for c in df_ml.columns if c != target_col]
                    )
                    if st.button("Train ML model"):
                        X = df_ml[feature_cols].values
                        y = df_ml[target_col].values
                        model = RandomForestRegressor(n_estimators=200, random_state=42)
                        model.fit(X, y)
                        st.session_state["ml_model"] = model
                        st.session_state["ml_features"] = feature_cols
                        st.success("ML model trained successfully!")
            except Exception as e:
                st.error(f"Error reading ML CSV: {e}")
        st.markdown("---")
        st.subheader("Predict Yield for Current Scenario")
        if "ml_model" in st.session_state and "ml_features" in st.session_state:
            model = st.session_state["ml_model"]
            fcols = st.session_state["ml_features"]
            st.write("Using features:", fcols)
            feature_values = []
            for col in fcols:
                if "n_applied" in col.lower():
                    n_applied = core_n["fert_required"] + core_n["total_available_n"]
                    feature_values.append(n_applied)
                elif "rain" in col.lower():
                    feature_values.append(rain30)
                elif "tmean" in col.lower() or "temp" in col.lower():
                    feature_values.append(tmean30)
                else:
                    feature_values.append(st.number_input(f"Manual value for {col}", value=0.0))
            X_new = np.array(feature_values).reshape(1, -1)
            y_pred = model.predict(X_new)[0]
            st.metric("Predicted yield (t/ha)", f"{y_pred:.2f}")
        else:
            st.info("Train a model and set features above to enable yield prediction.")

with tab_batch:
    st.subheader("Batch Simulation from CSV")
    st.markdown(
        "Expected columns: `Region`, `Agroecology`, `Previous_Legume`, "
        "`Legume_Yield_t_ha`, `Residue_Removal_pct`, `Manure_Returned`, "
        "`Soil_Mineral_N_kg_ha`, `Next_Cereal`, `Target_Yield_t_ha`."
    )
    uploaded = st.file_uploader("Upload CSV file", type=["csv"], key="batch_uploader")
    if uploaded is not None:
        try:
            df_in = pd.read_csv(uploaded)
            if "Manure_Returned" in df_in.columns:
                df_in["Manure_Returned"] = df_in["Manure_Returned"].apply(
                    lambda x: True if str(x).strip().lower() in ["1", "true", "yes"] else False
                )
            results = df_in.apply(apply_batch_row, axis=1)
            df_out = pd.concat([df_in, results], axis=1)
            st.markdown("### Batch results")
            st.dataframe(df_out, use_container_width=True)
            out_buf = StringIO()
            df_out.to_csv(out_buf, index=False)
            st.download_button(
                "💾 Download batch results (CSV)",
                data=out_buf.getvalue(),
                file_name="ethiopia_n_batch_results_ml_climate.csv",
                mime="text/csv"
            )
        except Exception as e:
            st.error(f"Error processing CSV: {e}")
