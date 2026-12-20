import sys
import os

# Auto-launch Streamlit if the script is run directly via `python app.py`
if __name__ == "__main__":
    import streamlit.runtime as st_runtime
    import subprocess
    if not st_runtime.exists():
        print("[Krishna GeoSolar AI] Relaunching via Streamlit... please wait.")
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__]))

import streamlit as st
import folium
from streamlit_folium import st_folium
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from folium.plugins import Draw, MiniMap, HeatMap, Fullscreen
import math
import random
import requests
import logging

# Suppress the irritating "missing ScriptRunContext" warning
# that spams the terminal when running in a debugger.
class ScriptRunContextFilter(logging.Filter):
    def filter(self, record):
        return "missing ScriptRunContext" not in record.getMessage()

logging.getLogger("streamlit.runtime.scriptrunner.script_run_context").addFilter(ScriptRunContextFilter())
logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").addFilter(ScriptRunContextFilter())
logging.getLogger("streamlit.elements.lib.image_utils").addFilter(ScriptRunContextFilter())
logging.getLogger("streamlit").addFilter(ScriptRunContextFilter())

from utils import (
    REFERENCE_AREA_SQFT,
    REFERENCE_CAPACITY_KW,
    SQFT_PER_KW,
    calculate_capacity,
    calculate_capacity_from_sqft,
    calculate_energy_production,
    calculate_financials,
    calculate_required_area_sqft,
    estimate_solar_irradiance,
    geojson_feature_area_and_centroid,
    sqft_to_sqm,
    sqm_to_sqft,
)
from ml_model import SolarMLModel

# --- SOLAR MONITORING & WEATHER FUNCTIONALITY ---
def calculate_solar_zenith_angle(lat, lon):
    import datetime
    import math
    now = datetime.datetime.now(datetime.timezone.utc)
    day_of_year = now.timetuple().tm_yday
    gamma = 2 * math.pi / 365 * (day_of_year - 1 + (now.hour / 24))
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma) - 0.014615 * math.cos(2 * gamma) - 0.040849 * math.sin(2 * gamma))
    decl = 0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma) - 0.006758 * math.cos(2 * gamma) + 0.000907 * math.sin(2 * gamma) - 0.002697 * math.cos(3 * gamma) + 0.00148 * math.sin(3 * gamma)
    time_offset = eqtime + 4 * lon
    tst = now.hour * 60 + now.minute + now.second / 60 + time_offset
    ha = (tst / 4) - 180
    lat_rad = math.radians(lat)
    ha_rad = math.radians(ha)
    cos_zenith = math.sin(lat_rad) * math.sin(decl) + math.cos(lat_rad) * math.cos(decl) * math.cos(ha_rad)
    zenith_angle = math.degrees(math.acos(cos_zenith))
    return min(max(zenith_angle, 0), 90)

def get_tilt_recommendation(lat):
    import datetime
    month = datetime.datetime.now().month
    if lat >= 0: # Northern Hemisphere
        season = "Summer" if 4 <= month <= 9 else "Winter"
        opt_tilt = max(0, lat - 15) if season == "Summer" else lat + 15
    else: # Southern Hemisphere
        season = "Summer" if month >= 10 or month <= 3 else "Winter"
        opt_tilt = max(0, abs(lat) - 15) if season == "Summer" else abs(lat) + 15
    return f"Fixed: {abs(lat):.1f}° | Adjustable ({season}): ~{opt_tilt:.1f}°"

@st.cache_data(ttl=300) # Quick TTL for live data
def get_live_solar_data(lat_val, lon_val):
    try:
        url = f"https://api.open-meteo.com/v1/forecast?latitude={lat_val}&longitude={lon_val}&current=temperature_2m,wind_speed_10m,weather_code,shortwave_radiation,diffuse_radiation,direct_normal_irradiance"
        res = requests.get(url, timeout=5)
        if res.status_code == 200:
            current = res.json().get("current", {})
            return {
                "temperature": current.get("temperature_2m"),
                "windspeed": current.get("wind_speed_10m"),
                "weathercode": current.get("weather_code"),
                "ghi": current.get("shortwave_radiation"),
                "dhi": current.get("diffuse_radiation"),
                "dni": current.get("direct_normal_irradiance"),
                "zenith": calculate_solar_zenith_angle(lat_val, lon_val),
                "tilt": get_tilt_recommendation(lat_val)
            }
    except Exception:
        return None
    return None

@st.cache_data(ttl=300)
def get_global_solar_heatmap():
    heat_data = []
    import math
    for lat_pt in range(-70, 71, 3):
        for lon_pt in range(-180, 181, 3):
            zenith = calculate_solar_zenith_angle(lat_pt, lon_pt)
            if zenith < 85: # Sun is up
                # Cosine of zenith approximation for clear sky radiation 
                intensity = math.cos(math.radians(zenith))
                heat_data.append([lat_pt, lon_pt, intensity])
    return heat_data

@st.cache_data(ttl=1800)
def get_global_wind_sites(center_lat, center_lon):
    import random
    import math
    
    # 1. 25 Dynamic organic local points based on current `Search Location`
    # We use a deterministic random seed so the points don't jump around on every single refresh
    r_gen = random.Random(f"{center_lat:.1f},{center_lon:.1f}")
    
    l_coords = []
    for _ in range(25):
        # Generate points within a ~300km radius (approx 0.3 to 3.0 degrees)
        r = r_gen.uniform(0.3, 3.0)
        theta = r_gen.uniform(0, 2 * math.pi)
        p_lat = center_lat + r * math.cos(theta)
        p_lon = center_lon + r * math.sin(theta)
        l_coords.append((round(p_lat, 4), round(p_lon, 4)))
        
    # 2. Key Global & Indian Wind Hubs to ensure world-wide & local representation
    g_coords = [
        # Global
        (54.0, 3.0), (-45.0, -68.0), (35.0, -100.0), (-30.0, 115.0), 
        (40.0, 140.0), (10.0, -75.0), (-20.0, 45.0), (55.0, -120.0), 
        # India (Muppandal, Kutch, Karnataka, Jaisalmer, Offshore Mumbai)
        (8.2, 77.5), (23.5, 68.5), (15.3, 75.6), (26.9, 70.9), (19.0, 72.0) 
    ]
    
    grid_lats = [lat for lat, lon in g_coords]
    grid_lons = [lon for lat, lon in g_coords]
    
    for lat, lon in l_coords:
        grid_lats.append(lat)
        grid_lons.append(lon)
            
    # Process in one chunk (approx 38 points total < 50)
    chunk_size = 50
    sites = []
    
    for i in range(0, len(grid_lats), chunk_size):
        c_lats = grid_lats[i:i+chunk_size]
        c_lons = grid_lons[i:i+chunk_size]
        
        url_current = "https://api.open-meteo.com/v1/forecast"
        params_c = {
            "latitude": ",".join(map(str, c_lats)),
            "longitude": ",".join(map(str, c_lons)),
            "current": "wind_speed_80m,wind_speed_10m"
        }
        
        url_hist = "https://archive-api.open-meteo.com/v1/archive"
        params_h = {
            "latitude": ",".join(map(str, c_lats)),
            "longitude": ",".join(map(str, c_lons)),
            "start_date": "2021-01-01",
            "end_date": "2025-12-31",
            "daily": "wind_speed_10m_max",
            "timezone": "auto"
        }
        
        try:
            # Historical data fetching is intensive, allow up to 40 seconds timeout
            res_c = requests.get(url_current, params=params_c, timeout=20)
            res_h = requests.get(url_hist, params=params_h, timeout=40)
            
            data_c = res_c.json() if res_c.status_code == 200 else []
            data_h = res_h.json() if res_h.status_code == 200 else []
            
            if isinstance(data_c, list) and isinstance(data_h, list):
                for idx in range(len(c_lats)):
                    loc_c = data_c[idx] if idx < len(data_c) else {}
                    loc_h = data_h[idx] if idx < len(data_h) else {}
                    
                    current = loc_c.get("current", {})
                    ws10 = current.get("wind_speed_10m", 0)
                    ws80 = current.get("wind_speed_80m", 0)
                    
                    daily_h = loc_h.get("daily", {})
                    wind_arr = daily_h.get("wind_speed_10m_max", [])
                    wind_arr = [w for w in wind_arr if w is not None]
                    hist_avg = round(sum(wind_arr) / len(wind_arr), 2) if wind_arr else 0
                    
                    # Only map sites with realistic wind potential globally to avoid clutter
                    if ws80 >= 12.0 or hist_avg >= 12.0:
                        sites.append({
                            "lat": c_lats[idx],
                            "lon": c_lons[idx],
                            "ws10": ws10,
                            "ws80": ws80,
                            "hist_avg": hist_avg
                        })
        except Exception:
            continue
    return sites
# Set page config
st.set_page_config(page_title="GeoSolar AI – Intelligent Solar PV Potential & Wind Feasibility Analyzer", page_icon="☀️", layout="wide")

st.title("☀️ GeoSolar AI – Intelligent Solar PV Potential & Wind Feasibility Analyzer")
st.markdown(f"Estimate your roof's exact area and optimal solar plant size (**{REFERENCE_CAPACITY_KW:.0f} kW per {REFERENCE_AREA_SQFT:.0f} sq.ft**, i.e. **{SQFT_PER_KW:.2f} sq.ft/kW**) using satellite mapping, live weather, and ML.")

# Initialize ML Model
@st.cache_resource
def load_ml_model():
    model = SolarMLModel()
    model.load_model()
    return model

ml_model = load_ml_model()

# --- SIDEBAR inputs ---
st.sidebar.header("Input Parameters")

st.sidebar.subheader("🔍 Search Location")
search_query = st.sidebar.text_input("Enter Location", placeholder="e.g. City Center, Gwalior")

st.sidebar.write("📍 **Use Device GPS:**")
try:
    from streamlit_geolocation import streamlit_geolocation
    location = streamlit_geolocation()
    if location and location.get('latitude') is not None and location.get('longitude') is not None:
        gps_lat = location['latitude']
        gps_lon = location['longitude']
        if st.session_state.get('last_gps_lat') != gps_lat or st.session_state.get('last_gps_lon') != gps_lon:
            st.session_state.default_lat = gps_lat
            st.session_state.default_lon = gps_lon
            st.session_state.default_zoom = 18
            st.session_state.last_gps_lat = gps_lat
            st.session_state.last_gps_lon = gps_lon
            st.sidebar.success("📍 GPS Location Applied!")
except ImportError:
    st.sidebar.warning("streamlit-geolocation not installed. Run `pip install streamlit-geolocation`.")
except Exception as e:
    st.sidebar.error("Error fetching GPS location.")

# Initialize session state for default coordinates and zoom
if 'default_lat' not in st.session_state:
    st.session_state.default_lat = 26.2183
if 'default_lon' not in st.session_state:
    st.session_state.default_lon = 78.1828
if 'default_zoom' not in st.session_state:
    st.session_state.default_zoom = 17
if 'last_search_query' not in st.session_state:
    st.session_state.last_search_query = ""
if 'last_search_status' not in st.session_state:
    st.session_state.last_search_status = None

DEFAULT_LAT = st.session_state.default_lat
DEFAULT_LON = st.session_state.default_lon
DEFAULT_AREA_SQFT = REFERENCE_AREA_SQFT
DEFAULT_AREA_SQM = sqft_to_sqm(DEFAULT_AREA_SQFT)

cleaned_query = search_query.strip()
if cleaned_query and cleaned_query != st.session_state.last_search_query:
    try:
        # Use Nominatim by OpenStreetMap only when search input actually changes
        url = f"https://nominatim.openstreetmap.org/search?q={requests.utils.quote(cleaned_query)}&format=json&limit=1"
        res = requests.get(url, headers={"User-Agent": "GeoSolarAI/1.0"}, timeout=5)

        loc_found = False
        if res.status_code == 200:
            data = res.json()
            if data and len(data) > 0:
                result = data[0]
                st.session_state.default_lat = float(result["lat"])
                st.session_state.default_lon = float(result["lon"])
                st.session_state.default_zoom = 18
                DEFAULT_LAT = st.session_state.default_lat
                DEFAULT_LON = st.session_state.default_lon

                address_str = result.get("display_name", cleaned_query)
                st.session_state.last_search_status = ("success", f"📍 Found: {address_str}")
                loc_found = True

        if not loc_found:
            st.session_state.last_search_status = ("warning", "Location not found. Please try a different spelling or nearby landmark.")
        st.session_state.last_search_query = cleaned_query

    except Exception:
        st.session_state.last_search_status = ("error", "Search API is temporarily unavailable.")
elif not cleaned_query:
    st.session_state.last_search_query = ""
    st.session_state.last_search_status = None

if st.session_state.last_search_status:
    lvl, msg = st.session_state.last_search_status
    getattr(st.sidebar, lvl)(msg)

mode = st.sidebar.radio("Select Input Mode", ["Auto (Map)", "Manual"])

lat, lon = DEFAULT_LAT, DEFAULT_LON
area_sqft = DEFAULT_AREA_SQFT
area = DEFAULT_AREA_SQM
area_source = "default"
shape_count = 0

if mode == "Manual":
    st.sidebar.subheader("Location Details")
    lat = st.sidebar.number_input("Latitude", value=DEFAULT_LAT, format="%.4f")
    lon = st.sidebar.number_input("Longitude", value=DEFAULT_LON, format="%.4f")
    area_unit = st.sidebar.radio("Area Unit", ["sq.ft", "sq.m"], horizontal=True)
    if area_unit == "sq.ft":
        area_sqft = st.sidebar.number_input("Rooftop Area (sq.ft)", value=float(DEFAULT_AREA_SQFT), min_value=10.0, step=10.0)
        area = sqft_to_sqm(area_sqft)
    else:
        area = st.sidebar.number_input("Rooftop Area (sq.m)", value=round(DEFAULT_AREA_SQM, 2), min_value=1.0, step=1.0)
        area_sqft = sqm_to_sqft(area)
    area_source = "manual"

else:
    st.sidebar.subheader("Map Selection")
    st.sidebar.markdown(
        f"Trace your roof on the satellite map to calculate exact geodesic area and solar size "
        f"(**{REFERENCE_CAPACITY_KW:.0f} kW = {REFERENCE_AREA_SQFT:.0f} sq.ft**)."
    )

    st.subheader("🗺️ Select Location & Area on Map")
    st.markdown(
        f"**✅ How to mark your Roof / Area:** Search your location → zoom in on your roof → click "
        f"**Polygon ⬟**, **Rectangle ⬛**, or **Circle ⭕** on the left toolbar (you can draw multiple roof sections "
        f"to combine their area). Exact area & plant capacity calculate automatically "
        f"(**{REFERENCE_CAPACITY_KW:.0f} kW per {REFERENCE_AREA_SQFT:.0f} sq.ft**)."
    )

    mopt1, mopt2 = st.columns(2)
    show_solar_heatmap = mopt1.checkbox("☀️ Show Global Solar Heatmap", value=False)
    show_wind_sites = mopt2.checkbox(
        "🌪️ Load Wind Potential Sites (Live + 5-Yr)",
        value=False,
        help="Opt-in so the rooftop map loads instantaneously; fetches Open-Meteo current & 5-year archive wind data when checked."
    )

    # Initialize Folium Map with no duplicate default layer and Satellite Hybrid active by default
    m = folium.Map(
        location=[DEFAULT_LAT, DEFAULT_LON],
        zoom_start=st.session_state.default_zoom,
        tiles=None,
        max_zoom=21,
        control_scale=True,
    )

    # 1. Google Satellite Hybrid Layer (default active for rooftop tracing)
    folium.TileLayer(
        tiles='https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}',
        attr='Google',
        name='Google Satellite Hybrid',
        overlay=False,
        control=True,
        max_native_zoom=20,
        max_zoom=21,
        show=True,
    ).add_to(m)

    # 2. Google Streets Layer
    folium.TileLayer(
        tiles='https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}',
        attr='Google',
        name='Google Streets',
        overlay=False,
        control=True,
        max_native_zoom=20,
        max_zoom=21,
        show=False,
    ).add_to(m)

    # 3. Google Terrain Layer
    folium.TileLayer(
        tiles='https://mt1.google.com/vt/lyrs=p&x={x}&y={y}&z={z}',
        attr='Google',
        name='Google Terrain',
        overlay=False,
        control=True,
        max_native_zoom=20,
        max_zoom=21,
        show=False,
    ).add_to(m)

    # 4. OpenStreetMap
    folium.TileLayer(
        tiles='OpenStreetMap',
        name='OpenStreetMap',
        overlay=False,
        control=True,
        max_native_zoom=19,
        max_zoom=21,
        show=False,
    ).add_to(m)

    # 5. Optional Overlays (lazy-loaded only when toggled on for fast map startup)
    if show_solar_heatmap:
        solar_heatmap = folium.FeatureGroup(name='☀️ Real-Time Solar Heatmap (Global)', show=True)
        heat_data = get_global_solar_heatmap()
        if heat_data:
            HeatMap(
                heat_data, min_opacity=0.1, blur=25, max_zoom=10, radius=30,
                gradient={0.2: 'blue', 0.5: 'lime', 0.8: 'yellow', 1.0: 'red'}
            ).add_to(solar_heatmap)
        m.add_child(solar_heatmap)

    if show_wind_sites:
        wind_sites = folium.FeatureGroup(name='🌪️ Global Wind Potential Sites', show=True)
        with st.spinner("Loading live & 5-year wind site data..."):
            regional_wind_data = get_global_wind_sites(DEFAULT_LAT, DEFAULT_LON)

        if regional_wind_data:
            for site in regional_wind_data:
                ws80 = site['ws80']
                ws10 = site['ws10']
                hist_avg = site.get('hist_avg', 0)

                if ws80 >= 25.0 or hist_avg >= 25.0:
                    color = "darkgreen"
                    status = "Excellent Potential"
                elif ws80 >= 18.0 or hist_avg >= 18.0:
                    color = "green"
                    status = "Good Potential"
                elif ws80 >= 12.0 or hist_avg >= 12.0:
                    color = "orange"
                    status = "Moderate Potential"
                else:
                    color = "gray"
                    status = "Sub-optimal Potential"

                folium.Marker(
                    [site['lat'], site['lon']],
                    icon=folium.Icon(color=color, icon="cloud"),
                    popup=f"<b>Wind Potential: {status}</b><br>5-Yr Hist Avg (10m): {hist_avg} km/h<br>Live 80m Wind: {ws80} km/h<br>Live 10m Wind: {ws10} km/h"
                ).add_to(wind_sites)
        else:
            st.warning("Live wind site data is temporarily unavailable from Open-Meteo.")

        m.add_child(wind_sites)

    # Fullscreen, Layer Control & collapsed MiniMap for uncluttered roof tracing
    Fullscreen(position='topright').add_to(m)
    folium.LayerControl(position='topright').add_to(m)
    minimap = MiniMap(toggle_display=True, position='bottomright', minimized=True)
    m.add_child(minimap)

    # Base location marker
    folium.Marker(
        [DEFAULT_LAT, DEFAULT_LON],
        popup="Searched Location",
        icon=folium.Icon(color="red", icon="info-sign")
    ).add_to(m)

    solar_shape_style = {'color': '#f59e0b', 'fillColor': '#fbbf24', 'fillOpacity': 0.35, 'weight': 2}
    draw = Draw(
        export=True,
        draw_options={
            'polyline': False,
            'polygon': {'allowIntersection': False, 'showArea': True, 'shapeOptions': solar_shape_style},
            'circle': {'showArea': True, 'shapeOptions': solar_shape_style},
            'rectangle': {'showArea': True, 'shapeOptions': solar_shape_style},
            'marker': False,
            'circlemarker': False,
        },
        edit_options={'edit': True, 'remove': True},
    )
    m.add_child(draw)

    # Render map (do not subscribe to bounds/center/zoom to avoid reruns while panning)
    st_data = st_folium(
        m,
        use_container_width=True,
        height=520,
        returned_objects=["last_active_drawing", "all_drawings", "last_clicked"],
        key="solar_map",
    )

    # Exact WGS84 geodesic area calculation across all drawn roof sections
    all_drawings = st_data.get("all_drawings") if st_data else None
    last_drawing = st_data.get("last_active_drawing") if st_data else None
    features_to_measure = []
    if isinstance(all_drawings, list):
        features_to_measure = all_drawings
    elif last_drawing:
        features_to_measure = [last_drawing]

    measured_shapes = []
    for feat in features_to_measure:
        f_area, f_lat, f_lon = geojson_feature_area_and_centroid(feat)
        if f_area > 0:
            measured_shapes.append((f_area, f_lat, f_lon))

    if measured_shapes:
        total_area_sqm = sum(s[0] for s in measured_shapes)
        lat = sum(s[1] * s[0] for s in measured_shapes) / total_area_sqm
        lon = sum(s[2] * s[0] for s in measured_shapes) / total_area_sqm
        area = total_area_sqm
        area_sqft = sqm_to_sqft(area)
        area_source = "drawn"
        shape_count = len(measured_shapes)
    elif st_data and st_data.get("last_clicked"):
        lat = st_data["last_clicked"]["lat"]
        lon = st_data["last_clicked"]["lng"]
        area_sqft = DEFAULT_AREA_SQFT
        area = DEFAULT_AREA_SQM
        area_source = "clicked"

    auto_capacity_kw = calculate_capacity_from_sqft(area_sqft)
    practical_kw = math.floor(auto_capacity_kw) if auto_capacity_kw >= 1.0 else round(math.floor(auto_capacity_kw * 2) / 2, 1)

    if area_source == "drawn":
        sections_note = f" across **{shape_count} selected roof sections**" if shape_count > 1 else ""
        st.success(
            f"✅ Exact Geodesic Area{sections_note}: **{area_sqft:,.2f} sq.ft** ({area:,.2f} sq.m) → "
            f"Recommended Solar Plant: **{auto_capacity_kw:.2f} kW** "
            f"(at {REFERENCE_CAPACITY_KW:.0f} kW / {REFERENCE_AREA_SQFT:.0f} sq.ft)"
        )
    elif area_source == "clicked":
        st.info(
            f"📍 Location pinned at **Lat {lat:.4f}, Lon {lon:.4f}**. Showing reference **{area_sqft:.0f} sq.ft = "
            f"{auto_capacity_kw:.2f} kW** — draw a Polygon, Rectangle, or Circle around your roof for exact area."
        )
    else:
        st.info(
            f"📍 Default site: **Lat {lat:.4f}, Lon {lon:.4f}**. Showing reference **{area_sqft:.0f} sq.ft = "
            f"{auto_capacity_kw:.2f} kW** — trace your roof on the map to auto-calculate exact area & plant size."
        )

    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Selected Area (sq.ft)", f"{area_sqft:,.2f} sq.ft")
    sc2.metric("Selected Area (sq.m)", f"{area:,.2f} sq.m")
    sc3.metric(
        "Max Solar Plant Size",
        f"{auto_capacity_kw:.2f} kW",
        help=f"Exact formula: area (sq.ft) × {REFERENCE_CAPACITY_KW:.0f} / {REFERENCE_AREA_SQFT:.0f} ({SQFT_PER_KW:.2f} sq.ft per kW)"
    )
    sc4.metric(
        "Standard Practical Size",
        f"{practical_kw:.1f} kW" if practical_kw < 1.0 else f"{int(practical_kw)} kW",
        help="Conservative rounded-down standard plant size that fits within the selected area."
    )

st.sidebar.write("---")
st.sidebar.subheader("☀️ Solar System")
st.sidebar.caption(f"Sizing rule: **{REFERENCE_CAPACITY_KW:.0f} kW = {REFERENCE_AREA_SQFT:.0f} sq.ft** ({SQFT_PER_KW:.2f} sq.ft/kW)")
size_choice = st.sidebar.radio("Size By:", ["Rooftop Area", "Custom Capacity (kW)"])

if size_choice == "Custom Capacity (kW)":
    default_cap = round(calculate_capacity_from_sqft(area_sqft), 2) if area_sqft >= 10.0 else REFERENCE_CAPACITY_KW
    capacity_kw = st.sidebar.number_input("System Capacity (kW)", value=float(max(0.1, default_cap)), min_value=0.1, step=0.5)
    area_sqft = calculate_required_area_sqft(capacity_kw)
    area = sqft_to_sqm(area_sqft)
    st.sidebar.caption(f"Required roof area: **{area_sqft:,.2f} sq.ft** ({area:,.2f} sq.m)")
else:
    capacity_kw = calculate_capacity_from_sqft(area_sqft)
    st.sidebar.caption(f"Auto capacity: **{capacity_kw:.2f} kW** from **{area_sqft:,.2f} sq.ft**")

st.sidebar.write("---")
st.sidebar.subheader("💨 Wind Turbine")
rotor_diameter = st.sidebar.number_input("Rotor Diameter (m)", value=10.50, min_value=1.0, step=0.5)

# --- CORE CALCULATIONS ---
irradiance = estimate_solar_irradiance(lat, lon)
daily_energy, monthly_energy, yearly_energy = calculate_energy_production(capacity_kw, irradiance)

# ML Prediction
ml_daily_energy = ml_model.predict_energy(lat, lon, area, irradiance)

# Financials
total_cost, monthly_sav, yearly_sav, payback = calculate_financials(capacity_kw, monthly_energy)



@st.cache_data(ttl=86400)
def get_historical_solar_data(lat_val, lon_val):
    start_date = "2021-01-01"
    end_date = "2025-12-31"
    try:
        url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat_val}&longitude={lon_val}&start_date={start_date}&end_date={end_date}&daily=shortwave_radiation_sum&timezone=auto"
        res = requests.get(url, timeout=10)
        if res.status_code == 200:
            data = res.json()
            if "daily" in data and "shortwave_radiation_sum" in data["daily"]:
                times = data["daily"]["time"]
                radiation = data["daily"]["shortwave_radiation_sum"]
                df = pd.DataFrame({"Date": pd.to_datetime(times), "Radiation_MJ_m2": radiation})
                df = df.dropna()
                df["Irradiance_kWh_m2"] = df["Radiation_MJ_m2"] * 0.277778
                
                df["Year"] = df["Date"].dt.year
                return df.groupby("Year")["Irradiance_kWh_m2"].sum().reset_index()
    except Exception:
        return None
    return None

weather = get_live_solar_data(round(lat, 4), round(lon, 4))
if weather:
    temp = weather.get("temperature", "--")
    wind = weather.get("windspeed", "--")
    wind_ms = float(wind) * 0.27778 if wind != "--" else 0.0
    w_code = weather.get("weathercode", 0)
    w_desc = "Clear" if w_code <= 2 else "Cloudy/Rainy"
    ghi = weather.get("ghi", "--")
    st.info(f"⛅ **Live Weather** — Temp: {temp}°C | Wind: {wind} km/h ({wind_ms:.1f} m/s) | Status: {w_desc} | Irradiance: {ghi} W/m² 🌞", icon="⛅")

tab1, tab2, tab3 = st.tabs(["☀️ Solar Analysis", "💨 Wind Analysis", "⚡ Hybrid System"])

with tab1:
    st.markdown("### ☀️ Solar Energy System")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Solar Capacity", f"{capacity_kw:.2f} kW")
    col2.metric("Irradiance", f"{irradiance:.2f} kWh/m²/day", help="Math assumption")
    col3.metric("Yearly Output", f"{int(yearly_energy)} kWh")
    col4.metric("Capital Cost", f"₹ {total_cost:,.0f}")
    col5.metric("Solar Payback", f"{payback:.1f} yr")

    st.markdown("### Solar Parameter Report")
    ds_params = [
        "Latitude", "Longitude", "Rooftop Area (sq.ft)", "Rooftop Area (sq.m)",
        "Sizing Basis", "System Capacity (kW)", 
        "Solar Irradiance (kWh/m²/day)", "Math Model: Daily Energy (kWh)", 
        "Math Model: Monthly Energy (kWh)", "Math Model: Yearly Energy (kWh)", 
        "AI Prediction: Daily Energy (kWh)", "AI Prediction: Monthly Energy (kWh)", 
        "AI Prediction: Yearly Energy (kWh)", "Total Installation Cost (₹)", 
        "Estimated Monthly Savings (₹)", "Estimated Yearly Savings (₹)", 
        "Estimated Payback Period (Years)"
    ]
    ds_values = [
        f"{lat:.4f}", f"{lon:.4f}", f"{area_sqft:,.2f}", f"{area:,.2f}",
        f"{REFERENCE_CAPACITY_KW:.0f} kW per {REFERENCE_AREA_SQFT:.0f} sq.ft ({SQFT_PER_KW:.2f} sq.ft/kW)",
        f"{capacity_kw:.2f}", 
        f"{irradiance:.2f}", f"{daily_energy:.2f}", f"{monthly_energy:.2f}", 
        f"{yearly_energy:.2f}", f"{ml_daily_energy:.2f}", f"{ml_daily_energy * 30.41:.2f}", 
        f"{ml_daily_energy * 365.25:.2f}", f"{total_cost:,.0f}", f"{monthly_sav:,.2f}", 
        f"{yearly_sav:,.2f}", f"{payback:.2f}"
    ]
    
    if weather:
        ds_params.extend(["Weather: Temperature (°C)", "Weather: Wind Speed (km/h)"])
        ds_values.extend([f"{weather.get('temperature', '--')}", f"{weather.get('windspeed', '--')}"])

    df_sheet = pd.DataFrame({"Parameter": ds_params, "Value": ds_values})
    df_sheet.index = df_sheet.index + 1
    st.table(df_sheet)

    # --- REAL-TIME SOLAR PV MONITORING ---
    if weather:
        st.write("---")
        st.subheader("📡 Real-Time Solar Irradiance & PV Monitoring")
        
        rc1, rc2, rc3 = st.columns(3)
        rc1.metric("Global Horizontal Irradiance (GHI)", f"{weather.get('ghi', 0)} W/m²")
        rc2.metric("Direct Normal Irradiance (DNI)", f"{weather.get('dni', 0)} W/m²")
        rc3.metric("Diffuse Horizontal Irradiance (DHI)", f"{weather.get('dhi', 0)} W/m²")
        
        rc4, rc5, rc6 = st.columns(3)
        rc4.metric("Solar Zenith Angle", f"{weather.get('zenith', 0):.1f}°")
        rc5.metric("Ambient Temperature", f"{weather.get('temperature', 0)} °C")
        rc6.metric("Optimal Panel Tilt", weather.get('tilt', '--'))

    st.write("---")
    st.subheader("📈 Projections & Visualizations")
    vcol1, vcol2 = st.columns(2)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_dist = [monthly_energy / 12 * random.uniform(0.9, 1.1) for _ in range(12)] 
    prod_df = pd.DataFrame({"Month": months, "Energy (kWh)": monthly_dist})
    fig_prod = px.bar(prod_df, x="Month", y="Energy (kWh)", title="Estimated Monthly Energy Output", text_auto='.2f')
    vcol1.plotly_chart(fig_prod, width="stretch")

    years = list(range(1, 11))
    costs = [total_cost] * 10
    savings = [yearly_sav * y for y in years]
    fig_sav = go.Figure()
    fig_sav.add_trace(go.Scatter(x=years, y=costs, mode='lines', name='Installation Cost', line=dict(color='red', dash='dash')))
    fig_sav.add_trace(go.Scatter(x=years, y=savings, mode='lines+markers', name='Cumulative Savings', fill='tonexty', line=dict(color='green')))
    fig_sav.update_layout(title="Payback & Savings Forecast (10 Years)", xaxis_title="Years", yaxis_title="Rupees (₹)")
    vcol2.plotly_chart(fig_sav, width="stretch")

    st.write("---")
    st.subheader("📊 5-Year Historical Solar Generation")
    
    with st.expander("View 5-Year Historical Generation"):
        hist_data = get_historical_solar_data(lat, lon)
        if hist_data is not None and not hist_data.empty:
            htab1, htab2 = st.tabs([f"Custom System ({capacity_kw:.2f} kW)", "Baseline System (1 kW)"])
            hist_data["Actual_Generation_kWh"] = hist_data["Irradiance_kWh_m2"] * capacity_kw
            hist_data["Baseline_1kW_Generation_kWh"] = hist_data["Irradiance_kWh_m2"] * 1.0
            
            with htab1:
                fig_hist1 = px.bar(hist_data, x="Year", y="Actual_Generation_kWh", title=f"Yearly Generation (kWh) for a {capacity_kw:.2f} kW System", text_auto='.0f')
                fig_hist1.update_layout(xaxis_type='category')
                st.plotly_chart(fig_hist1, width="stretch")
            with htab2:
                fig_hist2 = px.bar(hist_data, x="Year", y="Baseline_1kW_Generation_kWh", title="Yearly Generation (kWh) for a 1 kW System", text_auto='.0f')
                fig_hist2.update_layout(xaxis_type='category')
                st.plotly_chart(fig_hist2, width="stretch")

with tab2:
    st.markdown("### 💨 Wind Energy System")
    wind_kmh = 0
    wind_mph = 0
    if weather and weather.get("windspeed", "--") != "--":
        try:
            wind_kmh = float(weather.get("windspeed"))
            wind_mph = wind_kmh / 1.60934
        except ValueError:
            pass

    st.info(f"Wind Condition: **{wind_kmh} km/h** | Suitable for VAWT: **{'Yes' if wind_mph >= 12 else 'Marginal'}**")
    
    if 10.0 <= wind_mph <= 30.0:
        st.success(f"**Ideal Wind Conditions Detected!** Current wind speed is **{wind_mph:.1f} mph**.")
        st.markdown('''
        Your location's wind speed falls perfectly within the optimal range (12 to 25 mph) for a **Vertical Axis Wind Turbine (VAWT)**. 
        ''')
    else:
        st.warning("Wind conditions are either too low for generation or severely extreme.")

with tab3:
    st.markdown("### ⚡ Hybrid Setup Recommendations")
    st.info("Combining Solar and Wind gives a 24/7 autonomous microgrid potential.")

# --- EXPORT REPORT ---
st.sidebar.write("---")
report_text = f"""
Krishna GeoSolar AI – Complete Physical & Financial Datasheet
===================================================
1. LOCATION DETAILS
- Latitude: {lat:.4f}
- Longitude: {lon:.4f}
- Rooftop Area: {area_sqft:,.2f} sq.ft ({area:,.2f} sq.m)
- Sizing Basis: {REFERENCE_CAPACITY_KW:.0f} kW per {REFERENCE_AREA_SQFT:.0f} sq.ft ({SQFT_PER_KW:.2f} sq.ft/kW)
- Solar Irradiance: {irradiance:.2f} kWh/m²/day

2. SYSTEM SPECIFICATIONS
- Optimal Solar Capacity: {capacity_kw:.2f} kW
- Estimated Installation Cost: Rs. {total_cost:,.2f}

3. ENERGY PRODUCTION (Mathematical Model)
- Daily Average: {daily_energy:.2f} kWh
- Monthly Average: {monthly_energy:.2f} kWh
- Yearly Total: {yearly_energy:.2f} kWh

4. ENERGY PRODUCTION (AI/ML Prediction)
- Daily Average: {ml_daily_energy:.2f} kWh
- Monthly Average: {ml_daily_energy * 30:.2f} kWh
- Yearly Total: {ml_daily_energy * 365:.2f} kWh

5. FINANCIAL PROJECTIONS
- Monthly Savings on Bill: Rs. {monthly_sav:,.2f}
- Yearly Savings on Bill: Rs. {yearly_sav:,.2f}
- Estimated Payback Period: {payback:.1f} years
"""

st.sidebar.download_button(
    label="Download Complete Datasheet",
    data=report_text,
    file_name="Krishna_GeoSolar_AI_Datasheet.txt",
    mime="text/plain"
)
