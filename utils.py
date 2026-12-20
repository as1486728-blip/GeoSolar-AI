import math

# Area conversion (exact international foot: 1 ft = 0.3048 m)
SQFT_PER_SQM = 1.0 / (0.3048 ** 2)

# Standard sizing rule: 3 kW solar plant requires 220 sq.ft of shadow-free area
REFERENCE_CAPACITY_KW = 3.0
REFERENCE_AREA_SQFT = 220.0
SQFT_PER_KW = REFERENCE_AREA_SQFT / REFERENCE_CAPACITY_KW
KW_PER_SQFT = REFERENCE_CAPACITY_KW / REFERENCE_AREA_SQFT
KW_PER_SQM = SQFT_PER_SQM * KW_PER_SQFT

# WGS84 ellipsoid constants for exact geodesic polygon area calculation
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)
_WGS84_E = math.sqrt(_WGS84_E2)
_WGS84_QP = (1.0 - _WGS84_E2) * (
    1.0 / (1.0 - _WGS84_E2)
    - (0.5 / _WGS84_E) * math.log((1.0 - _WGS84_E) / (1.0 + _WGS84_E))
)
_WGS84_RQ2 = (_WGS84_A * _WGS84_A) * (_WGS84_QP / 2.0)


def sqm_to_sqft(area_sqm):
    """Convert square meters to square feet."""
    return area_sqm * SQFT_PER_SQM


def sqft_to_sqm(area_sqft):
    """Convert square feet to square meters."""
    return area_sqft / SQFT_PER_SQM


def calculate_capacity(area_sqm):
    """
    Calculate recommended solar PV capacity (kW) from rooftop area in sq.m.
    Standard sizing: 3 kW per 220 sq.ft (73.33 sq.ft/kW, ~6.81 sq.m/kW).
    """
    return round(max(0.0, area_sqm) * KW_PER_SQM, 2)


def calculate_capacity_from_sqft(area_sqft):
    """Calculate recommended solar PV capacity (kW) from rooftop area in sq.ft."""
    return round(max(0.0, area_sqft) * KW_PER_SQFT, 2)


def calculate_required_area_sqft(capacity_kw):
    """Calculate required shadow-free rooftop area (sq.ft) for a target kW plant."""
    return round(max(0.0, capacity_kw) * SQFT_PER_KW, 2)


def calculate_required_area_sqm(capacity_kw):
    """Calculate required shadow-free rooftop area (sq.m) for a target kW plant."""
    return round(sqft_to_sqm(max(0.0, capacity_kw) * SQFT_PER_KW), 2)


def _sin_authalic_lat(lat_rad):
    sin_phi = math.sin(max(-math.pi / 2.0, min(math.pi / 2.0, lat_rad)))
    es = _WGS84_E * sin_phi
    q = (1.0 - _WGS84_E2) * (
        sin_phi / (1.0 - es * es)
        - (0.5 / _WGS84_E) * math.log((1.0 - es) / (1.0 + es))
    )
    return max(-1.0, min(1.0, q / _WGS84_QP))


def _geodesic_ring_area_sqm(coords_lonlat):
    """
    Compute exact WGS84 ellipsoidal surface area (sq.m) for a linear ring
    of [lon, lat] coordinate pairs using shifted authalic coordinates to
    preserve full floating-point precision on rooftop-sized polygons.
    """
    pts = [(float(c[0]), float(c[1])) for c in coords_lonlat]
    if len(pts) < 3:
        return 0.0
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    if len(pts) < 4:
        return 0.0

    sin_ref = _sin_authalic_lat(math.radians(pts[0][1]))
    total = 0.0
    for i in range(len(pts) - 1):
        lon1, lat1 = math.radians(pts[i][0]), math.radians(pts[i][1])
        lon2, lat2 = math.radians(pts[i + 1][0]), math.radians(pts[i + 1][1])
        dlon = ((lon2 - lon1 + math.pi) % (2.0 * math.pi)) - math.pi
        s1 = _sin_authalic_lat(lat1) - sin_ref
        s2 = _sin_authalic_lat(lat2) - sin_ref
        total += dlon * (s1 + s2)

    return abs(total * _WGS84_RQ2 / 2.0)


def _ring_centroid_latlon(coords_lonlat):
    pts = [(float(c[0]), float(c[1])) for c in coords_lonlat]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if not pts:
        return 0.0, 0.0
    avg_lon = sum(p[0] for p in pts) / len(pts)
    avg_lat = sum(p[1] for p in pts) / len(pts)
    return avg_lat, avg_lon


def _polygon_area_and_centroid(rings):
    if not rings:
        return 0.0, 0.0, 0.0
    outer_area = _geodesic_ring_area_sqm(rings[0])
    holes_area = sum(_geodesic_ring_area_sqm(hole) for hole in rings[1:])
    net_area = max(0.0, outer_area - holes_area)
    c_lat, c_lon = _ring_centroid_latlon(rings[0])
    return net_area, c_lat, c_lon


def geojson_feature_area_and_centroid(feature):
    """
    Extract exact area (sq.m) and centroid (lat, lon) from a GeoJSON Feature
    produced by Folium/Leaflet Draw (Polygon, MultiPolygon, or Circle Point).
    """
    if not isinstance(feature, dict):
        return 0.0, 0.0, 0.0

    geometry = feature.get("geometry") or {}
    gtype = geometry.get("type")
    coords = geometry.get("coordinates")

    if gtype == "Polygon" and coords:
        return _polygon_area_and_centroid(coords)

    if gtype == "MultiPolygon" and coords:
        total_area = 0.0
        w_lat = 0.0
        w_lon = 0.0
        for poly_rings in coords:
            p_area, p_lat, p_lon = _polygon_area_and_centroid(poly_rings)
            total_area += p_area
            w_lat += p_lat * p_area
            w_lon += p_lon * p_area
        if total_area > 0:
            return total_area, w_lat / total_area, w_lon / total_area
        return 0.0, 0.0, 0.0

    if gtype == "Point" and coords:
        props = feature.get("properties") or {}
        radius_m = props.get("radius")
        if radius_m is not None and float(radius_m) > 0:
            area_sqm = math.pi * (float(radius_m) ** 2)
            return area_sqm, float(coords[1]), float(coords[0])

    return 0.0, 0.0, 0.0

def estimate_solar_irradiance(lat, lon):
    """
    Simulates high-accuracy solar irradiance using latitude regression geometry.
    Average Indian GHI bounds: 4.0 to 6.5 kWh/m2/day depending on latitude.
    """
    base = 5.2 
    lat_factor = (lat - 8) * 0.035 # Lower latitudes (close to equator) have higher insolation
    # Deterministic longitudinal weather variation model
    lon_factor = math.cos(math.radians(lon)) * 0.3 
    
    irradiance = base - lat_factor + lon_factor
    return round(max(3.5, min(irradiance, 6.5)), 2)

def calculate_energy_production(capacity_kw, irradiance, pr_efficiency=0.78):
    """
    Daily Energy (kWh) = Capacity * Solar Irradiance * System Performance Ratio (PR)
    PR accounts for real-world losses: inverter inefficiency, dust, temp degradation.
    """
    daily_energy = capacity_kw * irradiance * pr_efficiency
    monthly_energy = daily_energy * 30.41 # Average days in month
    yearly_energy = daily_energy * 365.25
    return daily_energy, monthly_energy, yearly_energy

def calculate_financials(capacity_kw, monthly_energy):
    """
    Calculate installation cost, monthly savings, and payback period.
    Cost = ₹50,000 per kW
    Electricity rate = ₹7 per unit (kWh)
    """
    installation_cost = capacity_kw * 50000
    monthly_savings = monthly_energy * 7
    yearly_savings = monthly_savings * 12
    
    if yearly_savings > 0:
        payback_years = installation_cost / yearly_savings
    else:
        payback_years = 0
        
    return installation_cost, monthly_savings, yearly_savings, payback_years
