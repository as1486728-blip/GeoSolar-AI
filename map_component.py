"""Self-contained Leaflet rooftop area & solar sizing map component."""

import os

import streamlit.components.v1 as components

_COMPONENT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "components", "geosolar_map"
)

_geosolar_map_component = components.declare_component(
    "geosolar_map", path=_COMPONENT_DIR
)


def render_geosolar_map(
    *,
    lat: float,
    lon: float,
    zoom: int = 17,
    location_version: int = 0,
    ref_sqft: float = 220.0,
    heatmap: list | None = None,
    wind_sites: list | None = None,
    key: str = "geosolar_map",
):
    """Render the interactive GeoSolar AI rooftop selector map."""
    return _geosolar_map_component(
        lat=float(lat),
        lon=float(lon),
        zoom=int(zoom),
        location_version=int(location_version),
        ref_sqft=float(ref_sqft),
        heatmap=heatmap or [],
        wind_sites=wind_sites or [],
        default=None,
        key=key,
    )
