"""Streamlit server entrypoint that pre-registers custom components at startup.

On multi-container platforms like Vercel, HTTP requests for custom component
assets (e.g. /component/map_component.geosolar_map/index.html) can land on a
container instance that has not executed app.py in a user session yet, which
otherwise returns 404 "Component not found". Pre-registering here ensures every
container instance can serve component assets immediately.
"""

import sys

import map_component
from streamlit.components.lib.local_component_registry import LocalComponentRegistry
from streamlit.web import cli as stcli

_PRELOAD_COMPONENTS = [map_component._geosolar_map_component]

_original_init = LocalComponentRegistry.__init__


def _preloading_init(self) -> None:
    _original_init(self)
    for component in _PRELOAD_COMPONENTS:
        self.register_component(component)


LocalComponentRegistry.__init__ = _preloading_init

if __name__ == "__main__":
    sys.argv = ["streamlit", "run", *sys.argv[1:]]
    raise SystemExit(stcli.main())
