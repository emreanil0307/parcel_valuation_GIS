"""Smoke test of app/app.py WITHOUT streamlit/folium installed: tiny stubs run every page with the real model.
Run: python tests/test_app_smoke.py   (skipped automatically if the real streamlit is installed)"""
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FORCE = {"page": "home", "lang": "tr"}


class Box:
    """Stands in for st, st.sidebar, columns and tabs: every widget returns a sane default."""
    def __init__(self, state): self.session_state = state
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getattr__(self, name):
        if name in ("markdown", "title", "caption", "info", "warning", "error", "success", "write", "subheader", "dataframe",
                    "bar_chart", "line_chart", "image", "download_button", "progress", "set_page_config", "rerun", "text"):
            return lambda *a, **k: None
        raise AttributeError(name)
    def metric(self, label, value, *a, **k):
        assert label is not None and value is not None
    def expander(self, *a, **k): return Box(self.session_state)
    def spinner(self, *a, **k): return Box(self.session_state)
    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [Box(self.session_state) for _ in range(n)]
    def tabs(self, labels): return [Box(self.session_state) for _ in labels]
    def button(self, *a, **k): return False
    def file_uploader(self, *a, **k): return None
    def checkbox(self, label, value=False, **k): return value
    def radio(self, label, options, index=0, format_func=None, key=None, **k):
        options = list(options)
        if "home" in options: return FORCE["page"]
        if "tr" in options:
            self.session_state["lang"] = FORCE["lang"]
            return FORCE["lang"]
        return options[index]
    def selectbox(self, label, options, index=0, format_func=None, **k):
        options = list(options)
        if format_func: [format_func(o) for o in options[:3]]
        return options[index]
    def multiselect(self, label, options, default=None, format_func=None, **k):
        if format_func: [format_func(o) for o in options]
        return default if default is not None else []
    def slider(self, label, mn, mx, value=None, step=None, **k): return value if value is not None else mn
    def select_slider(self, label, options=None, value=None, **k): return value
    def number_input(self, label, mn=None, mx=None, value=None, step=None, **k): return value
    def text_input(self, label, value="", **k): return value


def make_streamlit():
    state = {}
    st = Box(state)
    st.sidebar = Box(state)

    def cache(*a, **k):
        def deco(f):
            f.clear = lambda: None
            return f
        return deco(a[0]) if a and callable(a[0]) else deco
    cache.clear = lambda: None
    mod = types.ModuleType("streamlit")
    mod.session_state, mod.sidebar, mod.cache_resource, mod.cache_data = state, st.sidebar, cache, cache
    for n in ("set_page_config markdown title caption info warning error success write subheader dataframe bar_chart line_chart image "
              "download_button progress rerun metric expander spinner columns tabs button file_uploader checkbox radio selectbox "
              "multiselect slider select_slider number_input text_input text").split():
        setattr(mod, n, getattr(st, n))
    return mod


def run():
    if importlib.util.find_spec("streamlit") is not None:
        print("real streamlit installed - skipping stub smoke test")
        return
    sys.modules["streamlit"] = make_streamlit()
    for name in ("folium", "folium.raster_layers", "branca", "branca.colormap"):
        sys.modules[name] = MagicMock()
    sf = types.ModuleType("streamlit_folium")
    sf.st_folium = lambda *a, **k: {"last_clicked": {"lat": 39.9667, "lng": 32.5842}}
    sys.modules["streamlit_folium"] = sf
    spec = importlib.util.spec_from_file_location("app_main", ROOT / "app" / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    for lang in ("tr", "en"):
        for page in app.PAGES:
            FORCE.update(page=page, lang=lang)
            app.main()
            print("ok", lang, page)


if __name__ == "__main__":
    run()
