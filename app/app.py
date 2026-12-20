"""Streamlit web GIS: land parcel valuation decision-support system (CPE419).
Run locally:  streamlit run app/app.py
All processing (features, prediction, retraining, maps) runs on this backend - no external APIs.
The online basemap is optional (sidebar checkbox); the system works without it."""
import io
import json
import sys
from html import escape
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import altair as alt
import branca.colormap as bcm
import folium
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from folium.raster_layers import ImageOverlay
from streamlit_folium import st_folium

import config
from src import build_dataset, geo, listing_prep, registry, retrain, valuation, validation
from src.features import IMAR_CLASSES
from src.layers import LAYER_KINDS, add_points_to_layer, layers_signature, load_layers

st.set_page_config(page_title="Land Parcel Valuation", page_icon="🗺️", layout="wide")
W, S, E, N = config.BBOX
CLASS_COLOR = {"Underpriced": "green", "Fair": "blue", "Overpriced": "red"}

# ------------------------------------------------------------------------ language (TR default / EN)
TR = {
    "Group": "Grup", "Supervisor": "Danışman", "Navigation": "Gezinme", "Page": "Sayfa",
    "Home": "Ana sayfa", "Map & click prediction": "Harita ve tıkla-tahmin", "Fair-price check": "Fiyat uygunluk kontrolü",
    "Listing search": "İlan arama", "Filter & visualise": "Filtrele ve görselleştir", "Scenarios": "Senaryolar",
    "Price index map": "Fiyat endeksi haritası", "Upload & update model": "Veri yükle ve modeli güncelle",
    "Data readiness": "Veri hazırlık kontrolü", "Downloads & about": "İndirmeler ve hakkında",
    "Underpriced": "Ucuz", "Fair": "Makul", "Overpriced": "Pahalı",
    "Fair band (±)": "Makul fiyat bandı (±)", "Show online basemap (optional)": "Çevrimiçi altlık haritayı göster (isteğe bağlı)",
    "Reference parcel (used for maps & clicks)": "Referans parsel (harita ve tıklamalar için)",
    "İmar durumu": "İmar durumu", "Area (m²)": "Alan (m²)", "Emsal (KAKS)": "Emsal (KAKS)", "Gabari (m)": "Gabari (m)",
    "Hisseli tapu": "Hisseli tapu", "Kimden: Sahibinden": "Kimden: Sahibinden",
    "Model": "Model", "Listings": "İlanlar", "Median asking": "Medyan istenen fiyat", "block-CV R²": "blok-CV R²",
    "block-CV RMSE (TL/m²)": "blok-CV RMSE (TL/m²)", "Asking": "İstenen",
    config.DISCLAIMER: "Bu sonuçlar yalnızca yol göstericidir; lisanslı bir değerleme uzmanının resmi ekspertizi DEĞİLDİR.",
    "DEMO MODE: the data shown here is SYNTHETIC (artificial). Replace it with real listings, GEE rasters and OSM layers before using any number.":
        "DEMO MODU: gösterilen veri SENTETİKTİR (yapay). Herhangi bir sayıyı kullanmadan önce gerçek ilanlar, GEE rasterları ve OSM katmanlarıyla değiştirin.",
    "Map: click anywhere or pick a listing": "Harita: bir yere tıklayın ya da ilan seçin",
    "Show predicted-value surface (reference parcel, 100 m)": "Tahmin yüzeyini göster (referans parsel, 100 m)",
    "Predicted value": "Tahmin edilen değer", "Estimated price for": "Tahmini fiyat",
    "Price index (area median = 100)": "Fiyat endeksi (bölge medyanı = 100)", "Clicked": "Tıklanan nokta",
    "Nearest listings": "En yakın ilanlar", "Feature values at this location": "Bu konumdaki özellik değerleri",
    "The clicked point is outside the study area.": "Tıklanan nokta çalışma alanının dışında.",
    "Click on the map to get a prediction.": "Tahmin için haritaya tıklayın.",
    "…or select a listing": "…ya da bir ilan seçin", "Model:": "Model:", "Asking:": "İstenen:",
    "Input": "Giriş", "Select a listing": "İlan seç", "Enter manually": "Elle gir",
    "Latitude": "Enlem", "Longitude": "Boylam", "Tapu durumu": "Tapu durumu",
    "Asking price (TL)": "İstenen fiyat (TL)", "Difference": "Fark", "Model estimate": "Model tahmini",
    "Search listings by budget, area and İmar": "Bütçe, alan ve imara göre ilan ara", "Max budget (TL)": "En yüksek bütçe (TL)",
    "Show top N best-value": "En avantajlı ilk N ilanı göster", "Filter and visualise listings and predictions": "İlanları ve tahminleri filtrele ve görselleştir",
    "Value class": "Değer sınıfı", "Asking unit price (TL/m²)": "İstenen birim fiyat (TL/m²)",
    "Overlay prediction surface (reference parcel)": "Tahmin yüzeyini üstüne ekle (referans parsel)",
    "Scenario": "Senaryo", "Add a transit (metro) station": "Toplu taşıma (metro) durağı ekle", "Add a park": "Park ekle",
    "Change emsal of the reference parcel": "Referans parselin emsalini değiştir", "New emsal": "Yeni emsal",
    "Mean change": "Ortalama değişim", "Max change": "En büyük değişim", "Cells changing > ±1 %": "Değişimi > ±%1 olan hücreler",
    "Change in predicted value (%)": "Tahmin edilen değerdeki değişim (%)",
    "Land price index map (study-area median = 100)": "Arsa fiyat endeksi haritası (çalışma alanı medyanı = 100)",
    "Grid cell size (m)": "Izgara hücre boyutu (m)", "⬇️ Download grid (CSV)": "⬇️ Izgarayı indir (CSV)",
    "Upload new data and update the model": "Yeni veri yükle ve modeli güncelle",
    "⬇️ Download listing template (CSV)": "⬇️ İlan şablonunu indir (CSV)",
    "New listings (labels)": "Yeni ilanlar (etiketler)", "New feature layer (points)": "Yeni özellik katmanı (noktalar)",
    "🔁 Retrain model with this data": "🔁 Modeli bu veriyle yeniden eğit", "Re-tune hyper-parameters (slower)": "Hiperparametreleri yeniden ayarla (daha yavaş)",
    "Result of the last update": "Son güncellemenin sonucu", "Before": "Önce", "After": "Sonra",
    "Downloads": "İndirmeler", "Model versions": "Model sürümleri", "About": "Hakkında",
    "Overview": "Genel bakış", "Value classes": "Değer sınıfları", "Listings by zoning": "İmara göre ilanlar",
    "Asking unit price distribution (TL/m²)": "İstenen birim fiyat dağılımı (TL/m²)",
    "Data source": "Veri kaynağı", "Collection progress": "Toplama ilerlemesi", "How to use this system": "Bu sistem nasıl kullanılır",
    "Upload your collected listing CSV to check it. Nothing is stored.": "Topladığınız ilan CSV'sini yükleyip kontrol edin. Hiçbir şey saklanmaz.",
    "Raw rows": "Ham satır", "Usable": "Kullanılabilir", "With coordinates": "Koordinatlı", "Ready for the model": "Modele hazır",
    "Seller names / phone numbers were removed from this table - the assignment forbids recording them.":
        "Satıcı adı / telefon bu tablodan çıkarıldı - ödev bunların kaydını yasaklıyor.",
    "Excluded / problematic rows": "Dışlanan / sorunlu satırlar", "Listings by neighbourhood": "Mahalleye göre ilanlar",
    "⬇️ Download cleaned CSV": "⬇️ Temizlenmiş CSV'yi indir", "Listing dates": "İlan tarihleri",
    "Listings per month": "Aylara göre ilan", "Cleaned file ready. Fill latitude/longitude, save as data/raw/listings.csv and run: python scripts/run_all.py --partial":
        "Temizlenmiş dosya hazır. latitude/longitude doldurun, data/raw/listings.csv olarak kaydedin ve çalıştırın: python scripts/run_all.py --partial",
    "Legend": "Gösterge", "Listing": "İlan", "Predicted TL/m²": "Tahmin TL/m²",
    "Listings map": "İlan haritası", "Collected listings": "Toplanan ilan", "Study area": "Çalışma alanı",
    "Count": "Adet", "Land Parcel Valuation": "Arsa Değerleme Sistemi",
    "Note: remote-sensing (GEE) and OSM accessibility layers are provisional; the model will be refreshed when the real layers are added.":
        "Not: Uydu (GEE) ve OSM erişilebilirlik katmanları geçicidir; gerçek katmanlar eklendiğinde model güncellenecektir.",
    "collected": "toplanan", "uploaded": "yüklenen", "synthetic": "sentetik",
}


def _(s):
    return TR.get(s, s) if st.session_state.get("lang", "tr") == "tr" else s


PAGES = ["home", "map", "fair", "search", "filter", "scen", "index", "upload", "prep", "down"]
PAGE_NAMES = {"home": "Home", "map": "Map & click prediction", "fair": "Fair-price check", "search": "Listing search",
              "filter": "Filter & visualise", "scen": "Scenarios", "index": "Price index map",
              "upload": "Upload & update model", "prep": "Data readiness", "down": "Downloads & about"}
PAGE_ICONS = {"home": "🏠", "map": "🗺️", "fair": "⚖️", "search": "🔎", "filter": "🎛️",
              "scen": "🧪", "index": "📊", "upload": "⬆️", "prep": "✅", "down": "📥"}
CSS = """<style>
.block-container{padding-top:1rem;padding-bottom:1.5rem;max-width:1440px}
.hero{background:linear-gradient(120deg,#0B2545 0%,#13315C 55%,#1D4ED8 100%);color:#fff;padding:16px 22px;border-radius:14px;margin-bottom:10px;box-shadow:0 6px 18px rgba(11,37,69,0.15)}
.hero-top{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
.hero h2{margin:0 0 6px 0;color:#fff;font-size:1.3rem;font-weight:700;letter-spacing:-0.01em}
.hero p{margin:0;font-size:.84rem;opacity:.9;line-height:1.5}
.hero-badge{background:rgba(255,255,255,0.14);border:1px solid rgba(255,255,255,0.3);padding:4px 11px;border-radius:999px;font-size:.78rem;font-weight:600;white-space:nowrap}
.disclaimer-bar{background:#F1F5F9;border-left:3px solid #64748B;color:#334155;padding:7px 12px;border-radius:6px;font-size:.8rem;margin-bottom:12px}
.demo-bar{background:#FEF2F2;border:1px solid #FECACA;color:#991B1B;padding:8px 13px;border-radius:8px;font-size:.83rem;margin-bottom:12px;font-weight:500}
.page-title{display:flex;align-items:center;gap:12px;margin:4px 0 14px 0}
.pt-icon{font-size:1.3rem;background:#EEF2FF;border-radius:10px;min-width:42px;height:42px;display:flex;align-items:center;justify-content:center}
.page-title h3{margin:0;padding:0;font-size:1.18rem;font-weight:700;color:#0F172A}
.page-title p{margin:2px 0 0 0;color:#64748B;font-size:.84rem}
div[data-testid="stMetric"]{background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:12px 15px;box-shadow:0 1px 3px rgba(15,23,42,0.05)}
div[data-testid="stMetricLabel"]{font-size:.78rem;color:#64748B;font-weight:600}
div[data-testid="stMetricValue"]{font-size:1.4rem;color:#0F172A;font-weight:700}
div[data-testid="stVerticalBlockBorderWrapper"]{background:#FFFFFF;border-radius:12px}
section[data-testid="stSidebar"]{border-right:1px solid #E2E8F0}
.side-brand{padding:4px 2px 10px 2px;margin-bottom:6px;border-bottom:1px solid #E2E8F0}
.side-brand .sb-title{font-size:1.05rem;font-weight:700;color:#0F172A}
.side-brand .sb-sub{font-size:.78rem;color:#64748B;margin-top:2px}
.sidebar-card{background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:10px 12px;font-size:.8rem;line-height:1.55;margin-top:8px}
.app-footer{margin-top:30px;padding-top:12px;border-top:1px solid #E2E8F0;color:#64748B;font-size:.76rem;text-align:center;line-height:1.6}
</style>"""
CLASS_HEX = {"Underpriced": "#16a34a", "Fair": "#2563eb", "Overpriced": "#dc2626"}


# ------------------------------------------------------------------------ resources
def signature():
    p = config.PROCESSED_DIR / "value_points.csv"
    return (layers_signature(), registry.registry_signature(), p.stat().st_mtime if p.exists() else 0)


@st.cache_resource(show_spinner="Loading backend layers ...")
def get_layers(sig):
    return load_layers()


@st.cache_resource(show_spinner="Loading model ...")
def get_bundle(sig):
    return registry.load_version()


@st.cache_data(show_spinner=False)
def get_listings(sig, _bundle, _layers, band):
    vp = build_dataset.load_value_points()
    if "mahalle" not in vp:
        vp["mahalle"] = ""
    vp["mahalle"] = vp["mahalle"].fillna("")
    p = config.PROCESSED_DIR / "listing_predictions.csv"
    pred = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["point_id", "pred_oof_tl_m2"])
    vp = vp.merge(pred, on="point_id", how="left")
    miss = vp.pred_oof_tl_m2.isna()
    if miss.any():
        f = _layers.compute_features(vp.longitude[miss], vp.latitude[miss], vp.area_m2[miss], vp.imar[miss],
                                     vp.emsal[miss], vp.gabari[miss], vp.tapu[miss], vp.kimden[miss])
        vp.loc[miss, "pred_oof_tl_m2"] = valuation.predict_features(_bundle, f)
    vp["pred_total_tl"] = vp.pred_oof_tl_m2 * vp.area_m2
    vp["class"], vp["diff"] = valuation.fair_label(vp.unit_tl_m2.values, vp.pred_oof_tl_m2.values, band)
    return vp


@st.cache_data(show_spinner="Predicting on the grid ...")
def grid_pred(cell_m, profile_items, extra, sig, _bundle, _layers):
    lay = _layers
    for name, lo, la in extra:
        lay = lay.with_extra_points(name, [(lo, la)])
    pred, _lon, _lat = valuation.predict_grid(_bundle, lay, dict(profile_items), cell_m)
    return pred


def clear_caches():
    st.cache_data.clear()
    st.cache_resource.clear()


def collection_status():
    p = config.PROCESSED_DIR / "collection_status.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ------------------------------------------------------------------------ helpers
def header(layers, vp=None):
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        f'<div class="hero"><div class="hero-top"><h2>{escape(config.PROJECT_TITLE)}</h2>'
        f'<span class="hero-badge">📍 {escape(config.STUDY_AREA_NAME)}</span></div>'
        f'<p>{escape(config.COURSE)} &nbsp;|&nbsp; '
        f'{_("Group")}: {escape(" · ".join(config.GROUP_MEMBERS))} &nbsp;|&nbsp; '
        f'{_("Supervisor")}: {escape(config.SUPERVISOR)}</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="disclaimer-bar">ℹ️ {escape(_(config.DISCLAIMER))}</div>', unsafe_allow_html=True)
    # the red demo bar is only shown while the LISTINGS themselves are synthetic demo data
    if vp is not None and "source" in vp and (vp["source"] == "synthetic").any():
        demo_txt = _("DEMO MODE: the data shown here is SYNTHETIC (artificial). Replace it with real listings, "
                     "GEE rasters and OSM layers before using any number.")
        st.markdown(f'<div class="demo-bar">⚠️ {escape(demo_txt)}</div>', unsafe_allow_html=True)


def base_map(show_tiles, center=None, zoom=11):
    c = center or config.CENTER_LATLON
    m = folium.Map(location=list(c), zoom_start=zoom, tiles="OpenStreetMap" if show_tiles else None, control_scale=True)
    if show_tiles:
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery",
            name="Uydu (Esri)",
            show=False,
        ).add_to(m)
    return m


def add_overlay(m, arr, vmin, vmax, cmap="RdYlGn_r", caption="", name="Prediction"):
    rgba = valuation.grid_to_rgba(arr, vmin, vmax, cmap)
    ImageOverlay(image=rgba, bounds=[[S, W], [N, E]], opacity=1, name=name).add_to(m)
    cm = matplotlib.colormaps[cmap]
    cols = [matplotlib.colors.to_hex(cm(i)) for i in np.linspace(0, 1, 7)]
    bcm.LinearColormap(cols, vmin=float(vmin), vmax=float(vmax), caption=caption).add_to(m)


def add_legend(m):
    html = ('<div style="position:fixed;bottom:28px;left:12px;z-index:9999;background:rgba(255,255,255,0.96);padding:8px 12px;'
            'border:1px solid #cbd5e1;border-radius:8px;font-size:12px;box-shadow:0 2px 8px rgba(15,23,42,0.12);'
            'line-height:1.5"><b>' + _("Legend") + '</b><br>'
            f'<span style="color:#16a34a">●</span> {_("Underpriced")}<br><span style="color:#2563eb">●</span> {_("Fair")}<br>'
            f'<span style="color:#dc2626">●</span> {_("Overpriced")}</div>')
    m.get_root().html.add_child(folium.Element(html))


def popup_html(r):
    return (f"<b>#{int(r.point_id)}</b> {escape(str(r.mahalle))}<br>{escape(str(r.imar))} · {r.area_m2:,.0f} m²<br>"
            f"{_('Asking')}: {r.price_tl:,.0f} TL ({r.unit_tl_m2:,.0f} TL/m²)<br>{_('Model')}: {r.pred_oof_tl_m2:,.0f} TL/m²<br>"
            f"<b>{_(r['class'])}</b> ({r['diff']:+.0%})")


def add_listings(m, df, limit=1500):
    fg = folium.FeatureGroup(name=_("Listings"))
    for _i, r in df.head(limit).iterrows():
        folium.CircleMarker([r.latitude, r.longitude], radius=5, color=CLASS_COLOR.get(r["class"], "gray"), fill=True,
                            fill_opacity=0.85, tooltip=f"#{int(r.point_id)} {r.imar} {r.area_m2:,.0f} m² ({_(r['class'])})",
                            popup=folium.Popup(popup_html(r), max_width=260)).add_to(fg)
    fg.add_to(m)
    add_legend(m)
    folium.LayerControl(collapsed=True).add_to(m)


def profile_sidebar(vp):
    d = valuation.default_profile(vp)
    with st.sidebar.expander(_("Reference parcel (used for maps & clicks)"), expanded=False):
        imar = st.selectbox(_("İmar durumu"), IMAR_CLASSES, index=IMAR_CLASSES.index(d["imar"]))
        area = st.number_input(_("Area (m²)"), 50.0, 200000.0, float(round(d["area_m2"])), 50.0)
        emsal = st.number_input(_("Emsal (KAKS)"), 0.0, 6.0, float(d["emsal"]), 0.05)
        gabari = st.number_input(_("Gabari (m)"), 0.0, 60.0, float(d["gabari"]), 0.5)
        hisse = st.checkbox(_("Hisseli tapu"), False)
        owner = st.checkbox(_("Kimden: Sahibinden"), True)
    return {"area_m2": area, "imar": imar, "emsal": emsal, "gabari": gabari,
            "tapu": "Hisseli Tapu" if hisse else config.TAPU_DEFAULT,
            "kimden": "Sahibinden" if owner else "Emlak Ofisinden"}


def fmt(v):
    return f"{v:,.0f}"


def page_title(key, text, sub=None):
    sub_html = f"<p>{escape(sub)}</p>" if sub else ""
    st.markdown(f'<div class="page-title"><span class="pt-icon">{PAGE_ICONS[key]}</span>'
                f'<div><h3>{escape(text)}</h3>{sub_html}</div></div>', unsafe_allow_html=True)


def class_chart(vp):
    order = list(CLASS_HEX)
    cnt = vp["class"].value_counts().reindex(order).fillna(0).astype(int).rename_axis("cls").reset_index(name="n")
    cnt["label"] = cnt["cls"].map(_)
    return alt.Chart(cnt).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
        x=alt.X("label:N", sort=[_(o) for o in order], title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("n:Q", title=None),
        color=alt.Color("cls:N", scale=alt.Scale(domain=order, range=list(CLASS_HEX.values())), legend=None),
        tooltip=[alt.Tooltip("label:N", title=""), alt.Tooltip("n:Q", title=_("Count"))],
    ).properties(height=190)


def count_chart(series, color="#2563eb", height=190):
    df = series.rename_axis("k").reset_index(name="n")
    return alt.Chart(df).mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color=color).encode(
        y=alt.Y("k:N", sort="-x", title=None), x=alt.X("n:Q", title=None),
        tooltip=[alt.Tooltip("k:N", title=""), alt.Tooltip("n:Q", title=_("Count"))],
    ).properties(height=height)


def hist_chart(values, height=210):
    df = pd.DataFrame({"v": values})
    return alt.Chart(df).mark_bar(color="#1D4ED8", opacity=0.85).encode(
        x=alt.X("v:Q", bin=alt.Bin(maxbins=25), title="TL/m²"), y=alt.Y("count():Q", title=None),
        tooltip=[alt.Tooltip("count():Q", title=_("Count"))],
    ).properties(height=height)


def clicked(out):
    if out and out.get("last_clicked"):
        st.session_state["click"] = (out["last_clicked"]["lat"], out["last_clicked"]["lng"])
    return st.session_state.get("click")


def listing_label(r):
    return f"#{int(r.point_id)} · {r.mahalle or '-'} · {r.imar} · {r.area_m2:,.0f} m²"


# ------------------------------------------------------------------------ pages
def page_home(c):
    meta = c.bundle["meta"]
    page_title("home", _("Overview"), f"{config.STUDY_AREA_NAME} · {len(c.vp)} {_('Listings').lower()}")
    k = st.columns(5)
    k[0].metric(_("Listings"), f"{len(c.vp)}")
    k[1].metric(_("Model"), f"{meta['model_name'].split(' (')[0]} {meta['version']}")
    k[2].metric(_("block-CV R²"), f"{meta['cv_r2']:.2f}")
    k[3].metric(_("block-CV RMSE (TL/m²)"), fmt(meta["cv_rmse"]))
    k[4].metric(_("Median asking"), f"{fmt(c.vp.unit_tl_m2.median())} TL/m²")
    st.write("")
    left, right = st.columns([3, 2], gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("**" + _("Listings map") + "**")
            m = base_map(c.tiles, zoom=10)
            add_listings(m, c.vp)
            st_folium(m, height=440, use_container_width=True, returned_objects=[], key="map_home")
    with right:
        with st.container(border=True):
            st.markdown("**" + _("Value classes") + "**")
            st.altair_chart(class_chart(c.vp), use_container_width=True)
        with st.container(border=True):
            st.markdown("**" + _("Listings by zoning") + "**")
            st.altair_chart(count_chart(c.vp.imar.value_counts(), height=150), use_container_width=True)
    a, b = st.columns([3, 2], gap="medium")
    with a:
        with st.container(border=True):
            st.markdown("**" + _("Asking unit price distribution (TL/m²)") + "**")
            st.altair_chart(hist_chart(c.vp.unit_tl_m2.clip(upper=c.vp.unit_tl_m2.quantile(0.99))), use_container_width=True)
    with b:
        with st.container(border=True):
            st.markdown("**" + _("Data source") + "**")
            src = " · ".join(f"{_(str(k_))}: **{v}**" for k_, v in c.vp.source.value_counts().items())
            st.markdown(f"{_('Study area')}: **{config.STUDY_AREA_NAME}**  \n{_('Listings')}: {src}")
            stt = collection_status()
            if stt:
                st.markdown("**" + _("Collection progress") + "**")
                st.progress(min(1.0, stt["n_ready"] / stt["target"]))
                st.caption(f"{_('Ready for the model')}: {stt['n_ready']} / {stt['target']} · {_('Usable')}: {stt['n_usable']} · "
                           f"{_('Raw rows')}: {stt['n_raw']} · {stt.get('date_min', '')} → {stt.get('date_max', '')}")
            if c.layers.meta.get("synthetic"):
                st.caption("ℹ️ " + _("Note: remote-sensing (GEE) and OSM accessibility layers are provisional; the model will be "
                                     "refreshed when the real layers are added."))
            else:
                st.caption("✅ " + ("Gerçek veri: 301 Sincan ilanı · OpenStreetMap · GEE (Sentinel-2, SRTM, VIIRS, WorldCover, Dynamic World)"
                                    if st.session_state.get("lang", "tr") == "tr"
                                    else "Real data: 301 Sincan listings · OpenStreetMap · GEE (Sentinel-2, SRTM, VIIRS, WorldCover, Dynamic World)"))
    with st.expander(_("How to use this system")):
        st.markdown("\n".join(f"- **{_(PAGE_NAMES[p])}**" for p in PAGES[1:]))


def page_map(c):
    page_title("map", _("Map & click prediction"), _("Map: click anywhere or pick a listing"))
    c1, c2 = st.columns([3, 2])
    show_pred = c1.checkbox(_("Show predicted-value surface (reference parcel, 100 m)"), True)
    m = base_map(c.tiles)
    if show_pred:
        arr = grid_pred(100, tuple(sorted(c.profile.items())), (), c.sig, c.bundle, c.layers)
        add_overlay(m, arr, np.nanpercentile(arr, 2), np.nanpercentile(arr, 98), caption=_("Predicted TL/m²"))
    add_listings(m, c.vp)
    clk = st.session_state.get("click")
    if clk:
        folium.Marker(list(clk), icon=folium.Icon(color="black", icon="info-sign")).add_to(m)
    with c1:
        out = st_folium(m, height=580, use_container_width=True, returned_objects=["last_clicked"], key="map_main")
    clk = clicked(out)
    with c2:
        if clk and W <= clk[1] <= E and S <= clk[0] <= N:
            r = valuation.predict_point(c.bundle, c.layers, clk[0], clk[1], c.profile)
            st.metric(_("Predicted value"), f"{fmt(r['pred_tl_m2'])} TL/m²")
            st.metric(f"{_('Estimated price for')} {c.profile['area_m2']:,.0f} m²", f"{fmt(r['pred_tl_m2'] * c.profile['area_m2'])} TL")
            med = np.nanmedian(grid_pred(100, tuple(sorted(c.profile.items())), (), c.sig, c.bundle, c.layers))
            st.metric(_("Price index (area median = 100)"), f"{r['pred_tl_m2'] / med * 100:.0f}")
            st.caption(f"{_('Clicked')}: {clk[0]:.5f}, {clk[1]:.5f}")
            near = c.vp.assign(dist_m=geo.haversine_m(clk[0], clk[1], c.vp.latitude, c.vp.longitude)).sort_values("dist_m").head(5)
            st.markdown("**" + _("Nearest listings") + "**")
            st.dataframe(near[["point_id", "mahalle", "imar", "area_m2", "unit_tl_m2", "pred_oof_tl_m2", "class", "dist_m"]].round(0),
                         hide_index=True, width="stretch")
            with st.expander(_("Feature values at this location")):
                st.dataframe(r["features"].rename("value").to_frame().round(3))
        elif clk:
            st.warning(_("The clicked point is outside the study area."))
        else:
            st.write(_("Click on the map to get a prediction."))
        st.markdown("---")
        lab = {int(r.point_id): listing_label(r) for r in c.vp.itertuples()}
        pid = st.selectbox(_("…or select a listing"), list(lab), format_func=lambda i: lab[i])
        row = c.vp.set_index("point_id").loc[pid]
        st.write(f"**{_('Asking:')}** {fmt(row.price_tl)} TL ({fmt(row.unit_tl_m2)} TL/m²)  \n"
                 f"**{_('Model:')}** {fmt(row.pred_oof_tl_m2)} TL/m² → **{_(row['class'])}** ({row['diff']:+.0%})  \n"
                 f"İmar {row.imar} · emsal {row.emsal} · gabari {row.gabari} · {row.tapu} · {row.kimden} · {row.listing_date}")


def page_fair(c):
    page_title("fair", _("Fair-price check"))
    mode = st.radio(_("Input"), ["list", "manual"], format_func=lambda k: _("Select a listing") if k == "list" else _("Enter manually"),
                    horizontal=True)
    if mode == "list":
        lab = {int(r.point_id): listing_label(r) for r in c.vp.itertuples()}
        pid = st.selectbox(_("Listing"), list(lab), format_func=lambda i: lab[i])
        r = c.vp.set_index("point_id").loc[pid]
        lat, lon, area, imar, emsal, gabari = r.latitude, r.longitude, r.area_m2, r.imar, r.emsal, r.gabari
        tapu, kimden, ask = r.tapu, r.kimden, r.price_tl
    else:
        clk = st.session_state.get("click", config.CENTER_LATLON)
        a, b, cc = st.columns(3)
        lat = a.number_input(_("Latitude"), S, N, float(clk[0]), 0.0005, format="%.5f")
        lon = b.number_input(_("Longitude"), W, E, float(clk[1]), 0.0005, format="%.5f")
        area = cc.number_input(_("Area (m²)"), 50.0, 200000.0, float(c.profile["area_m2"]), 50.0)
        d, e, f = st.columns(3)
        imar = d.selectbox(_("İmar durumu"), IMAR_CLASSES, IMAR_CLASSES.index(c.profile["imar"]))
        emsal = e.number_input(_("Emsal (KAKS)"), 0.0, 6.0, float(c.profile["emsal"]), 0.05)
        gabari = f.number_input(_("Gabari (m)"), 0.0, 60.0, float(c.profile["gabari"]), 0.5)
        tapu = st.selectbox(_("Tapu durumu"), [config.TAPU_DEFAULT, "Hisseli Tapu"])
        kimden = c.profile["kimden"]
        ask = st.number_input(_("Asking price (TL)"), 1000.0, 5e9, float(area * 3000), 10000.0)
    p = {"area_m2": area, "imar": imar, "emsal": emsal, "gabari": gabari, "tapu": tapu, "kimden": kimden}
    r = valuation.predict_point(c.bundle, c.layers, lat, lon, p)
    pred_unit, ask_unit = r["pred_tl_m2"], ask / area
    label, diff = valuation.fair_label(ask_unit, pred_unit, c.band)
    m1, m2, m3 = st.columns(3)
    m1.metric(_("Asking"), f"{fmt(ask_unit)} TL/m²")
    m2.metric(_("Model estimate"), f"{fmt(pred_unit)} TL/m²")
    m3.metric(_("Difference"), f"{diff:+.1%}")
    msg = (f"**{_(label)}** - {abs(diff):.0%} {'altında' if diff < 0 else 'üstünde'} " if st.session_state.get("lang", "tr") == "tr"
           else f"**{label}** - asking price is {abs(diff):.0%} {'below' if diff < 0 else 'above'} the model estimate ")
    msg += (f"(±{c.band:.0%}). ~ {fmt(pred_unit * area)} TL ({fmt(pred_unit * area * (1 - c.band))} – {fmt(pred_unit * area * (1 + c.band))} TL)")
    {"Underpriced": st.success, "Fair": st.info, "Overpriced": st.error}[label](msg)
    st.bar_chart(pd.DataFrame({"TL/m²": [ask_unit, pred_unit]}, index=[_("Asking"), _("Model estimate")]))
    m = base_map(c.tiles, (lat, lon), 14)
    folium.Marker([lat, lon]).add_to(m)
    st_folium(m, height=300, use_container_width=True, returned_objects=[], key="map_fair")


def page_search(c):
    vp = c.vp
    page_title("search", _("Listing search"), _("Search listings by budget, area and İmar"))
    a, b, cc = st.columns(3)
    budget = a.number_input(_("Max budget (TL)"), 0.0, 5e9, float(vp.price_tl.quantile(0.75)), 100000.0)
    amin, amax = b.slider(_("Area (m²)"), 50, int(vp.area_m2.max()), (200, int(vp.area_m2.quantile(0.9))))
    imars = cc.multiselect(_("İmar durumu"), IMAR_CLASSES, default=[i for i in IMAR_CLASSES if i != "Tarla"])
    top = st.slider(_("Show top N best-value"), 3, 50, 10)
    sub = vp[(vp.price_tl <= budget) & vp.area_m2.between(amin, amax) & vp.imar.isin(imars)].sort_values("diff")
    st.write(f"{len(sub)} / {len(vp)}")
    best = sub.head(top)
    st.dataframe(best[["point_id", "mahalle", "imar", "area_m2", "price_tl", "unit_tl_m2", "pred_oof_tl_m2", "diff", "class", "listing_date"]].round(2),
                 hide_index=True, width="stretch")
    m = base_map(c.tiles)
    for k, (_i, r) in enumerate(best.iterrows(), 1):
        folium.Marker([r.latitude, r.longitude], tooltip=f"#{k}: {r.imar} {r.area_m2:,.0f} m², {r['diff']:+.0%}",
                      popup=folium.Popup(popup_html(r), max_width=260),
                      icon=folium.DivIcon(html=f'<div style="background:#2a7;color:#fff;border-radius:12px;padding:1px 6px;'
                                               f'font-weight:700">{k}</div>')).add_to(m)
    st_folium(m, height=480, use_container_width=True, returned_objects=[], key="map_search")


def page_filter(c):
    vp = c.vp
    page_title("filter", _("Filter & visualise"), _("Filter and visualise listings and predictions"))
    a, b = st.columns(2)
    imars = a.multiselect(_("İmar durumu"), IMAR_CLASSES, default=IMAR_CLASSES)
    classes = b.multiselect(_("Value class"), list(CLASS_COLOR), default=list(CLASS_COLOR), format_func=_)
    top_v = int(vp.unit_tl_m2.max()) + 1
    lo, hi = st.slider(_("Asking unit price (TL/m²)"), 0, top_v, (0, top_v))
    sub = vp[vp.imar.isin(imars) & vp["class"].isin(classes) & vp.unit_tl_m2.between(lo, hi)]
    show_pred = st.checkbox(_("Overlay prediction surface (reference parcel)"), False)
    m = base_map(c.tiles)
    if show_pred:
        arr = grid_pred(100, tuple(sorted(c.profile.items())), (), c.sig, c.bundle, c.layers)
        add_overlay(m, arr, np.nanpercentile(arr, 2), np.nanpercentile(arr, 98), caption=_("Predicted TL/m²"))
    add_listings(m, sub)
    st_folium(m, height=520, use_container_width=True, returned_objects=[], key="map_filter")
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("**" + _("Value classes") + "**")
        st.altair_chart(class_chart(sub), use_container_width=True)
    with c2.container(border=True):
        st.markdown("**" + _("Asking unit price (TL/m²)") + " · medyan**")
        st.altair_chart(count_chart(sub.groupby("imar").unit_tl_m2.median().round(0), color="#0EA5E9"), use_container_width=True)
    st.dataframe(sub.drop(columns=["source"]).round(2), hide_index=True, width="stretch")


def page_scen(c):
    page_title("scen", _("Scenarios"))
    kinds = ["transit", "parks", "emsal"]
    names = {"transit": "Add a transit (metro) station", "parks": "Add a park", "emsal": "Change emsal of the reference parcel"}
    kind = st.radio(_("Scenario"), kinds, format_func=lambda k: _(names[k]), horizontal=True)
    cell = 100
    base_items = tuple(sorted(c.profile.items()))
    base = grid_pred(cell, base_items, (), c.sig, c.bundle, c.layers)
    clk = st.session_state.get("click", config.CENTER_LATLON)
    lat = lon = None
    if kind == "emsal":
        new_e = st.slider(_("New emsal"), 0.0, 3.0, float(min(3.0, c.profile["emsal"] + 0.5)), 0.05)
        scen = grid_pred(cell, tuple(sorted({**c.profile, "emsal": new_e}.items())), (), c.sig, c.bundle, c.layers)
        if c.profile["imar"] == "Tarla":
            st.warning("Reference parcel is 'Tarla' - emsal normally does not apply.")
    else:
        a, b = st.columns(2)
        lat = a.number_input(_("Latitude"), S, N, float(clk[0]), 0.001, format="%.5f")
        lon = b.number_input(_("Longitude"), W, E, float(clk[1]), 0.001, format="%.5f")
        scen = grid_pred(cell, base_items, ((kind, float(lon), float(lat)),), c.sig, c.bundle, c.layers)
    chg = (scen / base - 1) * 100
    m1, m2, m3 = st.columns(3)
    m1.metric(_("Mean change"), f"{np.nanmean(chg):+.2f} %")
    m2.metric(_("Max change"), f"{np.nanmax(chg):+.1f} %")
    m3.metric(_("Cells changing > ±1 %"), f"{(np.abs(chg) > 1).mean():.1%}")
    lim = max(1.0, float(np.nanpercentile(np.abs(chg), 99)))
    m = base_map(c.tiles)
    add_overlay(m, chg, -lim, lim, "RdBu_r", _("Change in predicted value (%)"), "Scenario change")
    if lat is not None:
        folium.Marker([lat, lon], icon=folium.Icon(color="black")).add_to(m)
    st_folium(m, height=520, use_container_width=True, returned_objects=[], key="map_scen")


def page_index(c):
    page_title("index", _("Price index map"), _("Land price index map (study-area median = 100)"))
    cell = st.select_slider(_("Grid cell size (m)"), options=sorted(config.APP_CELL_SIZES, reverse=True), value=100)
    arr = grid_pred(cell, tuple(sorted(c.profile.items())), (), c.sig, c.bundle, c.layers)
    idx = valuation.price_index(arr)
    m = base_map(c.tiles)
    add_overlay(m, idx, np.nanpercentile(idx, 2), np.nanpercentile(idx, 98), caption="Index (median = 100)")
    st_folium(m, height=580, use_container_width=True, returned_objects=[], key=f"map_idx_{cell}")
    st.caption(f"{c.profile['imar']}, {c.profile['area_m2']:,.0f} m², emsal {c.profile['emsal']} · median {fmt(np.nanmedian(arr))} TL/m² = 100")
    LON, LAT = valuation.make_grid(cell)
    out = pd.DataFrame({"lon": LON.ravel(), "lat": LAT.ravel(), "pred_tl_m2": arr.ravel(), "price_index": idx.ravel()})
    st.download_button(_("⬇️ Download grid (CSV)"), out.round(4).to_csv(index=False).encode(), f"price_index_{cell}m.csv")


def page_upload(c):
    page_title("upload", _("Upload & update model"), _("Upload new data and update the model"))
    tmpl = pd.DataFrame([["", "2026-11-20", "", "Konut", 750, 2250000, 0.4, 9.5, "Müstakil Parsel", "Sahibinden", 39.97, 32.58, ""]],
                        columns=validation.TEMPLATE_COLUMNS)
    st.download_button(_("⬇️ Download listing template (CSV)"), tmpl.to_csv(index=False).encode(), "listing_template.csv")
    st.caption("Required: latitude, longitude, m2, fiyat_tl, imar_durumu. Optional: kaks_emsal, gabari, tapu_durumu, kimden, mahalle.")
    t1, t2 = st.tabs([_("New listings (labels)"), _("New feature layer (points)")])
    with t1:
        up = st.file_uploader("CSV / GeoJSON (Point)", type=["csv", "geojson", "json"], key="up_listings")
        if up is not None:
            try:
                res = validation.validate_listings(validation.read_table(up.getvalue(), up.name))
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not read the file: {e}")
                return
            for w in res.warnings:
                st.warning(w)
            if not res.ok:
                st.error("The file was rejected. Please fix these problems and upload it again:")
                for e in res.errors[:40]:
                    st.write("• " + e)
            else:
                st.success(f"{len(res.df)} valid rows.")
                st.dataframe(res.df.head(10), hide_index=True)
                retune = st.checkbox(_("Re-tune hyper-parameters (slower)"), False)
                if st.button(_("🔁 Retrain model with this data"), type="primary"):
                    with st.spinner("Computing features, retraining, predicting ..."):
                        r = retrain.retrain(res.df, c.layers, retune=retune, n_iter=6, log=lambda *_a: None)
                    clear_caches()
                    st.session_state["last_update"] = r
                    st.rerun()
    with t2:
        lname = st.selectbox("Layer", [k for k in LAYER_KINDS if k != "center"])
        gj = st.file_uploader("GeoJSON", type=["geojson", "json"], key="up_layer")
        if gj is not None and st.button("Add to backend layer"):
            try:
                n = add_points_to_layer(lname, json.loads(gj.getvalue().decode("utf-8-sig")))
                clear_caches()
                st.success(f"{n} feature(s) added to '{lname}'. Retrain to refresh listing features.")
            except Exception as e:  # noqa: BLE001
                st.error(str(e))
        if st.button("Recompute features & retrain (no new listings)"):
            with st.spinner("Retraining ..."):
                r = retrain.retrain(None, c.layers, retune=False, log=lambda *_a: None)
            clear_caches()
            st.session_state["last_update"] = r
            st.rerun()
    r = st.session_state.get("last_update")
    if r:
        st.markdown("### " + _("Result of the last update"))
        tab = pd.DataFrame([r["before"], r["after"]], index=[_("Before"), _("After")]).rename(columns={
            "cv_r2": "block-CV R²", "cv_rmse": "block-CV RMSE (TL/m²)", "n_rows": "rows", "rmse_on_new_rows": "RMSE on uploaded rows"})
        st.dataframe(tab.round(3))
        st.caption(f"{r['after']['version']} · {r['after']['date']} · {r['after']['n_rows']} rows ({r['n_new']} new)")


def page_prep(c):
    page_title("prep", _("Data readiness"))
    st.caption(_("Upload your collected listing CSV to check it. Nothing is stored."))
    up = st.file_uploader("CSV", type=["csv"], key="up_prep")
    if up is None:
        stt = collection_status()
        if stt:
            st.progress(min(1.0, stt["n_ready"] / stt["target"]))
            st.write(f"{_('Ready for the model')}: **{stt['n_ready']} / {stt['target']}** · {_('With coordinates')}: {stt['n_with_coordinates']} · "
                     f"{_('Usable')}: {stt['n_usable']} · {_('Raw rows')}: {stt['n_raw']}")
        return
    try:
        raw = pd.read_csv(io.BytesIO(up.getvalue()), encoding="utf-8-sig", sep=None, engine="python")
        clean, rep = listing_prep.prepare(raw)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read the file: {e}")
        return
    k = st.columns(4)
    k[0].metric(_("Raw rows"), rep["n_raw"])
    k[1].metric(_("Usable"), rep["n_usable"])
    k[2].metric(_("With coordinates"), rep["n_with_coordinates"])
    k[3].metric(_("Ready for the model"), f"{rep['n_ready']} / {rep['target']}")
    st.progress(min(1.0, rep["n_ready"] / rep["target"]))
    if rep["seller_values_removed"]:
        st.warning(_("Seller names / phone numbers were removed from this table - the assignment forbids recording them.")
                   + f" ({', '.join(rep['seller_columns'])})")
    a, b = st.columns(2)
    with a:
        st.markdown("**" + _("Listings per month") + "**")
        st.bar_chart(pd.Series(rep["by_month"]))
        st.markdown("**" + _("Listings by zoning") + "**")
        st.bar_chart(pd.Series(rep["by_imar"]))
    with b:
        st.markdown("**" + _("Listings by neighbourhood") + "**")
        st.bar_chart(pd.Series(rep["by_mahalle"]).head(25))
    st.caption(f"{_('Listing dates')}: {rep['date_min']} → {rep['date_max']} ({rep['date_span_days']} d)")
    st.markdown("**" + _("Excluded / problematic rows") + f" ({rep['n_excluded']})**")
    st.dataframe(pd.DataFrame(rep["excluded"]), hide_index=True, width="stretch")
    st.download_button(_("⬇️ Download cleaned CSV"), clean.to_csv(index=False).encode("utf-8-sig"), "listings_cleaned.csv")
    st.info(_("Cleaned file ready. Fill latitude/longitude, save as data/raw/listings.csv and run: python scripts/run_all.py --partial"))


def page_down(c):
    page_title("down", _("Downloads & about"))
    st.download_button("⬇️ Listings + predictions (CSV)", c.vp.round(3).to_csv(index=False).encode(), "valuation_listings.csv")
    gj = config.PROCESSED_DIR / "value_points.geojson"
    if gj.exists():
        st.download_button("⬇️ value_points.geojson", gj.read_bytes(), "value_points.geojson")
    for name in ("model_comparison.csv", "feature_importance.csv", "morans_i.csv"):
        p = config.TABLE_DIR / name
        if p.exists():
            st.download_button(f"⬇️ {name}", p.read_bytes(), name)
    st.markdown("### " + _("Model versions"))
    st.dataframe(pd.DataFrame(registry.list_versions()).drop(columns=["features", "params"], errors="ignore"), hide_index=True)
    for f, cap in (("lisa_map.png", "LISA"), ("shap_summary.png", "SHAP / feature importance"), ("land_value_map.png", "Land value map")):
        p = config.FIG_DIR / f
        if p.exists():
            st.image(str(p), caption=cap)
    st.markdown("### " + _("About"))
    st.markdown(f"{config.STUDY_AREA_NAME}  \nGitHub: {config.GITHUB_URL}  \nZenodo DOI: {config.ZENODO_DOI}  \n{_('Supervisor')}: {config.SUPERVISOR}")


# ------------------------------------------------------------------------ main
def main():
    st.sidebar.markdown(f'<div class="side-brand"><div class="sb-title">🗺️ {escape(_("Land Parcel Valuation"))}</div>'
                        f'<div class="sb-sub">📍 {escape(config.STUDY_AREA_NAME)} · CPE419</div></div>', unsafe_allow_html=True)
    st.sidebar.radio("Dil / Language", ["tr", "en"], format_func=lambda k: {"tr": "Türkçe", "en": "English"}[k],
                     horizontal=True, key="lang")
    sig = signature()
    layers = get_layers(sig)
    try:
        bundle = get_bundle(sig)
    except FileNotFoundError as e:
        header(layers)
        st.error(str(e))
        return
    st.sidebar.markdown("### " + _("Navigation"))
    page = st.sidebar.radio(_("Page"), PAGES, format_func=lambda k: f"{PAGE_ICONS[k]} {_(PAGE_NAMES[k])}", label_visibility="collapsed")
    st.sidebar.divider()
    band = st.sidebar.slider(_("Fair band (±)"), 0.05, 0.40, config.FAIR_BAND, 0.01, format="%.2f")
    tiles = st.sidebar.checkbox(_("Show online basemap (optional)"), True)
    vp = get_listings(sig, bundle, layers, band)
    profile = profile_sidebar(vp)
    meta = bundle["meta"]
    st.sidebar.markdown(
        f'<div class="sidebar-card"><b>{_("Model")}:</b> {escape(str(meta["model_name"]))} ({escape(str(meta["version"]))})<br>'
        f'<b>R²:</b> {meta["cv_r2"]:.3f} · <b>RMSE:</b> {meta["cv_rmse"]:,.0f} TL/m²<br>'
        f'<b>{_("Listings")}:</b> {meta["n_rows"]} · {escape(str(meta["trained_at"]))}</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption(f"{config.COURSE}  \n{_('Supervisor')}: {config.SUPERVISOR}")
    header(layers, vp)
    ctx = SimpleNamespace(bundle=bundle, layers=layers, vp=vp, profile=profile, tiles=tiles, sig=sig, band=band)
    {"home": page_home, "map": page_map, "fair": page_fair, "search": page_search, "filter": page_filter, "scen": page_scen,
     "index": page_index, "upload": page_upload, "prep": page_prep, "down": page_down}[page](ctx)
    st.markdown(f'<div class="app-footer">{escape(config.PROJECT_TITLE)}<br>{escape(" · ".join(config.GROUP_MEMBERS))} · '
                f'{_("Supervisor")}: {escape(config.SUPERVISOR)}<br>{escape(_(config.DISCLAIMER))}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
