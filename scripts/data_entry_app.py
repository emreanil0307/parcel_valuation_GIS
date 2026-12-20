"""Fast local data-entry & geocoding helper for Sincan parcel valuation listings.

Run:
    streamlit run scripts/data_entry_app.py --server.port 8502

Reads/writes data/raw/listings.csv (bootstrapped from listings_hepsiemlak_cleaned.csv
on first run). Never records seller names or phone numbers.
"""
from __future__ import annotations

import datetime as dt
import math
import re
import sys
from pathlib import Path
from urllib.parse import unquote

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

TARGET_COUNT = 300
WORK_FILE = config.RAW_LISTINGS  # data/raw/listings.csv
SEED_FILE = config.RAW_DIR / "listings_hepsiemlak_cleaned.csv"

COLUMNS = [
    "ilan_no", "ilan_tarihi", "url", "imar_durumu", "m2", "fiyat_tl",
    "kaks_emsal", "gabari", "tapu_durumu", "kimden",
    "latitude", "longitude", "mahalle", "arsa_tipi", "exclude", "flag",
]

TAPU_OPTIONS = ["Müstakil Parsel", "Hisseli Tapu", "Kat İrtifakı", "Tahsis", "Belirtilmemiş"]
KIMDEN_OPTIONS = ["Emlak Ofisinden", "Sahibinden", "İnşaat Firmasından", "Bankadan", "Belirtilmemiş"]

# Approximate coordinates for common Sincan neighborhoods to auto-center the map
SINCAN_MAHALLE_COORDS: dict[str, tuple[float, float]] = {
    "Malıköy": (39.772, 32.423),
    "Temelli": (39.726, 32.357),
    "Bacı": (39.754, 32.411),
    "Polatlar": (39.713, 32.387),
    "Ücret": (39.733, 32.410),
    "Çokören": (39.659, 32.437),
    "Türkobası": (39.817, 32.453),
    "Hisarlıkaya": (39.732, 32.539),
    "Alcı OSB": (39.782, 32.490),
    "Alagöz": (39.793, 32.368),
    "Girmeç": (39.816, 32.280),
    "Yenihisar": (39.755, 32.355),
    "Yenikayı": (40.040, 32.515),
    "İlyakut": (40.068, 32.492),
    "Kesiktaş": (39.932, 32.503),
    "Yenipeçenek": (39.992, 32.555),
    "Akçaören": (39.985, 32.510),
    "Törekent": (39.984, 32.556),
    "Saraycık": (39.946, 32.583),
    "Gazi": (39.969, 32.584),
    "Fevzi Çakmak": (40.015, 32.535),
    "Mustafa Kemal": (40.025, 32.525),
    "Mevlana": (39.963, 32.573),
    "Hürriyet": (39.965, 32.592),
    "Cumhuriyet": (39.968, 32.575),
    "29 Ekim": (40.020, 32.530),
    "Ahi Evran OSB": (39.972, 32.535),
    "Tatlar": (39.910, 32.550),
    "Osmaniye": (39.960, 32.565),
    "Mülk": (40.055, 32.505),
    "Çiçektepe": (40.045, 32.480),
    "Anayurt": (39.955, 32.578),
    "İstiklal": (39.970, 32.588),
    "Malazgirt": (39.975, 32.575),
    "Esenler": (39.962, 32.580),
}


def ensure_work_file() -> None:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not WORK_FILE.exists():
        if SEED_FILE.exists():
            df = pd.read_csv(SEED_FILE, encoding="utf-8-sig")
            for c in COLUMNS:
                if c not in df.columns:
                    df[c] = ""
            df = df[COLUMNS]
            df.to_csv(WORK_FILE, index=False, encoding="utf-8-sig")
        else:
            pd.DataFrame(columns=COLUMNS).to_csv(WORK_FILE, index=False, encoding="utf-8-sig")


def load_df() -> pd.DataFrame:
    ensure_work_file()
    df = pd.read_csv(WORK_FILE, encoding="utf-8-sig", dtype={"ilan_no": str, "url": str})
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = ""
    df["exclude"] = pd.to_numeric(df["exclude"], errors="coerce").fillna(0).astype(int)
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["m2"] = pd.to_numeric(df["m2"], errors="coerce")
    df["fiyat_tl"] = pd.to_numeric(df["fiyat_tl"], errors="coerce")
    return df[COLUMNS]


def save_df(df: pd.DataFrame) -> None:
    df.to_csv(WORK_FILE, index=False, encoding="utf-8-sig")


def parse_latlon_text(text: str) -> tuple[float | None, float | None]:
    """Parse '39.9667, 32.5842', Google Maps URLs, or Yandex Maps URLs (lon,lat)."""
    if not text or not text.strip():
        return None, None
    s = unquote(text.strip())

    # 1. Yandex Maps exact pin parameters (Yandex uses lon,lat!)
    for pat in (
        r"whatshere\[point\]=(-?\d+\.\d+),\s*(-?\d+\.\d+)",
        r"poi\[point\]=(-?\d+\.\d+),\s*(-?\d+\.\d+)",
        r"[?&]pt=(-?\d+\.\d+),\s*(-?\d+\.\d+)",
    ):
        m = re.search(pat, s)
        if m:
            lon, lat = float(m.group(1)), float(m.group(2))
            return lat, lon

    # 2. Yandex Maps viewport center ll=lon,lat (only swap if Yandex URL or lon,lat order)
    m = re.search(r"[?&]ll=(-?\d+\.\d+),\s*(-?\d+\.\d+)", s)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        if "yandex" in s.lower() or (25 <= a <= 35 and 35 <= b <= 43):
            return b, a
        return a, b

    # 3. Google Maps exact pin (!3dLAT!4dLON)
    m = re.search(r"!3d(-?\d+\.\d+)!4d(-?\d+\.\d+)", s)
    if m:
        return float(m.group(1)), float(m.group(2))

    # 4. Google Maps @lat,lon
    m = re.search(r"@(-?\d+\.\d+),\s*(-?\d+\.\d+)", s)
    if m:
        return float(m.group(1)), float(m.group(2))

    # 5. Plain 'lat, lon' or 'lat lon' (or q=lat,lon)
    m = re.search(r"(-?\d+\.\d+)\s*[,;\s]+\s*(-?\d+\.\d+)", s)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        # Swap if user pasted lon, lat for Türkiye (lon ~25-45, lat ~35-43)
        if 25 <= a <= 35 and 35 <= b <= 43:
            return b, a
        return a, b
    return None, None


def extract_ilan_no_from_url(url: str) -> str:
    if not url:
        return ""
    # Hepsiemlak: .../123456-789
    m = re.search(r"/(\d+-\d+)(?:[/?#]|$)", url)
    if m:
        return m.group(1)
    # Sahibinden: ...-1234567890/detay or trailing digits
    m = re.search(r"-(\d{7,12})(?:/detay)?(?:[/?#]|$)", url)
    if m:
        return m.group(1)
    m = re.search(r"(\d{6,12})", url)
    return m.group(1) if m else ""


def in_bbox(lat: float | None, lon: float | None) -> bool:
    if lat is None or lon is None or pd.isna(lat) or pd.isna(lon):
        return False
    w, s, e, n = config.BBOX
    return s <= lat <= n and w <= lon <= e


def find_duplicate_location(
    df: pd.DataFrame,
    lat: float | None,
    lon: float | None,
    exclude_idx: int | None = None,
    tol_m: float = 5.0,
) -> tuple[pd.Series, float] | None:
    """Return (matching_row, distance_m) if another active listing is within tol_m meters."""
    if lat is None or lon is None or pd.isna(lat) or pd.isna(lon) or (lat == 0.0 and lon == 0.0):
        return None
    cand = df[(df["exclude"] == 0) & df["latitude"].notna() & df["longitude"].notna()]
    if exclude_idx is not None:
        cand = cand[cand.index != exclude_idx]
    if cand.empty:
        return None
    cos_lat = math.cos(math.radians(lat))
    dlat = (cand["latitude"] - lat) * 111_320.0
    dlon = (cand["longitude"] - lon) * 111_320.0 * cos_lat
    dists = (dlat ** 2 + dlon ** 2) ** 0.5
    min_idx = dists.idxmin()
    min_dist = float(dists.loc[min_idx])
    if min_dist <= tol_m:
        return df.loc[min_idx], min_dist
    return None


def build_picker_map(
    center_lat: float,
    center_lon: float,
    zoom: int,
    marker: tuple[float, float] | None = None,
    existing_pts: pd.DataFrame | None = None,
) -> folium.Map:
    m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom, tiles="OpenStreetMap")
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Uydu (Esri)",
    ).add_to(m)
    w, s, e, n = config.BBOX
    folium.Rectangle(
        bounds=[[s, w], [n, e]],
        color="#2563eb", weight=2, fill=False, dash_array="6 4", tooltip="Sincan BBOX",
    ).add_to(m)
    if existing_pts is not None and not existing_pts.empty:
        for _, r in existing_pts.iterrows():
            folium.CircleMarker(
                location=[r["latitude"], r["longitude"]],
                radius=4,
                color="#2563eb",
                fill=True,
                fill_opacity=0.7,
                tooltip=f"Kayıtlı: {r['ilan_no']} ({r.get('mahalle', '')})",
            ).add_to(m)
    if marker and not (pd.isna(marker[0]) or pd.isna(marker[1])):
        folium.Marker(
            location=[marker[0], marker[1]],
            tooltip=f"Seçilen: {marker[0]:.6f}, {marker[1]:.6f}",
            icon=folium.Icon(color="red", icon="map-pin", prefix="fa"),
        ).add_to(m)
    folium.LayerControl().add_to(m)
    m.add_child(folium.LatLngPopup())
    return m


# ------------------------------------------------------------------------- UI
st.set_page_config(page_title="Sincan Hızlı Veri Girişi", page_icon="📍", layout="wide")

st.title("📍 Sincan Arsa İlanı — Hızlı Veri Giriş & Koordinat Aracı")
st.caption(
    f"Çalışma alanı: **{config.STUDY_AREA_NAME}** · BBOX: `{config.BBOX}` · "
    f"Kayıt dosyası: `{WORK_FILE.relative_to(ROOT)}` (Satıcı adı/telefon kaydedilmez)"
)

df = load_df()
usable = df[df["exclude"] == 0]
geocoded = usable[usable["latitude"].notna() & usable["longitude"].notna()]
n_usable = len(usable)
n_ready = len(geocoded)
n_missing_coord = n_usable - n_ready

c1, c2, c3, c4 = st.columns(4)
c1.metric("Hazır (Koordinatlı)", f"{n_ready} / {TARGET_COUNT}")
c2.metric("Koordinat Bekleyen", n_missing_coord)
c3.metric("Toplam Kullanılabilir", n_usable)
c4.metric("Hedefe Kalan", max(0, TARGET_COUNT - n_ready))
st.progress(min(1.0, n_ready / TARGET_COUNT))

tab1, tab2, tab3 = st.tabs([
    f"🎯 1. Mevcut İlanlara Koordinat Ekle ({n_missing_coord})",
    "➕ 2. Yeni İlan Ekle",
    "📊 3. Veri Özeti & Harita",
])

# ======================================================= TAB 1: GEOCODE EXISTING
with tab1:
    missing_idx = usable[usable["latitude"].isna() | usable["longitude"].isna()].index.tolist()
    if not missing_idx:
        st.success("Mevcut kullanılabilir ilanların hepsinin koordinatı girildi! 'Yeni İlan Ekle' sekmesinden devam edebilirsiniz.")
    else:
        if "geo_pos" not in st.session_state or st.session_state.geo_pos >= len(missing_idx):
            st.session_state.geo_pos = 0

        nav1, nav2, nav3 = st.columns([1, 2, 1])
        if nav1.button("⬅️ Önceki", use_container_width=True):
            st.session_state.geo_pos = (st.session_state.geo_pos - 1) % len(missing_idx)
            st.rerun()
        nav2.markdown(
            f"<div style='text-align:center; padding-top:6px;'><b>Sıra: {st.session_state.geo_pos + 1} / {len(missing_idx)}</b></div>",
            unsafe_allow_html=True,
        )
        if nav3.button("Sonraki ➡️", use_container_width=True):
            st.session_state.geo_pos = (st.session_state.geo_pos + 1) % len(missing_idx)
            st.rerun()

        row_idx = missing_idx[st.session_state.geo_pos]
        row = df.loc[row_idx]
        mahalle = str(row["mahalle"]) if pd.notna(row["mahalle"]) else ""
        url = str(row["url"]) if pd.notna(row["url"]) else ""
        unit = (row["fiyat_tl"] / row["m2"]) if (pd.notna(row["fiyat_tl"]) and pd.notna(row["m2"]) and row["m2"] > 0) else 0

        left, right = st.columns([1, 1.4])
        with left:
            st.subheader(f"İlan No: {row['ilan_no']}")
            st.write(f"**Mahalle:** {mahalle or '-'} · **İmar:** {row['imar_durumu']} · **Tarih:** {row['ilan_tarihi']}")
            st.write(f"**Alan:** {row['m2']:,.0f} m² · **Fiyat:** {row['fiyat_tl']:,.0f} TL · **Birim:** {unit:,.0f} TL/m²")

            b1, b2, b3 = st.columns(3)
            if url:
                b1.link_button("🔗 İlanı Aç", url, use_container_width=True)
            gmaps_q = f"https://www.google.com/maps/search/{mahalle}+Sincan+Ankara".replace(" ", "+")
            b2.link_button("🗺️ Google Maps", gmaps_q, use_container_width=True)
            ymaps_q = f"https://yandex.com.tr/maps/115686/sincan/?text={mahalle}+Sincan+Ankara".replace(" ", "+")
            b3.link_button("🧭 Yandex Maps", ymaps_q, use_container_width=True)

            st.markdown("---")
            paste_key = f"paste_{row_idx}"
            pasted = st.text_input(
                "Hızlı yapıştır (Google / Yandex Maps linki veya 'enlem, boylam'):",
                key=paste_key,
                placeholder="39.9667, 32.5842 veya https://yandex.com.tr/maps/...?ll=32.58%2C39.96...",
            )
            p_lat, p_lon = parse_latlon_text(pasted)
            if pasted.strip():
                if p_lat is not None and p_lon is not None:
                    st.success(f"✅ Koordinat okundu: `{p_lat:.6f}, {p_lon:.6f}`")
                else:
                    st.warning("⚠️ Bu linkten/metinden koordinat okunamadı. Linkte `ll=...`, `whatshere[point]=...` veya `@enlem,boylam` olduğundan emin olun.")

            # Use pasted or clicked map coordinates and sync into number_input state
            click_key = f"clicked_{row_idx}"
            clicked_lat, clicked_lon = st.session_state.get(click_key, (None, None))

            sel_lat = p_lat if p_lat is not None else clicked_lat
            sel_lon = p_lon if p_lon is not None else clicked_lon

            lat_key = f"lat_{row_idx}"
            lon_key = f"lon_{row_idx}"
            sync_key = f"last_sync_{row_idx}"
            if sel_lat is not None and sel_lon is not None:
                new_pair = (round(float(sel_lat), 6), round(float(sel_lon), 6))
                if st.session_state.get(sync_key) != new_pair:
                    st.session_state[lat_key] = new_pair[0]
                    st.session_state[lon_key] = new_pair[1]
                    st.session_state[sync_key] = new_pair

            if lat_key not in st.session_state:
                st.session_state[lat_key] = 0.0
            if lon_key not in st.session_state:
                st.session_state[lon_key] = 0.0

            lat_in = st.number_input("Enlem (latitude)", format="%.6f", key=lat_key)
            lon_in = st.number_input("Boylam (longitude)", format="%.6f", key=lon_key)

            valid_coord = lat_in != 0.0 and lon_in != 0.0
            dup_loc = find_duplicate_location(df, lat_in, lon_in, exclude_idx=row_idx) if valid_coord else None
            if valid_coord and not in_bbox(lat_in, lon_in):
                st.warning("⚠️ Koordinat Sincan BBOX sınırları dışında görünüyor, yine de kontrol edin.")
            if dup_loc is not None:
                dup_row, dup_dist = dup_loc
                st.error(
                    f"🚫 Bu konum zaten kayıtlı! (İlan No: **{dup_row['ilan_no']}**, "
                    f"Mahalle: {dup_row['mahalle'] or '-'}, mesafe: {dup_dist:.1f} m). "
                    "Aynı konum tekrar eklenemez."
                )

            a1, a2 = st.columns(2)
            if a1.button(
                "💾 Kaydet & Sonrakine Geç",
                type="primary",
                use_container_width=True,
                disabled=(not valid_coord) or (dup_loc is not None),
            ):
                df.at[row_idx, "latitude"] = round(lat_in, 6)
                df.at[row_idx, "longitude"] = round(lon_in, 6)
                # Remove 'koordinat eksik' flag if present
                old_flag = str(df.at[row_idx, "flag"]) if pd.notna(df.at[row_idx, "flag"]) else ""
                new_flag = "; ".join(p.strip() for p in old_flag.split(";") if p.strip() and "koordinat eksik" not in p.lower())
                df.at[row_idx, "flag"] = new_flag
                save_df(df)
                st.session_state.pop(click_key, None)
                st.toast(f"Kaydedildi: {row['ilan_no']} ({lat_in:.5f}, {lon_in:.5f})", icon="✅")
                st.rerun()

            if a2.button("🗑️ İlan Kalkmış / Dışla", use_container_width=True):
                df.at[row_idx, "exclude"] = 1
                df.at[row_idx, "flag"] = "ilan yayından kalkmış / elle dışlandı"
                save_df(df)
                st.toast(f"Dışlandı: {row['ilan_no']}", icon="🗑️")
                st.rerun()

        with right:
            st.caption("Haritada parselin konumuna **tıklayın** (sağ üstten **Uydu** katmanını açabilirsiniz; mavi noktalar kayıtlı konumlardır):")
            c_lat, c_lon = SINCAN_MAHALLE_COORDS.get(mahalle, config.CENTER_LATLON)
            zoom = 14 if mahalle in SINCAN_MAHALLE_COORDS else 11
            marker = (lat_in, lon_in) if valid_coord else None
            m = build_picker_map(c_lat, c_lon, zoom, marker=marker, existing_pts=geocoded)
            out = st_folium(m, height=520, width=None, key=f"map_geo_{row_idx}")
            if out and out.get("last_clicked"):
                new_c = (round(out["last_clicked"]["lat"], 6), round(out["last_clicked"]["lng"], 6))
                if st.session_state.get(click_key) != new_c:
                    st.session_state[click_key] = new_c
                    st.rerun()

# ======================================================= TAB 2: ADD NEW LISTING
with tab2:
    left2, right2 = st.columns([1.05, 1.35])
    with left2:
        st.subheader("Yeni İlan Bilgileri")
        new_url = st.text_input("İlan URL *", placeholder="https://www.hepsiemlak.com/ankara-sincan-... veya sahibinden linki")
        auto_no = extract_ilan_no_from_url(new_url)
        new_ilan_no = st.text_input("İlan No *", value=auto_no)

        r1, r2 = st.columns(2)
        new_tarih = r1.date_input("İlan Tarihi *", value=dt.date.today())
        new_imar = r2.selectbox("İmar Durumu *", config.IMAR_CLASSES)

        r3, r4 = st.columns(2)
        new_m2 = r3.number_input("Alan (m²) *", min_value=1.0, value=500.0, step=50.0)
        new_fiyat = r4.number_input("Fiyat (TL) *", min_value=1000.0, value=2500000.0, step=50000.0)

        unit_preview = new_fiyat / new_m2 if new_m2 > 0 else 0
        st.info(f"Hesaplanan Birim Fiyat: **{unit_preview:,.0f} TL/m²**")

        r5, r6 = st.columns(2)
        new_emsal = r5.text_input("Kaks (Emsal)", placeholder="örn. 0.50 (boş bırakılabilir)")
        new_gabari = r6.text_input("Gabari (m)", placeholder="örn. 6.50 (boş bırakılabilir)")

        r7, r8 = st.columns(2)
        new_tapu = r7.selectbox("Tapu Durumu", TAPU_OPTIONS)
        new_kimden = r8.selectbox("Kimden", KIMDEN_OPTIONS)

        mahalle_list = ["(Seçiniz)"] + sorted(SINCAN_MAHALLE_COORDS.keys())
        sel_mahalle = st.selectbox("Mahalle (haritayı otomatik odaklar)", mahalle_list)
        custom_mahalle = st.text_input("Farklı mahalle ise yazın", value="" if sel_mahalle == "(Seçiniz)" else sel_mahalle)

        st.markdown("---")
        new_paste = st.text_input(
            "Koordinat yapıştır (Google / Yandex Maps linki, 'enlem, boylam' veya sağdaki haritaya tıklayın):",
            key="new_paste",
            placeholder="39.9667, 32.5842 veya https://yandex.com.tr/maps/...?ll=32.58%2C39.96...",
        )
        np_lat, np_lon = parse_latlon_text(new_paste)
        if new_paste.strip():
            if np_lat is not None and np_lon is not None:
                st.success(f"✅ Koordinat okundu: `{np_lat:.6f}, {np_lon:.6f}`")
            else:
                st.warning("⚠️ Bu linkten/metinden koordinat okunamadı. Linkte `ll=...`, `whatshere[point]=...` veya `@enlem,boylam` olduğundan emin olun.")
        nc_lat, nc_lon = st.session_state.get("new_clicked", (None, None))
        n_lat_val = np_lat if np_lat is not None else nc_lat
        n_lon_val = np_lon if np_lon is not None else nc_lon

        c_lat_in, c_lon_in = st.columns(2)
        new_lat = c_lat_in.number_input("Enlem (latitude) *", value=float(n_lat_val) if n_lat_val is not None else 0.0, format="%.6f")
        new_lon = c_lon_in.number_input("Boylam (longitude) *", value=float(n_lon_val) if n_lon_val is not None else 0.0, format="%.6f")

        new_dup_loc = (
            find_duplicate_location(df, new_lat, new_lon)
            if (new_lat != 0.0 and new_lon != 0.0)
            else None
        )
        if new_lat != 0.0 and new_lon != 0.0 and not in_bbox(new_lat, new_lon):
            st.warning("⚠️ Koordinat Sincan BBOX sınırları dışında!")
        if new_dup_loc is not None:
            dup_row2, dup_dist2 = new_dup_loc
            st.error(
                f"🚫 Bu konum zaten kayıtlı! (İlan No: **{dup_row2['ilan_no']}**, "
                f"Mahalle: {dup_row2['mahalle'] or '-'}, mesafe: {dup_dist2:.1f} m). "
                "Aynı konum tekrar eklenemez."
            )

        if st.button("✅ Yeni İlanı Kaydet", type="primary", use_container_width=True, disabled=new_dup_loc is not None):
            errs = []
            if not new_url.strip():
                errs.append("URL zorunludur.")
            if not new_ilan_no.strip():
                errs.append("İlan No zorunludur.")
            if new_lat == 0.0 or new_lon == 0.0:
                errs.append("Koordinat (enlem/boylam) seçilmelidir.")
            if new_dup_loc is not None:
                errs.append(f"Bu konum zaten kayıtlı (İlan No: {new_dup_loc[0]['ilan_no']}).")
            if new_ilan_no.strip() and new_ilan_no.strip() in df["ilan_no"].astype(str).values:
                errs.append(f"Bu İlan No zaten kayıtlı: {new_ilan_no.strip()}")
            if new_url.strip() and new_url.strip() in df["url"].astype(str).values:
                errs.append("Bu URL zaten kayıtlı.")
            if errs:
                for e in errs:
                    st.error(e)
            else:
                new_row = {
                    "ilan_no": new_ilan_no.strip(),
                    "ilan_tarihi": new_tarih.isoformat(),
                    "url": new_url.strip(),
                    "imar_durumu": new_imar,
                    "m2": float(new_m2),
                    "fiyat_tl": float(new_fiyat),
                    "kaks_emsal": new_emsal.strip(),
                    "gabari": new_gabari.strip(),
                    "tapu_durumu": new_tapu,
                    "kimden": new_kimden,
                    "latitude": round(new_lat, 6),
                    "longitude": round(new_lon, 6),
                    "mahalle": custom_mahalle.strip(),
                    "arsa_tipi": new_imar,
                    "exclude": 0,
                    "flag": "",
                }
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                save_df(df)
                st.session_state.pop("new_clicked", None)
                st.toast(f"Yeni ilan eklendi: {new_ilan_no.strip()}", icon="🎉")
                st.rerun()

    with right2:
        st.caption("Haritada parselin konumuna **tıklayın** (sağ üstten **Uydu** katmanını açabilirsiniz; mavi noktalar kayıtlı konumlardır):")
        m_lat, m_lon = SINCAN_MAHALLE_COORDS.get(sel_mahalle, config.CENTER_LATLON)
        m_zoom = 14 if sel_mahalle in SINCAN_MAHALLE_COORDS else 11
        marker2 = (new_lat, new_lon) if (new_lat != 0.0 and new_lon != 0.0) else None
        m2 = build_picker_map(m_lat, m_lon, m_zoom, marker=marker2, existing_pts=geocoded)
        out2 = st_folium(m2, height=600, width=None, key="map_new_listing")
        if out2 and out2.get("last_clicked"):
            nc = (round(out2["last_clicked"]["lat"], 6), round(out2["last_clicked"]["lng"], 6))
            if st.session_state.get("new_clicked") != nc:
                st.session_state["new_clicked"] = nc
                st.rerun()

# ======================================================= TAB 3: SUMMARY & MAP
with tab3:
    st.subheader("Toplanan Koordinatlı İlanlar")
    if len(geocoded) > 0:
        overview = folium.Map(location=list(config.CENTER_LATLON), zoom_start=11, tiles="OpenStreetMap")
        w, s, e, n = config.BBOX
        folium.Rectangle(bounds=[[s, w], [n, e]], color="#2563eb", weight=2, fill=False).add_to(overview)
        for _, r in geocoded.iterrows():
            unit_p = r["fiyat_tl"] / r["m2"] if r["m2"] > 0 else 0
            folium.CircleMarker(
                location=[r["latitude"], r["longitude"]],
                radius=5,
                color="#dc2626",
                fill=True,
                popup=f"{r['ilan_no']} | {r['imar_durumu']} | {unit_p:,.0f} TL/m²",
            ).add_to(overview)
        st_folium(overview, height=400, width=None, key="map_overview")
    else:
        st.info("Henüz koordinatı girilmiş ilan yok. 1. sekmeden hızlıca başlayabilirsiniz.")

    st.subheader("İmar Dağılımı (Kullanılabilir İlanlar)")
    st.bar_chart(usable["imar_durumu"].value_counts())

    st.subheader("Kayıt Tablosu (Son 50 satır)")
    st.dataframe(df.tail(50), use_container_width=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ listings.csv Yedeğini İndir",
        data=csv_bytes,
        file_name="listings.csv",
        mime="text/csv",
    )
