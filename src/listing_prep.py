"""Clean a manually collected listing table (Hepsiemlak / Sahibinden export) for the pipeline.

* removes columns with seller names / phone numbers (forbidden by the assignment)
* neighbourhood column ("Area") -> mahalle, source land type -> missing İmar Durumu
* flags / excludes obviously wrong rows (unit price, duplicates, unknown zoning)
* reports progress against the 300-listing target (coordinates, dates, zoning mix)
"""
import numpy as np
import pandas as pd

from src.features import ascii_fold, normalize_imar
from src.validation import _norm_header, parse_number

TARGET = 300
SELLER_COLS = {"satici_adi", "satici", "seller", "seller_name", "telefon", "phone", "tel", "gsm",
               "iletisim", "danisman", "firma_adi"}
OUT_COLS = ["ilan_no", "ilan_tarihi", "url", "imar_durumu", "m2", "fiyat_tl", "kaks_emsal", "gabari",
            "tapu_durumu", "kimden", "latitude", "longitude", "mahalle", "arsa_tipi", "exclude", "flag"]


def type_to_imar(s):
    """Hepsiemlak 'arsa tipi' -> model zoning class (None if it cannot be decided)."""
    t = ascii_fold(s)
    if not t or t == "nan":
        return None
    if "sanayi" in t:
        return "Sanayi"
    if "turizm" in t:
        return "Turizm"
    if "ticari" in t or "ticaret" in t:
        return "Ticari"
    if "konut" in t or "villa" in t:
        return "Konut"
    if any(k in t for k in ("tarla", "bahce", "bag", "zeytin", "tarim")):
        return "Tarla"
    return None


def _blank(s: pd.Series):
    return s.isna() | (s.astype(str).str.strip().isin(["", "nan", "None"]))


def prepare(raw: pd.DataFrame):
    """Returns (clean DataFrame in OUT_COLS order, report dict)."""
    df = raw.copy()
    df.columns = [_norm_header(c) for c in df.columns]
    rep = {"n_raw": int(len(df)), "dropped_columns": [], "seller_values_removed": 0}

    # --- privacy: seller names / phones are never kept
    seller = [c for c in df.columns if c in SELLER_COLS or c.startswith("satici")]
    for c in seller:
        rep["seller_values_removed"] += int((~_blank(df[c])).sum())
    rep["seller_columns"] = seller
    rep["dropped_columns"] += seller
    df = df.drop(columns=seller)

    # --- neighbourhood: a text column called Area/Mahalle
    if "mahalle" not in df.columns:
        if "area" in df.columns and pd.to_numeric(df["area"].map(parse_number), errors="coerce").notna().mean() < 0.5:
            df["mahalle"] = df["area"]
        else:
            df["mahalle"] = ""
    df["arsa_tipi"] = df["kaynak_arsa_tipi"] if "kaynak_arsa_tipi" in df.columns else ""
    for c in ("ilan_no", "url", "kaks_emsal", "gabari", "tapu_durumu", "kimden", "latitude", "longitude"):
        if c not in df.columns:
            df[c] = np.nan
    keep = set(OUT_COLS) - {"exclude", "flag"}
    rep["dropped_columns"] += [c for c in df.columns if c not in keep]
    df["m2"] = df["m2"].map(parse_number)
    df["fiyat_tl"] = df["fiyat_tl"].map(parse_number)
    df["latitude"] = df["latitude"].map(parse_number)
    df["longitude"] = df["longitude"].map(parse_number)
    df["ilan_tarihi"] = pd.to_datetime(df["ilan_tarihi"], errors="coerce").dt.strftime("%Y-%m-%d")

    # --- zoning: fill missing from the land type
    had = ~_blank(df["imar_durumu"])
    filled = df["arsa_tipi"].map(type_to_imar)
    df["imar_durumu"] = df["imar_durumu"].where(had, filled)
    rep["imar_filled_from_type"] = int((~had & df["imar_durumu"].notna()).sum())

    flags = [[] for _ in range(len(df))]
    exclude = np.zeros(len(df), dtype=bool)

    def mark(mask, text, excl=False):
        for i in np.where(np.asarray(mask))[0]:
            flags[i].append(text)
            if excl:
                exclude[i] = True

    unit = df["fiyat_tl"] / df["m2"]
    mark(df["imar_durumu"].isna() | df["imar_durumu"].map(normalize_imar).isna(),
         "imar belirsiz: imar_durumu girin (Konut/Ticari/Sanayi/Turizm/Tarla) sonra exclude=0 yapın", True)
    mark(~(df["m2"] > 0) | ~(df["fiyat_tl"] > 0), "alan veya fiyat geçersiz", True)
    mark((unit < 20) | (unit > 200000), "birim fiyat gerçekçi değil (<20 veya >200.000 TL/m²): fiyat/alan hatası olabilir", True)
    mark(df["m2"] > 200000, "çok büyük alan (>200.000 m²): hisse fiyatı olabilir")
    mark(df["m2"] < 50, "çok küçük alan (<50 m²)")
    # robust outliers inside each zoning group (flag only)
    lu = np.log(unit.where(unit > 0))
    for g, idx in df.groupby(df["imar_durumu"].map(normalize_imar)).groups.items():
        s = lu.loc[idx].dropna()
        if len(s) >= 8:
            med = s.median()
            mad = (s - med).abs().median() * 1.4826 or 1e-9
            mark(df.index.isin(s.index[((s - med).abs() / mad) > 3.5]), f"{g} grubunun medyanından çok uzak birim fiyat")
    dup_id = df["ilan_no"].notna() & df["ilan_no"].duplicated(keep="first")
    dup_url = df["url"].notna() & df["url"].duplicated(keep="first")
    dup_same = df.duplicated(["m2", "fiyat_tl", "mahalle"], keep="first")
    mark(dup_id | dup_url, "mükerrer ilan_no/url", True)
    mark(dup_same & ~(dup_id | dup_url), "olası mükerrer (aynı m², fiyat ve mahalle): aynı arsaysa exclude=1 bırakın, değilse 0 yapın", True)
    mark(df["latitude"].isna() | df["longitude"].isna(), "koordinat eksik")

    df["exclude"] = exclude.astype(int)
    df["flag"] = ["; ".join(f) for f in flags]
    clean = df[OUT_COLS].reset_index(drop=True)

    # --- report
    use = clean[clean.exclude == 0]
    has_xy = clean.latitude.notna() & clean.longitude.notna()
    ready = use[use.latitude.notna() & use.longitude.notna()]
    d = pd.to_datetime(clean.ilan_tarihi, errors="coerce")
    rep.update({
        "n_usable": int(len(use)), "n_excluded": int((clean.exclude == 1).sum()),
        "n_with_coordinates": int(has_xy.sum()), "n_ready": int(len(ready)), "target": TARGET,
        "shortfall_ready": int(max(0, TARGET - len(ready))), "shortfall_usable": int(max(0, TARGET - len(use))),
        "by_imar": use.imar_durumu.map(normalize_imar).value_counts().to_dict(),
        "by_mahalle": use.mahalle.value_counts().to_dict(),
        "date_min": None if d.isna().all() else d.min().strftime("%Y-%m-%d"),
        "date_max": None if d.isna().all() else d.max().strftime("%Y-%m-%d"),
        "date_span_days": None if d.isna().all() else int((d.max() - d.min()).days),
        "n_last_61_days": None if d.isna().all() else int((d >= d.max() - pd.Timedelta(days=61)).sum()),
        "unit_price": {k: float(v) for k, v in (use.fiyat_tl / use.m2).describe().round(1).to_dict().items()},
        "excluded": [{"ilan_no": r.ilan_no, "mahalle": r.mahalle, "neden": r.flag} for r in clean[clean.exclude == 1].itertuples()],
        "by_month": d.dt.strftime("%Y-%m").value_counts().sort_index().to_dict(),
    })
    return clean, rep


def report_markdown(rep: dict) -> str:
    L = ["# İlan verisi kalite raporu", "",
         f"Ham satır: **{rep['n_raw']}** · kullanılabilir (exclude=0): **{rep['n_usable']}** · koordinatı olan: **{rep['n_with_coordinates']}** · "
         f"modele girmeye hazır (kullanılabilir + koordinatlı): **{rep['n_ready']}** / hedef {rep['target']}", ""]
    if rep["shortfall_ready"]:
        L += [f"> ⚠️ Hedefe **{rep['shortfall_ready']}** hazır ilan eksik "
              f"(kullanılabilir ilan açısından eksik: {rep['shortfall_usable']}).", ""]
    if rep["seller_values_removed"]:
        L += [f"> 🔒 **{rep['seller_values_removed']}** satırdaki satıcı adı temizlendi (sütun: {', '.join(rep['seller_columns'])}). "
              "Ödev satıcı adı/telefon kaydını yasaklıyor: orijinal dosyanızdan da bu sütunu silin ve rapora/depoya koymayın.", ""]
    L += ["## Tarih", f"- İlan tarihleri: {rep['date_min']} → {rep['date_max']} ({rep['date_span_days']} gün)",
          f"- Son 61 gün içindeki ilan: {rep['n_last_61_days']}",
          "- Ödev, ilanların kısa sürede (örn. 2 ay) toplanmasını ister; bu tarihler *ilan* tarihidir, *toplama* tarihlerini ayrıca not edin.",
          "- Aylara göre: " + ", ".join(f"{k}: {v}" for k, v in rep["by_month"].items()), "",
          "## İmar dağılımı (kullanılabilir ilanlar)"] + [f"- {k}: {v}" for k, v in rep["by_imar"].items()]
    L += ["", "## Mahalle dağılımı"] + [f"- {k}: {v}" for k, v in list(rep["by_mahalle"].items())[:40]]
    L += ["", "## Birim fiyat (TL/m²)"] + [f"- {k}: {v:,.0f}" for k, v in rep["unit_price"].items()]
    L += ["", f"## Dışlanan / sorunlu satırlar ({rep['n_excluded']})"]
    for e in rep["excluded"]:
        L.append(f"- `{e['ilan_no']}` ({e['mahalle']}): {e['neden']}")
    L += ["", f"İmar bilgisi `arsa tipi` sütunundan doldurulan satır: {rep['imar_filled_from_type']}"]
    return "\n".join(L) + "\n"
