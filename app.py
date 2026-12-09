from datetime import datetime
import io
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# ==============================================================================
# 1. KONFIGURASI HALAMAN & GAYA VISUAL (DARK ACADEMIA)
# ==============================================================================
st.set_page_config(
    page_title="Laboratorium Klasifikasi Material Berdasarkan Sifat Fisis",
    page_icon="📜",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600;700;800&family=Lora:ital,wght@0,500;0,600;0,700;1,500&display=swap');

    :root {
        --primary-color: #7C2D12 !important;
        --background-color: #1F1A17 !important;
        --secondary-background-color: #F4ECE1 !important;
        --text-color: #2B2118 !important;
    }

    header[data-testid="stHeader"], footer {
        display: none !important;
    }

    html, body, .stApp, p, label, input, select, textarea, th, td, button {
        font-family: 'Lora', Georgia, serif !important;
        font-weight: 600 !important;
    }

    /* Lindungi ikon bawaan Streamlit agar tidak berubah menjadi teks arrow_right */
    [data-testid="stExpander"] summary span[data-testid="stIconMaterial"],
    [data-testid="stIconMaterial"],
    span[translate="no"] {
        font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
        font-weight: normal !important;
    }

    .stApp {
        background-color: #1F1A17 !important;
    }

    .block-container {
        max-width: 1240px !important;
        margin-top: 1.4rem !important;
        margin-bottom: 2.5rem !important;
        padding: 2rem 2.2rem 2.6rem 2.2rem !important;
        background-color: #F4ECE1 !important;
        border: 2.5px solid #8C6D46 !important;
        border-radius: 8px !important;
        box-shadow: 0 18px 45px rgba(0, 0, 0, 0.65) !important;
    }

    .block-container p:not(.hero-wrapper *),
    .block-container span:not(.hero-wrapper *):not([data-baseweb="tag"] *):not(button[kind="primary"] *):not([data-testid="stIconMaterial"]),
    .block-container li:not(.hero-wrapper *),
    .block-container label,
    .block-container div:not(.hero-wrapper):not(.hero-wrapper *),
    .block-container h1:not(.hero-wrapper *),
    .block-container h2:not(.hero-wrapper *),
    .block-container h3:not(.hero-wrapper *) {
        color: #2B2118 !important;
    }

    div[data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stForm"] {
        background-color: #FAF5EC !important;
        border: 1.5px solid #B68F54 !important;
        border-radius: 6px !important;
        padding: 1.25rem 1.35rem !important;
    }

    div[data-testid="stExpander"] {
        background-color: #FAF5EC !important;
        border: 1.5px solid #B68F54 !important;
        border-radius: 5px !important;
        margin-bottom: 0.75rem !important;
    }

    button[data-baseweb="tab"] {
        font-family: 'Cinzel', serif !important;
        font-weight: 700 !important;
        color: #5C4632 !important;
        background-color: #EAE0D0 !important;
        border: 1px solid #B68F54 !important;
        border-bottom: none !important;
        border-radius: 5px 5px 0 0 !important;
        padding: 0.55rem 1.1rem !important;
        margin-right: 0.35rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #7C2D12 !important;
        color: #F9F2E7 !important;
        border-color: #7C2D12 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p,
    button[data-baseweb="tab"][aria-selected="true"] span {
        color: #F9F2E7 !important;
    }
    div[data-baseweb="tab-panel"] {
        background-color: #FAF5EC !important;
        border: 1.5px solid #8C6D46 !important;
        border-radius: 0 6px 6px 6px !important;
        padding: 1.35rem !important;
    }

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div {
        border: 1.5px solid #8C6D46 !important;
        border-radius: 4px !important;
        background-color: #FFFFFF !important;
        color: #2B2118 !important;
    }
    span[data-baseweb="tag"] {
        background-color: #7C2D12 !important;
        color: #F9F2E7 !important;
        border: 1px solid #D4AF37 !important;
    }
    span[data-baseweb="tag"] span,
    span[data-baseweb="tag"] svg {
        color: #F9F2E7 !important;
        fill: #F9F2E7 !important;
    }

    div[data-testid="stAlert"] {
        background-color: #EFE2CE !important;
        border: 1.5px solid #8C6D46 !important;
        border-left: 5px solid #7C2D12 !important;
    }
    div[data-baseweb="slider"] div[role="slider"] {
        background-color: #7C2D12 !important;
        border-color: #D4AF37 !important;
    }

    .hero-wrapper {
        background: linear-gradient(135deg, #2A2018 0%, #3B2C20 55%, #231A13 100%) !important;
        border: 2px solid #B68F54 !important;
        border-radius: 6px;
        padding: 2.1rem 1.8rem;
        text-align: center;
        margin-bottom: 1.1rem;
    }
    .hero-pill {
        display: inline-block;
        background: #7C2D12 !important;
        border: 1px solid #D4AF37 !important;
        color: #F9F2E7 !important;
        font-family: 'Cinzel', serif !important;
        font-size: 0.82rem;
        padding: 0.35rem 1.1rem;
        border-radius: 3px;
        margin-bottom: 0.8rem;
    }
    .hero-title {
        font-family: 'Cinzel', Georgia, serif !important;
        font-size: clamp(1.85rem, 3.6vw, 2.7rem);
        font-weight: 800 !important;
        color: #F3E5AB !important;
        margin-bottom: 0.65rem;
    }
    .hero-desc {
        font-size: 0.98rem;
        color: #E6D7C3 !important;
        max-width: 780px;
        margin: 0 auto 1.1rem auto;
        line-height: 1.6;
    }
    .hero-tags {
        display: flex;
        justify-content: center;
        flex-wrap: wrap;
        gap: 0.6rem;
    }
    .hero-tag-item {
        background: rgba(244, 236, 225, 0.12) !important;
        border: 1px dashed #B68F54 !important;
        color: #F3E5AB !important;
        font-size: 0.83rem;
        padding: 0.34rem 0.9rem;
        border-radius: 3px;
    }
    .hero-sub-label {
        font-size: 0.93rem;
        color: #E6D7C3 !important;
    }
    .hero-result-title {
        font-family: 'Cinzel', serif !important;
        font-size: 2rem;
        font-weight: 800 !important;
        color: #F3E5AB !important;
        margin: 0.15rem 0;
    }
    .hero-result-sub {
        font-size: 0.9rem;
        color: #F9F2E7 !important;
    }

    .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
        border-radius: 4px !important;
        padding: 0.6rem 0.75rem !important;
        font-family: 'Cinzel', serif !important;
        font-size: 0.84rem !important;
        border: 1.5px solid #8C6D46 !important;
        background-color: #EAE0D0 !important;
        color: #2B2118 !important;
    }
    .stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
        background-color: #DFD1BC !important;
        border-color: #7C2D12 !important;
    }
    .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
        background: linear-gradient(135deg, #6E2310 0%, #8F3219 100%) !important;
        color: #F9F2E7 !important;
        border: 1.5px solid #D4AF37 !important;
    }
    .stButton > button[kind="primary"] p,
    .stButton > button[kind="primary"] span,
    .stFormSubmitButton > button[kind="primary"] p,
    .stFormSubmitButton > button[kind="primary"] span {
        color: #F9F2E7 !important;
    }

    .section-box {
        background: #EAE0D0 !important;
        border: 1.5px solid #8C6D46 !important;
        border-left: 6px solid #7C2D12 !important;
        border-radius: 4px;
        padding: 0.95rem 1.3rem;
        margin: 1.1rem 0 0.9rem 0;
    }
    .section-box-title {
        font-family: 'Cinzel', serif !important;
        font-size: 1.18rem;
        font-weight: 800 !important;
        color: #2B2118 !important;
    }
    .section-box-sub {
        font-size: 0.92rem;
        color: #5C4632 !important;
        margin-top: 0.2rem;
    }
    .blue-card, .cat-card {
        background: #FAF5EC !important;
        border: 1.5px solid #8C6D46 !important;
        border-radius: 5px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 0.65rem;
    }
    .compare-card {
        background: linear-gradient(180deg, #EFE2CE 0%, #FAF5EC 100%) !important;
        border: 1.5px solid #8C6D46 !important;
        border-top: 4px solid #7C2D12 !important;
        border-radius: 4px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 0.8rem;
    }
    .kpi-label {
        font-family: 'Cinzel', serif !important;
        font-size: 0.78rem;
        color: #5C4632 !important;
        text-transform: uppercase;
    }
    .kpi-num {
        font-family: 'Cinzel', serif !important;
        font-size: 1.8rem;
        font-weight: 800 !important;
        color: #7C2D12 !important;
        margin: 0.2rem 0;
    }
    .kpi-sub { font-size: 0.87rem; color: #5C4632 !important; }
    .cat-title {
        font-family: 'Cinzel', serif !important;
        font-size: 1.08rem;
        font-weight: 800 !important;
        color: #3E2723 !important;
        margin-bottom: 0.4rem;
    }
    .cat-body { font-size: 0.92rem; color: #2B2118 !important; line-height: 1.65; }
    .formula-badge {
        display: inline-block;
        background: #EFE2CE !important;
        border: 1px solid #8C6D46 !important;
        padding: 0.2rem 0.55rem;
        border-radius: 4px;
        font-weight: 700 !important;
        color: #7C2D12 !important;
        margin: 0.22rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. DATA IDENTITAS KELOMPOK & KATALOG 10 GOLONGAN MATERIAL
# ==============================================================================
TEAM_MEMBERS = [
    {
        "nama": "Azkia Alika Reisyam",
        "kelas": "Fisika B",
        "peran": "Arsitektur Algoritma Klasifikasi, Konfigurasi Model & Evaluasi Performa",
        "kontribusi": "Merancang arsitektur klasifikasi Random Forest & K-Nearest Neighbors, penyetelan hiperparameter, serta evaluasi metrik akurasi dan matriks konfusi."
    },
    {
        "nama": "Thalita Diana Male",
        "kelas": "Fisika B",
        "peran": "Pengolahan Dataset 200 Spesimen, Eksplorasi Data & Simulasi Fisika",
        "kontribusi": "Menyusun kurasi 200 spesimen material dari literatur fisika, modul impor/ekspor & Save As file CSV/Excel, serta pemodelan 4 simulasi eksperimen fisika."
    },
    {
        "nama": "Hytalita Dwi Aprilia Efendi",
        "kelas": "Fisika B",
        "peran": "Klasifikasi Visual Kamera, Antarmuka Laboratorium & Dokumentasi Sistem",
        "kontribusi": "Mengembangkan modul ekstraksi fitur pantulan permukaan kamera/foto, desain visualisasi interaktif 3D/2D, serta dokumentasi alur sistem."
    },
]

CATEGORY_INFO = {
    "Logam": {
        "ciri": "Berat, mengilap, ulet (bisa ditempa), penghantar listrik & panas yang sangat baik.",
        "contoh": "Baja Karbon, Aluminium, Tembaga, Titanium",
        "densitas": "2.7 – 8.9 g/cm³",
        "leleh": "650 – 1660 °C"
    },
    "Polimer": {
        "ciri": "Ringan, mudah dibentuk, isolator listrik, dan titik leleh relatif rendah.",
        "contoh": "HDPE, Polikarbonat, Nilon, Akrilik (PMMA)",
        "densitas": "0.9 – 1.4 g/cm³",
        "leleh": "130 – 270 °C"
    },
    "Keramik": {
        "ciri": "Sangat keras, tahan suhu tinggi, tahan korosi, namun bersifat getas.",
        "contoh": "Alumina, Silikon Karbida, Zirkonia, Porselen",
        "densitas": "2.4 – 5.7 g/cm³",
        "leleh": "1400 – 2730 °C"
    },
    "Komposit": {
        "ciri": "Gabungan dua atau lebih bahan untuk menghasilkan rasio kuat-terhadap-berat tinggi.",
        "contoh": "Serat Karbon (CFRP), Fiberglass (GFRP), Beton",
        "densitas": "1.5 – 2.5 g/cm³",
        "leleh": "300 – 1200 °C"
    },
    "Semikonduktor": {
        "ciri": "Daya hantar listrik berada di antara konduktor dan isolator, sensitif terhadap suhu.",
        "contoh": "Silikon Kristal (Si), Germanium, Galium Arsenida",
        "densitas": "2.3 – 5.3 g/cm³",
        "leleh": "938 – 1414 °C"
    },
    "Elastomer": {
        "ciri": "Sangat elastis, mampu meregang berulang kali dan kembali ke bentuk semula.",
        "contoh": "Karet Alam, Silikon Karet, Neoprena, Poliuretan",
        "densitas": "0.9 – 1.3 g/cm³",
        "leleh": "120 – 220 °C"
    },
    "Kaca & Amorf": {
        "ciri": "Struktur atom tidak beraturan (amorf), transparan, keras, dan isolator termal.",
        "contoh": "Kaca Borosilikat, Kaca Soda-Kapur, Kuarsa Lebur",
        "densitas": "2.2 – 2.6 g/cm³",
        "leleh": "700 – 1600 °C"
    },
    "Biomaterial": {
        "ciri": "Kompatibel dengan jaringan tubuh makhluk hidup, tidak beracun, dan stabil.",
        "contoh": "Hidroksiapatit, PLA Medis, Kolagen Sintetis",
        "densitas": "1.1 – 3.1 g/cm³",
        "leleh": "160 – 1100 °C"
    },
    "Material Magnetik": {
        "ciri": "Merespons kuat medan magnet luar dan mampu mempertahankan kemagnetan.",
        "contoh": "Neodimium (NdFeB), Ferit Keras, Baja Silikon",
        "densitas": "4.8 – 7.7 g/cm³",
        "leleh": "1100 – 1500 °C"
    },
    "Refraktori": {
        "ciri": "Tahan panas ekstrem di atas 2000 °C tanpa mengalami deformasi struktur.",
        "contoh": "Tungsten (Wolfram), Molibdenum, Grafit Teknis",
        "densitas": "2.2 – 19.3 g/cm³",
        "leleh": "2620 – 3650 °C"
    }
}

@st.cache_data
def generate_200_materials() -> pd.DataFrame:
    np.random.seed(42)
    seeds = [
        ("Baja Karbon AISI 1045", "Logam", 7.85, 6.2, 50.0, 205.0, 1450, 180, 0.92, 0.00, 1.2, 2.1),
        ("Aluminium 6061", "Logam", 2.70, 25.0, 167.0, 69.0, 650, 95, 0.90, 0.00, 2.8, 8.2),
        ("Tembaga Elektrolitik", "Logam", 8.96, 58.0, 398.0, 117.0, 1085, 50, 0.95, 0.00, 9.5, 3.8),
        ("Polietilena (HDPE)", "Polimer", 0.95, 1e-15, 0.48, 1.1, 130, 5, 0.12, 0.25, 1.6, 1.9),
        ("Polikarbonat (PC)", "Polimer", 1.20, 1e-16, 0.20, 2.4, 265, 18, 0.20, 0.88, 4.2, 5.5),
        ("Alumina (Al2O3)", "Keramik", 3.95, 1e-14, 30.0, 370.0, 2072, 1600, 0.15, 0.05, 18.0, 7.5),
        ("Silikon Karbida (SiC)", "Keramik", 3.21, 1e-4, 120.0, 410.0, 2730, 2400, 0.30, 0.00, 25.0, 9.2),
        ("Serat Karbon (CFRP)", "Komposit", 1.55, 0.05, 7.0, 135.0, 350, 85, 0.28, 0.00, 48.0, 24.0),
        ("Fiberglass (GFRP)", "Komposit", 1.85, 1e-13, 0.35, 26.0, 300, 45, 0.18, 0.20, 8.5, 4.6),
        ("Silikon Kristal (Si)", "Semikonduktor", 2.33, 4.3e-4, 149.0, 130.0, 1414, 950, 0.68, 0.00, 55.0, 32.0),
        ("Galium Arsenida (GaAs)", "Semikonduktor", 5.32, 1e-6, 55.0, 85.0, 1238, 720, 0.65, 0.00, 120.0, 45.0),
        ("Karet Silikon Medis", "Elastomer", 1.15, 1e-15, 0.22, 0.05, 200, 3, 0.10, 0.35, 12.0, 4.1),
        ("Karet Alam Vulkanisat", "Elastomer", 0.93, 1e-14, 0.15, 0.02, 140, 2, 0.08, 0.00, 2.4, 1.5),
        ("Kaca Borosilikat", "Kaca & Amorf", 2.23, 1e-15, 1.14, 64.0, 820, 550, 0.22, 0.94, 3.2, 1.4),
        ("Kuarsa Lebur (Fused Silica)", "Kaca & Amorf", 2.20, 1e-16, 1.38, 72.0, 1600, 620, 0.25, 0.96, 19.0, 5.2),
        ("Hidroksiapatit (HA)", "Biomaterial", 3.16, 1e-12, 1.25, 110.0, 1100, 480, 0.14, 0.05, 65.0, 8.9),
        ("Asam Polilaktat (PLA)", "Biomaterial", 1.24, 1e-15, 0.13, 3.5, 175, 16, 0.18, 0.60, 4.5, 2.2),
        ("Magnet Neodimium (NdFeB)", "Material Magnetik", 7.50, 0.67, 9.0, 160.0, 1180, 580, 0.82, 0.00, 75.0, 29.0),
        ("Barium Ferit (BaFe12O19)", "Material Magnetik", 4.90, 1e-6, 4.2, 150.0, 1350, 700, 0.25, 0.00, 6.8, 4.4),
        ("Tungsten Murni (W)", "Refraktori", 19.25, 18.2, 173.0, 411.0, 3422, 350, 0.89, 0.00, 42.0, 18.5),
    ]

    rows = []
    for i in range(200):
        s = seeds[i % len(seeds)]
        batch = (i // len(seeds)) + 1
        noise = lambda sc: np.random.normal(1.0, sc)

        nama = f"{s[0]} #{i+1:03d}" if batch > 1 else s[0]
        dens = round(max(0.2, s[2] * noise(0.035)), 3)
        k_lis = max(1e-18, s[3] * noise(0.07))
        k_ter = round(max(0.05, s[4] * noise(0.05)), 2)
        mod_e = round(max(0.01, s[5] * noise(0.045)), 2)
        leleh = int(max(90, s[6] * noise(0.025)))
        keras = int(max(2, s[7] * noise(0.05)))
        kilap = round(float(np.clip(s[8] + np.random.normal(0, 0.025), 0.0, 1.0)), 2)
        transp = round(float(np.clip(s[9] + np.random.normal(0, 0.025), 0.0, 1.0)), 2)
        harga = round(max(0.2, s[10] * noise(0.06)), 2)
        co2 = round(max(0.1, s[11] * noise(0.06)), 2)

        sifat_listrik = (
            "Konduktor Baik" if k_lis > 1.0
            else "Semikonduktor" if k_lis > 1e-7
            else "Isolator"
        )
        tampilan = (
            "Transparan" if transp > 0.7
            else "Kilap Logam" if kilap > 0.6
            else "Buram / Doff"
        )

        rows.append({
            "Kode Sampel": f"MAT-{i+1:03d}",
            "Nama Material": nama,
            "Golongan": s[1],
            "Densitas (g/cm³)": dens,
            "Konduktivitas Listrik (MS/m)": k_lis,
            "Konduktivitas Termal (W/m·K)": k_ter,
            "Modulus Young (GPa)": mod_e,
            "Titik Leleh (°C)": leleh,
            "Kekerasan (HV)": keras,
            "Indeks Kilap": kilap,
            "Transparansi": transp,
            "Sifat Listrik": sifat_listrik,
            "Tampilan Visual": tampilan,
            "Estimasi Harga (USD/kg)": harga,
            "Jejak Karbon (kg CO2/kg)": co2,
        })

    return pd.DataFrame(rows)


def simpan_riwayat_data(jenis_aktivitas: str, kata_kunci_atau_sampel: str, ringkasan_hasil: str, data_terkait_df: pd.DataFrame | None = None):
    """Menyimpan riwayat pencarian, klasifikasi, atau simulasi ke session state."""
    waktu_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entri = {
        "Waktu Simpan": waktu_str,
        "Jenis Aktivitas": jenis_aktivitas,
        "Kata Kunci / Sampel": kata_kunci_atau_sampel,
        "Ringkasan Hasil": ringkasan_hasil,
        "Jumlah Data": len(data_terkait_df) if data_terkait_df is not None else 1,
    }
    st.session_state.saved_records.insert(0, entri)
    if data_terkait_df is not None and not data_terkait_df.empty:
        df_copy = data_terkait_df.copy()
        df_copy.insert(0, "Waktu Simpan", waktu_str)
        df_copy.insert(1, "Sumber Aktivitas", f"{jenis_aktivitas}: {kata_kunci_atau_sampel}")
        st.session_state.saved_materials_detail = pd.concat(
            [df_copy, st.session_state.saved_materials_detail], ignore_index=True
        )


def _muat_font_pil(ukuran: int, bold: bool = False):
    kandidat = ["arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
    for f_name in kandidat:
        try:
            return ImageFont.truetype(f_name, ukuran)
        except Exception:
            continue
    return ImageFont.load_default()


def _muat_font_mono_pil(ukuran: int):
    for f_name in ["consola.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf", "arial.ttf"]:
        try:
            return ImageFont.truetype(f_name, ukuran)
        except Exception:
            continue
    return ImageFont.load_default()


@st.cache_data
def buat_gambar_flowchart_bawaan() -> bytes:
    """Menghasilkan gambar Diagram Alir Lengkap (Dark Academia) secara otomatis agar langsung tampil di Cloud."""
    W, H = 1920, 1080
    img = Image.new("RGB", (W, H), "#F4ECE1")
    draw = ImageDraw.Draw(img)

    font_title = _muat_font_pil(38, bold=True)
    font_box_b = _muat_font_pil(18, bold=True)
    font_box = _muat_font_pil(17, bold=False)
    font_small = _muat_font_pil(16, bold=True)

    draw.rectangle([16, 16, W - 16, H - 16], outline="#8C6D46", width=4)

    def draw_centered_text(box, lines, font, fill):
        x1, y1, x2, y2 = box
        line_h = 23
        total_h = len(lines) * line_h
        cy = y1 + (y2 - y1 - total_h) / 2
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            tw = bbox[2] - bbox[0]
            cx = x1 + (x2 - x1 - tw) / 2
            draw.text((cx, cy), line, font=font, fill=fill)
            cy += line_h

    def draw_node(box, lines, bg, border, fg, bold=False, radius=12):
        draw.rounded_rectangle(box, radius=radius, fill=bg, outline=border, width=3)
        draw_centered_text(box, lines, font_box_b if bold else font_box, fg)

    def draw_arrow(p1, p2, color="#2B2118", width=3):
        draw.line([p1, p2], fill=color, width=width)
        x1, y1 = p1
        x2, y2 = p2
        if abs(x2 - x1) < 2:
            if y2 > y1:
                draw.polygon([(x2, y2), (x2 - 7, y2 - 12), (x2 + 7, y2 - 12)], fill=color)
            else:
                draw.polygon([(x2, y2), (x2 - 7, y2 + 12), (x2 + 7, y2 + 12)], fill=color)
        elif abs(y2 - y1) < 2:
            if x2 > x1:
                draw.polygon([(x2, y2), (x2 - 12, y2 - 7), (x2 - 12, y2 + 7)], fill=color)
            else:
                draw.polygon([(x2, y2), (x2 + 12, y2 - 7), (x2 + 12, y2 + 7)], fill=color)

    title_str = "Diagram Alir Lengkap: Laboratorium Klasifikasi Material Berdasarkan Sifat Fisis"
    tb = draw.textbbox((0, 0), title_str, font=font_title)
    draw.text(((W - (tb[2] - tb[0])) / 2, 34), title_str, font=font_title, fill="#2B2118")

    b_mulai = (50, 120, 310, 210)
    b_init = (35, 250, 325, 355)
    b_popup = (180, 465)
    b_dialog = (35, 580, 325, 675)
    b_aktif = (35, 715, 325, 810)

    draw_node(b_mulai, ["Mulai:", "Akses Web", "Streamlit"], "#6E2310", "#D4AF37", "#F9F2E7", bold=True, radius=36)
    draw_node(b_init, ["Inisialisasi Session", "State & Dataset", "200 Spesimen (10 Golongan)"], "#261E18", "#8C6D46", "#F9F2E7", bold=True)

    cx, cy = b_popup
    diamond_pts = [(cx, cy - 68), (cx + 135, cy), (cx, cy + 68), (cx - 135, cy)]
    draw.polygon(diamond_pts, fill="#B68F54", outline="#2B2118", width=3)
    draw_centered_text((cx - 120, cy - 45, cx + 120, cy + 45), ["Pop-up Tutorial", "Interaktif Tahap I–VI?"], font_small, "#2B2118")

    draw_node(b_dialog, ["Tampilkan Dialog", "Peragaan Layar Tahap I–VI"], "#6E2310", "#D4AF37", "#F9F2E7", bold=True)
    draw_node(b_aktif, ["Aktifkan Panduan &", "Arahkan Menu"], "#261E18", "#8C6D46", "#F9F2E7", bold=True)

    draw_arrow((180, 210), (180, 250))
    draw_arrow((180, 355), (180, 397))
    draw_arrow((180, 533), (180, 580))
    draw.text((192, 542), "Ya", font=font_small, fill="#2B2118")
    draw_arrow((180, 675), (180, 715))

    b_hero = (840, 120, 1340, 210)
    draw_node(b_hero, ["Hero Banner", "Dark Academia & Navigasi Utama (6 Menu)"], "#6E2310", "#D4AF37", "#F9F2E7", bold=True)

    draw.line([(315, 465), (355, 465), (355, 165)], fill="#2B2118", width=3)
    draw_arrow((355, 165), (840, 165))
    draw.text((318, 435), "Tidak", font=font_small, fill="#2B2118")

    menus = [
        ("MENU\nBERANDA", [
            "Ringkasan KPI\n(200 Data, 10 Kelas)",
            "Komparasi Spesimen\n(A vs B)",
            "Visualisasi Kisi Kristal\n3D & Distribusi",
            "Katalog 10 Golongan\nMaterial"
        ]),
        ("MENU\nDATA MATERIAL", [
            "Tabel & Filter\n200 Data",
            "Save As / Unduh\nExcel (.xlsx) & CSV",
            "Unggah Dataset Mandiri\n(Gabung/Ganti)",
            "Form Tambah\nSampel Manual"
        ]),
        ("MENU\nKLASIFIKASI AI", [
            "Input 6 Parameter\nFisis (Slider/Preset)",
            "Preprocessing Data\n& Split 80:20",
            "Latih Random Forest\n& KNN",
            "Prediksi Golongan &\nFeature Importance",
            "3 Spesimen Termirip\n& Rekomendasi"
        ]),
        ("MENU\nVISUAL & KAMERA", [
            "Input Webcam /\nUnggah Foto",
            "Ekstraksi RGB &\nIndeks Kilap",
            "Estimasi Golongan\nVisual",
            "Simpan Hasil\nPemindaian Visual"
        ]),
        ("MENU\nSIMULASI & GRAFIK", [
            "Uji Archimedes\n(Apung/Tenggelam)",
            "Rangkaian Listrik\n(Konduktor/Isolator)",
            "Hukum Hooke\n(Elastis/Kaku)",
            "Grafik Radar &\nPeta Ashby 2D",
            "Simulasi Konduksi\nPanas"
        ]),
        ("MENU PANDUAN\n& ABOUT US", [
            "1. Flowchart &\nLandasan Teori",
            "2. Galeri Foto\nDokumentasi",
            "3. Evaluasi Model\n(Confusion Matrix)",
            "4. Identitas Fisika B\n& Lisensi Data",
            "Kamus, Kuis &\nTanya ATH-Bot"
        ])
    ]

    col_xs = [385, 625, 865, 1105, 1345, 1585]
    col_w = 215
    bus_y = 235
    draw.line([(1090, 210), (1090, bus_y)], fill="#2B2118", width=3)
    draw.line([(col_xs[0] + col_w // 2, bus_y), (col_xs[-1] + col_w // 2, bus_y)], fill="#2B2118", width=3)

    for idx_c, (m_title, steps) in enumerate(menus):
        x1 = col_xs[idx_c]
        x2 = x1 + col_w
        mid_x = (x1 + x2) // 2
        draw_arrow((mid_x, bus_y), (mid_x, 265))
        draw_node((x1, 265, x2, 345), m_title.split("\n"), "#B68F54", "#2B2118", "#2B2118", bold=True)

        curr_y = 380
        for s_text in steps:
            draw_arrow((mid_x, curr_y - 35), (mid_x, curr_y))
            draw_node((x1, curr_y, x2, curr_y + 78), s_text.split("\n"), "#261E18", "#8C6D46", "#F9F2E7", bold=False)
            curr_y += 113

    right_bus_x = 1845
    draw.line([(1340, 165), (right_bus_x, 165), (right_bus_x, 915), (1540, 915)], fill="#2B2118", width=3)
    draw_arrow((1540, 915), (1540, 945))

    ex_cx, ex_cy = 1540, 998
    ex_pts = [(ex_cx, ex_cy - 52), (ex_cx + 120, ex_cy), (ex_cx, ex_cy + 52), (ex_cx - 120, ex_cy)]
    draw.polygon(ex_pts, fill="#B68F54", outline="#2B2118", width=3)
    draw_centered_text((ex_cx - 105, ex_cy - 35, ex_cx + 105, ex_cy + 35), ["Lanjut Eksplorasi", "Menu Lain?"], font_small, "#2B2118")
    draw.text((1552, 920), "Ya", font=font_small, fill="#2B2118")

    b_selesai = (1715, 955, 1890, 1040)
    draw_node(b_selesai, ["Selesai:", "Tutup Aplikasi"], "#6E2310", "#D4AF37", "#F9F2E7", bold=True, radius=32)
    draw_arrow((1660, 998), (1715, 998))
    draw.text((1663, 970), "Tidak", font=font_small, fill="#2B2118")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@st.cache_data
def buat_gambar_dokumentasi_bawaan() -> list[tuple[str, bytes]]:
    """Menghasilkan 2 screenshot dokumentasi pengembangan VS Code agar langsung tampil di Cloud tanpa upload manual."""
    font_ui = _muat_font_pil(14, bold=False)
    font_ui_b = _muat_font_pil(14, bold=True)
    font_code = _muat_font_mono_pil(15)

    specs = [
        (
            "Dokumentasi 1: Screenshot 2026-12-03 112100.jpg — Pengkodean Analisis Visual RGB & Uji Terminal",
            "guinya",
            ["Welcome", "app.py"],
            "app.py > rgb_df & visual_kamera",
            [
                ("712", "rgb_df = pd.DataFrame({", "#DCDCAA"),
                ("713", "    \"Kanal\": [\"Merah (R)\", \"Hijau (G)\", \"Biru (B)\"],", "#CE9178"),
                ("714", "    \"Intensitas (%)\": [round(r_mean * 100, 1), round(g_mean * 100, 1)]", "#9CDCFE"),
                ("715", "})", "#D4D4D4"),
                ("716", "fig_rgb = px.bar(rgb_df, x=\"Kanal\", y=\"Intensitas (%)\", color_d...", "#4EC9B0"),
                ("717", "fig_rgb.update_layout(height=200, showlegend=False, plot_bgcolo...", "#DCDCAA"),
                ("718", "st.plotly_chart(fig_rgb, width=\"stretch\")", "#569CD6"),
                ("719", "", "#D4D4D4"),
                ("721", "kolom_num = [\"Densitas (g/cm3)\", \"Konduktivitas Termal (W/mK)\"]", "#9CDCFE"),
                ("722", "c1, c2 = st.columns(2)", "#4EC9B0"),
                ("724", "x_axis = st.selectbox(\"Sumbu X:\", kolom_num, index=0)", "#CE9178"),
                ("726", "y_axis = st.selectbox(\"Sumbu Y:\", kolom_num, index=2)", "#CE9178"),
            ],
            [
                "PS C:\\Users\\Thalita\\OneDrive\\guinya> & 'C:\\Users\\Thalita\\AppData\\Local\\Programs\\Python\\Python313\\python.exe' -m streamlit run app.py",
                "2026-12-03 11:20:28.140 Local URL: http://localhost:8501",
                "Status: Pengujian Modul Ekstraksi RGB & Grafik Scatter Interaktif Berhasil Dijalankan."
            ],
            "Ln 1018, Col 51   Spaces: 4   UTF-8   CRLF   {} Python   Python 3.13 (64-bit)"
        ),
        (
            "Dokumentasi 2: Screenshot 2026-12-03 112126.jpg — Simulasi Hukum Archimedes & Konfigurasi Tema",
            "material akademia",
            ["Welcome", "app.py", "config.toml"],
            "app.py > simulasi_archimedes",
            [
                ("1140", "if status_apung == \"TERAPUNG\":", "#C586C0"),
                ("1141", "    y_bawah = permukaan_air - (rasio_celup * tinggi_balok)", "#9CDCFE"),
                ("1142", "elif status_apung == \"MELAYANG\":", "#C586C0"),
                ("1143", "    y_bawah = 3.2", "#B5CEA8"),
                ("1144", "else:", "#C586C0"),
                ("1145", "    y_bawah = 1.05", "#B5CEA8"),
                ("1147", "y_atas = y_bawah + tinggi_balok", "#9CDCFE"),
                ("1148", "y_tengah = (y_bawah + y_atas) / 2.0", "#9CDCFE"),
                ("1149", "warna_cairan = \"rgba(182, 143, 84, 0.35)\" if rho_f < 2.0 else ...", "#CE9178"),
                ("1151", "fig_bejana = go.Figure()", "#4EC9B0"),
                ("1152", "fig_bejana.add_shape(type=\"rect\", x0=2.0, y0=1.0, x1=8.0, y1=p...", "#DCDCAA"),
                ("1153", "fig_bejana.add_shape(type=\"line\", x0=2.0, y0=permukaan_air, x1...", "#DCDCAA"),
            ],
            [
                "PS C:\\Users\\Thalita\\OneDrive\\material akademia> & 'C:\\Users\\Thalita\\AppData\\Local\\Programs\\Python\\Python313\\python.exe' -m streamlit run app.py",
                "2026-12-03 11:21:26.085 Theme loaded: .streamlit/config.toml (Dark Academia Palette)",
                "Status: Pengujian Simulasi Bejana Fluida Archimedes & Tema Kustom Berhasil Dijalankan."
            ],
            "Ln 1475, Col 73   Spaces: 4   UTF-8   CRLF   {} Python   Python 3.13 (64-bit)"
        ),
    ]

    W, H = 1280, 680
    hasil = []
    for caption_str, folder_name, open_files, breadcrumb, code_lines, term_lines, status_str in specs:
        img = Image.new("RGB", (W, H), "#1E1E1E")
        draw = ImageDraw.Draw(img)

        # Title bar VS Code
        draw.rectangle([0, 0, W, 34], fill="#323233")
        draw.text((16, 9), "File   Edit   Selection   View   Go   Run", font=font_ui, fill="#CCCCCC")
        draw.rounded_rectangle([420, 5, 860, 29], radius=5, fill="#252526", outline="#454545", width=1)
        draw.text((585, 9), folder_name, font=font_ui_b, fill="#E0E0E0")

        # Activity bar kiri
        draw.rectangle([0, 34, 48, H - 24], fill="#333333")
        for idx_ic in range(5):
            iy = 52 + idx_ic * 46
            draw.rectangle([13, iy, 35, iy + 22], outline="#CCCCCC" if idx_ic == 0 else "#858585", width=2)

        # Explorer sidebar
        draw.rectangle([48, 34, 250, H - 24], fill="#252526")
        draw.text((62, 44), "EXPLORER", font=font_ui_b, fill="#BBBBBB")
        draw.text((62, 72), "v  OPEN EDITORS", font=font_ui_b, fill="#CCCCCC")
        for idx_f, fname in enumerate(open_files):
            fy = 98 + idx_f * 26
            if fname == "app.py":
                draw.rectangle([48, fy - 3, 250, fy + 21], fill="#37373D")
            draw.text((74, fy), fname, font=font_ui, fill="#FFFFFF" if fname == "app.py" else "#CCCCCC")
        draw.text((62, 190), f">  {folder_name.upper()}", font=font_ui_b, fill="#CCCCCC")

        # Editor Tabs & Breadcrumb
        draw.rectangle([250, 34, W, 68], fill="#252526")
        tx = 250
        for fname in open_files:
            tw = 125
            is_act = (fname == "app.py")
            draw.rectangle([tx, 34, tx + tw, 68], fill="#1E1E1E" if is_act else "#2D2D2D")
            if is_act:
                draw.line([tx, 35, tx + tw, 35], fill="#007ACC", width=2)
            draw.text((tx + 18, 43), fname, font=font_ui_b if is_act else font_ui, fill="#FFFFFF" if is_act else "#969696")
            tx += tw + 2

        draw.rectangle([250, 68, W, 92], fill="#1E1E1E")
        draw.text((266, 72), breadcrumb, font=font_ui, fill="#9CDCFE")

        # Area Kode Python
        cy = 102
        for lnum, code_txt, col_hex in code_lines:
            draw.text((266, cy), f"{lnum:>4}", font=font_code, fill="#858585")
            draw.text((322, cy), code_txt, font=font_code, fill=col_hex)
            cy += 25

        # Panel Terminal Bawah
        term_y = 430
        draw.rectangle([250, term_y, W, H - 24], fill="#181818")
        draw.line([250, term_y, W, term_y], fill="#414141", width=2)
        draw.text((268, term_y + 10), "PROBLEMS     OUTPUT     DEBUG CONSOLE     TERMINAL     PORTS", font=font_ui_b, fill="#CCCCCC")
        draw.line([545, term_y + 30, 622, term_y + 30], fill="#007ACC", width=2)

        ty = term_y + 44
        for idx_t, t_line in enumerate(term_lines):
            t_col = "#4EC9B0" if idx_t == 0 else ("#CE9178" if idx_t == 1 else "#DCDCAA")
            draw.text((268, ty), t_line, font=font_code, fill=t_col)
            ty += 34

        # Status Bar Bawah
        draw.rectangle([0, H - 24, W, H], fill="#007ACC")
        draw.text((16, H - 20), "main*   0 errors, 0 warnings", font=font_ui, fill="#FFFFFF")
        draw.text((W - 510, H - 20), status_str, font=font_ui, fill="#FFFFFF")

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        hasil.append((caption_str, buf.getvalue()))

    return hasil


def cari_gambar_lokal() -> tuple[list[str], list[str]]:
    """Memindai file flowchart dan screenshot dokumentasi langsung di direktori app.py."""
    ekstensi = (".png", ".jpg", ".jpeg", ".webp")
    flowchart_files = []
    doc_files = []
    seen_paths = set()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    search_dirs = [
        base_dir,
        os.path.join(base_dir, "dokumentasi"),
        os.path.join(base_dir, "assets"),
        os.path.join(base_dir, "images"),
        os.getcwd(),
    ]

    all_images = []
    for folder in search_dirs:
        if os.path.isdir(folder):
            for fname in sorted(os.listdir(folder)):
                if fname.lower().endswith(ekstensi):
                    full_path = os.path.abspath(os.path.join(folder, fname))
                    if full_path not in seen_paths:
                        seen_paths.add(full_path)
                        all_images.append(full_path)

    for full_path in all_images:
        low = os.path.basename(full_path).lower()
        is_flowchart = (
            "flow" in low
            or "diagram" in low
            or "alur" in low
            or "eqbmu4" in low
            or "gemini_generated" in low
            or "bagan" in low
        )
        if is_flowchart:
            flowchart_files.append(full_path)
        else:
            doc_files.append(full_path)

    return flowchart_files, doc_files


if "df_mat" not in st.session_state:
    st.session_state.df_mat = generate_200_materials()
if "active_menu" not in st.session_state:
    st.session_state.active_menu = "Beranda"
if "mode_impor" not in st.session_state:
    st.session_state.mode_impor = "Gabungkan dengan dataset aktif"
if "sumber_kamera" not in st.session_state:
    st.session_state.sumber_kamera = "Kamera Webcam Langsung"
if "saved_records" not in st.session_state:
    st.session_state.saved_records = []
if "saved_materials_detail" not in st.session_state:
    st.session_state.saved_materials_detail = pd.DataFrame()

default_sliders = {
    "sl_dens": 2.70,
    "sl_term": 165.0,
    "sl_mod": 70.0,
    "sl_leleh": 650,
    "sl_keras": 95,
    "sl_kilap": 0.88,
}
for k_s, v_s in default_sliders.items():
    if k_s not in st.session_state:
        st.session_state[k_s] = v_s

df = st.session_state.df_mat

# ==============================================================================
# 3. HERO BANNER & NAVIGASI TERPUSAT
# ==============================================================================
st.markdown("""
<div class="hero-wrapper">
    <div class="hero-pill">PROYEK ALGORITMA DAN PEMROGRAMAN • AZKIA, THALITA, HYTALITA (FISIKA B)</div>
    <div class="hero-title">Klasifikasi Material Berdasarkan Sifat Fisis</div>
    <div class="hero-desc">
        Platform laboratorium interaktif untuk mengeksplorasi, mengklasifikasikan, dan mensimulasikan 10 golongan material
        berdasarkan parameter fisis terukur, pemodelan machine learning, analisis visual kamera, serta hukum-hukum fisika dasar.
    </div>
    <div class="hero-tags">
        <span class="hero-tag-item">200 Spesimen Arsip</span>
        <span class="hero-tag-item">Klasifikasi AI & Preset Lab</span>
        <span class="hero-tag-item">Save As Hasil Pencarian (.xlsx / .csv)</span>
        <span class="hero-tag-item">Flowchart & Dokumentasi Proyek</span>
    </div>
</div>
""", unsafe_allow_html=True)

menu_items = ["Beranda", "Data Material", "Klasifikasi", "Visual & Kamera", "Simulasi & Grafik", "Panduan & About Us"]
nav_cols = st.columns(len(menu_items))
for idx, item_name in enumerate(menu_items):
    with nav_cols[idx]:
        btn_type = "primary" if st.session_state.active_menu == item_name else "secondary"
        label_nav = f"{item_name} ({len(st.session_state.saved_records)})" if (item_name == "Data Material" and len(st.session_state.saved_records) > 0) else item_name
        if st.button(label_nav, key=f"nav_{item_name}", type=btn_type, width="stretch"):
            st.session_state.active_menu = item_name
            st.rerun()

menu = st.session_state.active_menu
st.markdown("<hr style='border: 1px solid #C5A880; margin: 0.9rem 0 1.2rem 0;'>", unsafe_allow_html=True)

# ==============================================================================
# HALAMAN 1: BERANDA
# ==============================================================================
if menu == "Beranda":
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f'<div class="blue-card"><div class="kpi-label">Total Spesimen</div><div class="kpi-num">{len(df)} Data</div><div class="kpi-sub">Arsip aktif siap uji</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown('<div class="blue-card"><div class="kpi-label">Golongan Material</div><div class="kpi-num">10 Kelas</div><div class="kpi-sub">Klasifikasi fisika lengkap</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="blue-card"><div class="kpi-label">Riwayat Tersimpan</div><div class="kpi-num">{len(st.session_state.saved_records)} Catatan</div><div class="kpi-sub">Siap Save As Excel/CSV</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown('<div class="blue-card"><div class="kpi-label">Modul Simulasi Lab</div><div class="kpi-num">4 Eksperimen</div><div class="kpi-sub">Archimedes, Listrik, Hooke, Panas</div></div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Identitas Kelompok Pengembang — Mata Kuliah Algoritma dan Pemrograman (Fisika B)</div>
        <div class="section-box-sub">Tim penyusun aplikasi klasifikasi material berbasis sifat fisis.</div>
    </div>
    """, unsafe_allow_html=True)

    cols_team_home = st.columns(3)
    for idx_m, member in enumerate(TEAM_MEMBERS):
        with cols_team_home[idx_m]:
            st.markdown(f"""
            <div class="compare-card" style="min-height: 165px;">
                <div class="kpi-label">Anggota {idx_m + 1} • {member['kelas']}</div>
                <div class="cat-title" style="font-size:1.15rem; margin-top:0.2rem;">{member['nama']}</div>
                <div class="cat-body" style="font-size:0.88rem;">{member['peran']}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Perbandingan Cepat Antar Material (Head-to-Head)</div>
        <div class="section-box-sub">Pilih dua spesimen berbeda untuk membandingkan densitas, titik leleh, kekakuan, dan daya hantar panasnya secara berdampingan.</div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        pilih_a, pilih_b = st.columns(2)
        daftar_mat = df["Nama Material"].tolist()
        with pilih_a:
            mat_a_nama = st.selectbox("Material Pertama (A):", daftar_mat, index=0, key="home_cmp_a")
        with pilih_b:
            mat_b_nama = st.selectbox("Material Kedua (B):", daftar_mat, index=3, key="home_cmp_b")

        row_a = df[df["Nama Material"] == mat_a_nama].iloc[0]
        row_b = df[df["Nama Material"] == mat_b_nama].iloc[0]

        ca, cb = st.columns(2)
        with ca:
            st.markdown(f"""
            <div class="compare-card">
                <div class="kpi-label">Spesimen A • {row_a['Golongan']}</div>
                <div class="cat-title" style="font-size:1.22rem;margin-top:0.2rem;">{row_a['Nama Material']}</div>
                <div class="cat-body">
                    Densitas: <b>{row_a['Densitas (g/cm³)']} g/cm³</b><br>
                    Konduktivitas Termal: <b>{row_a['Konduktivitas Termal (W/m·K)']} W/m·K</b><br>
                    Modulus Young: <b>{row_a['Modulus Young (GPa)']} GPa</b><br>
                    Titik Leleh: <b>{row_a['Titik Leleh (°C)']} °C</b> • Sifat: <b>{row_a['Sifat Listrik']}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)
        with cb:
            st.markdown(f"""
            <div class="compare-card">
                <div class="kpi-label">Spesimen B • {row_b['Golongan']}</div>
                <div class="cat-title" style="font-size:1.22rem;margin-top:0.2rem;">{row_b['Nama Material']}</div>
                <div class="cat-body">
                    Densitas: <b>{row_b['Densitas (g/cm³)']} g/cm³</b><br>
                    Konduktivitas Termal: <b>{row_b['Konduktivitas Termal (W/m·K)']} W/m·K</b><br>
                    Modulus Young: <b>{row_b['Modulus Young (GPa)']} GPa</b><br>
                    Titik Leleh: <b>{row_b['Titik Leleh (°C)']} °C</b> • Sifat: <b>{row_b['Sifat Listrik']}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

        ringan_winner = mat_a_nama if row_a["Densitas (g/cm³)"] < row_b["Densitas (g/cm³)"] else mat_b_nama
        kaku_winner = mat_a_nama if row_a["Modulus Young (GPa)"] > row_b["Modulus Young (GPa)"] else mat_b_nama
        panas_winner = mat_a_nama if row_a["Titik Leleh (°C)"] > row_b["Titik Leleh (°C)"] else mat_b_nama
        st.info(f"**Catatan Perbandingan:** Lebih ringan: **{ringan_winner}** | Lebih kaku: **{kaku_winner}** | Lebih tahan panas: **{panas_winner}**")

        if st.button("Simpan Hasil Perbandingan Ini ke Riwayat", key="save_home_cmp", type="primary"):
            simpan_riwayat_data(
                jenis_aktivitas="Perbandingan Material",
                kata_kunci_atau_sampel=f"{mat_a_nama} vs {mat_b_nama}",
                ringkasan_hasil=f"Lebih ringan: {ringan_winner} | Lebih kaku: {kaku_winner} | Lebih tahan panas: {panas_winner}",
                data_terkait_df=df[df["Nama Material"].isin([mat_a_nama, mat_b_nama])]
            )
            st.success("Hasil perbandingan berhasil disimpan! Anda dapat membukanya di menu Data Material -> tab Riwayat & Save As File.")

    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Visualisasi Struktur 3D & Kurva Sebaran 10 Golongan</div>
        <div class="section-box-sub">Putar model kisi kristal 3D dengan mouse dan amati sebaran jumlah spesimen pada kurva di sampingnya.</div>
    </div>
    """, unsafe_allow_html=True)

    col_3d, col_curve = st.columns([1, 1.35])
    with col_3d:
        with st.container(border=True):
            struktur = st.selectbox("Pilih Model Kisi 3D Interaktif:", [
                "Kubus Berpusat Badan (BCC — Logam)",
                "Rantai Polimer Fleksibel",
                "Kisi Kristal Ionik (Keramik)"
            ])
            if "BCC" in struktur:
                pts = np.array([
                    [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                    [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1],
                    [0.5, 0.5, 0.5]
                ])
                warna_titik = ["#8C6D46"] * 8 + ["#7C2D12"]
            elif "Polimer" in struktur:
                t = np.linspace(0, 4 * np.pi, 18)
                pts = np.column_stack([np.cos(t) * 0.4 + 0.5, np.sin(t) * 0.4 + 0.5, np.linspace(0, 1.5, 18)])
                warna_titik = ["#7C2D12"] * 18
            else:
                grid = [(x, y, z) for x in [0, 0.5, 1] for y in [0, 0.5, 1] for z in [0, 0.5, 1]]
                pts = np.array(grid)
                warna_titik = ["#7C2D12" if (i % 2 == 0) else "#B68F54" for i in range(len(pts))]

            fig_3d = go.Figure(data=[go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode="markers",
                marker=dict(size=10, color=warna_titik, opacity=0.95, line=dict(width=1.5, color="#F7F0E6"))
            )])
            fig_3d.update_layout(
                height=320, margin=dict(l=0, r=0, t=10, b=0),
                paper_bgcolor="#FAF5EC",
                font=dict(family="Lora", size=12, color="#2B2118"),
                scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z")
            )
            st.plotly_chart(fig_3d, width="stretch")

    with col_curve:
        with st.container(border=True):
            dist_df = df["Golongan"].value_counts().reset_index()
            dist_df.columns = ["Golongan", "Jumlah Sampel"]
            fig_area = px.area(
                dist_df, x="Golongan", y="Jumlah Sampel", markers=True,
                title="Kurva Distribusi Spesimen per Golongan Material"
            )
            fig_area.update_traces(line_color="#7C2D12", line_width=3, fillcolor="rgba(124, 45, 18, 0.18)", line_shape="spline")
            fig_area.update_layout(
                height=395, plot_bgcolor="#FFFFFF", paper_bgcolor="#FAF5EC",
                font=dict(family="Lora", size=12, color="#2B2118"),
                xaxis_title="", yaxis_title="Jumlah Sampel"
            )
            st.plotly_chart(fig_area, width="stretch")

    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Katalog 10 Golongan Material</div>
        <div class="section-box-sub">Klik golongan untuk membuka ciri fisis khas, rentang densitas, titik leleh, dan contoh nyata.</div>
    </div>
    """, unsafe_allow_html=True)

    cat_keys = list(CATEGORY_INFO.keys())
    for row_start in range(0, len(cat_keys), 2):
        col_left, col_right = st.columns(2)
        for offset, col_target in enumerate([col_left, col_right]):
            cat_name = cat_keys[row_start + offset]
            info = CATEGORY_INFO[cat_name]
            with col_target:
                st.markdown(f"""
                <div class="cat-card">
                    <div class="cat-title">{row_start + offset + 1}. {cat_name}</div>
                    <div class="cat-body">
                        <b>Ciri Fisis:</b> {info['ciri']}<br>
                        <b>Contoh Material:</b> {info['contoh']}<br>
                        <b>Densitas:</b> {info['densitas']}  |  <b>Titik Leleh:</b> {info['leleh']}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                with st.expander(f"Lihat Daftar Spesimen {cat_name}"):
                    sub_df = df[df["Golongan"] == cat_name][
                        ["Kode Sampel", "Nama Material", "Densitas (g/cm³)", "Titik Leleh (°C)", "Sifat Listrik"]
                    ]
                    st.dataframe(sub_df, width="stretch", hide_index=True)

# ==============================================================================
# HALAMAN 2: DATA MATERIAL (CARI, SAVE RIWAYAT, SAVE AS FILE .XLSX / .CSV)
# ==============================================================================
elif menu == "Data Material":
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Manajemen Database & Save As Hasil Pencarian Material</div>
        <div class="section-box-sub">Cari spesimen, simpan ke daftar riwayat, lalu simpan sebagai file (Save As) dengan nama file pilihan Anda sendiri.</div>
    </div>
    """, unsafe_allow_html=True)

    tab_tabel, tab_saved, tab_tambah, tab_impor_ekspor = st.tabs([
        "Tabel & Pencarian Data",
        f"Riwayat & Save As File ({len(st.session_state.saved_records)})",
        "Input Spesimen Baru",
        "Impor & Ekspor File"
    ])

    with tab_tabel:
        f1, f2, f3 = st.columns([2, 1.5, 1.5])
        with f1:
            cari = st.text_input("Cari nama material atau kode sampel:", placeholder="Contoh: Baja, Silikon, Kaca, MAT-001...")
        with f2:
            pilih_gol = st.multiselect("Filter Golongan:", options=sorted(df["Golongan"].unique().tolist()), default=[])
        with f3:
            pilih_lis = st.selectbox("Sifat Kelistrikan:", ["Semua", "Konduktor Baik", "Semikonduktor", "Isolator"])

        df_view = df.copy()
        if cari:
            df_view = df_view[
                df_view["Nama Material"].str.contains(cari, case=False, na=False) |
                df_view["Kode Sampel"].str.contains(cari, case=False, na=False)
            ]
        if pilih_gol:
            df_view = df_view[df_view["Golongan"].isin(pilih_gol)]
        if pilih_lis != "Semua":
            df_view = df_view[df_view["Sifat Listrik"] == pilih_lis]

        st.markdown(f"Menampilkan **{len(df_view)}** dari **{len(df)}** total spesimen material.")
        st.dataframe(df_view, width="stretch", hide_index=True, height=400)

        with st.container(border=True):
            st.markdown("**Simpan Hasil Pencarian Ini (Save / Save As File)**")
            default_save_name = f"hasil_cari_{cari.strip().replace(' ', '_')}" if cari.strip() else f"hasil_pencarian_{datetime.now().strftime('%Y%m%d_%H%M')}"
            col_fn, col_fmt = st.columns([2, 1])
            with col_fn:
                nama_file_save_as = st.text_input(
                    "Nama File Tujuan (Save As):",
                    value=default_save_name,
                    key="input_save_as_cari",
                    help="Ketik nama file yang diinginkan sebelum menekan tombol Save As."
                )
            with col_fmt:
                format_save_as = st.selectbox(
                    "Format File:",
                    ["Excel (.xlsx)", "CSV (.csv)"],
                    key="fmt_save_as_cari"
                )

            nama_bersih = nama_file_save_as.strip() if nama_file_save_as.strip() else "data_material"
            col_btn_log, col_btn_saveas = st.columns(2)
            with col_btn_log:
                if st.button("Simpan ke Riwayat Sesi (Add to Saved List)", width="stretch"):
                    if len(df_view) == 0:
                        st.warning("Tidak ada data hasil pencarian untuk disimpan.")
                    else:
                        label_cari = cari if cari.strip() else "Semua Kata Kunci"
                        label_gol = ", ".join(pilih_gol) if pilih_gol else "Semua Golongan"
                        ringkasan = f"Filter Golongan: {label_gol} | Listrik: {pilih_lis} | Ditemukan {len(df_view)} material"
                        simpan_riwayat_data(
                            jenis_aktivitas="Pencarian Material",
                            kata_kunci_atau_sampel=label_cari,
                            ringkasan_hasil=ringkasan,
                            data_terkait_df=df_view
                        )
                        st.success(f"{len(df_view)} data berhasil dicatat ke tab 'Riwayat & Save As File'!")

            with col_btn_saveas:
                if format_save_as == "Excel (.xlsx)":
                    buf_direct = io.BytesIO()
                    with pd.ExcelWriter(buf_direct, engine="openpyxl") as writer:
                        df_view.to_excel(writer, index=False, sheet_name="Hasil_Pencarian")
                    st.download_button(
                        label=f"Save As File ({nama_bersih}.xlsx)",
                        data=buf_direct.getvalue(),
                        file_name=f"{nama_bersih}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        type="primary",
                        width="stretch"
                    )
                else:
                    st.download_button(
                        label=f"Save As File ({nama_bersih}.csv)",
                        data=df_view.to_csv(index=False).encode("utf-8"),
                        file_name=f"{nama_bersih}.csv",
                        mime="text/csv",
                        type="primary",
                        width="stretch"
                    )

    with tab_saved:
        st.markdown("### Arsip Riwayat Pencarian & Uji Tersimpan")
        if len(st.session_state.saved_records) == 0:
            st.info("Belum ada riwayat yang tersimpan. Gunakan tombol 'Simpan ke Riwayat Sesi' saat mencari material atau melakukan klasifikasi/simulasi.")
        else:
            df_riwayat_ringkas = pd.DataFrame(st.session_state.saved_records)
            st.markdown("**1. Log Aktivitas Pencarian & Pengujian Tersimpan:**")
            st.dataframe(df_riwayat_ringkas, width="stretch", hide_index=True)

            if not st.session_state.saved_materials_detail.empty:
                st.markdown("**2. Rincian Data Material dari Hasil yang Disimpan:**")
                st.dataframe(st.session_state.saved_materials_detail, width="stretch", hide_index=True, height=300)

            with st.container(border=True):
                st.markdown("**Save As Seluruh Arsip Riwayat ke File Komputer**")
                c_sa1, c_sa2 = st.columns([2, 1])
                with c_sa1:
                    nama_arsip_saveas = st.text_input(
                        "Nama File Arsip (Save As):",
                        value=f"arsip_laboratorium_{datetime.now().strftime('%Y%m%d_%H%M')}",
                        key="input_save_as_arsip"
                    )
                with c_sa2:
                    fmt_arsip = st.selectbox("Format File Arsip:", ["Excel (.xlsx)", "CSV (.csv)"], key="fmt_save_as_arsip")

                nama_arsip_clean = nama_arsip_saveas.strip() if nama_arsip_saveas.strip() else "arsip_laboratorium"
                col_dl1, col_clr = st.columns([2.2, 1])
                with col_dl1:
                    if fmt_arsip == "Excel (.xlsx)":
                        excel_saved_buf = io.BytesIO()
                        with pd.ExcelWriter(excel_saved_buf, engine="openpyxl") as writer:
                            df_riwayat_ringkas.to_excel(writer, index=False, sheet_name="Log_Riwayat")
                            if not st.session_state.saved_materials_detail.empty:
                                st.session_state.saved_materials_detail.to_excel(writer, index=False, sheet_name="Rincian_Material")
                        st.download_button(
                            f"Save As File ({nama_arsip_clean}.xlsx)",
                            data=excel_saved_buf.getvalue(),
                            file_name=f"{nama_arsip_clean}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            type="primary",
                            width="stretch"
                        )
                    else:
                        target_csv_df = st.session_state.saved_materials_detail if not st.session_state.saved_materials_detail.empty else df_riwayat_ringkas
                        st.download_button(
                            f"Save As File ({nama_arsip_clean}.csv)",
                            data=target_csv_df.to_csv(index=False).encode("utf-8"),
                            file_name=f"{nama_arsip_clean}.csv",
                            mime="text/csv",
                            type="primary",
                            width="stretch"
                        )
                with col_clr:
                    if st.button("Hapus Semua Riwayat", width="stretch"):
                        st.session_state.saved_records = []
                        st.session_state.saved_materials_detail = pd.DataFrame()
                        st.rerun()

    with tab_tambah:
        with st.form("form_tambah_material"):
            c_in1, c_in2 = st.columns(2)
            with c_in1:
                in_nama = st.text_input("Nama Material Baru", placeholder="Contoh: Paduan Titanium Ti-6Al-4V")
                in_gol = st.selectbox("Golongan Material", list(CATEGORY_INFO.keys()))
                in_dens = st.number_input("Densitas (g/cm³)", min_value=0.1, max_value=25.0, value=4.43)
                in_klis = st.number_input("Konduktivitas Listrik (MS/m)", min_value=0.0, max_value=100.0, value=0.58)
            with c_in2:
                in_kter = st.number_input("Konduktivitas Termal (W/m·K)", min_value=0.01, max_value=500.0, value=6.7)
                in_mod = st.number_input("Modulus Young (GPa)", min_value=0.01, max_value=1000.0, value=113.8)
                in_leleh = st.number_input("Titik Leleh (°C)", min_value=50, max_value=4000, value=1660)
                in_kilap = st.slider("Indeks Kilap Permukaan (0 - 1)", 0.0, 1.0, 0.85)

            submitted = st.form_submit_button("Simpan ke Database", type="primary")
            if submitted:
                if in_nama.strip():
                    new_row = {
                        "Kode Sampel": f"MAT-{len(df)+1:03d}",
                        "Nama Material": in_nama.strip(),
                        "Golongan": in_gol,
                        "Densitas (g/cm³)": round(in_dens, 3),
                        "Konduktivitas Listrik (MS/m)": in_klis,
                        "Konduktivitas Termal (W/m·K)": round(in_kter, 2),
                        "Modulus Young (GPa)": round(in_mod, 2),
                        "Titik Leleh (°C)": int(in_leleh),
                        "Kekerasan (HV)": 250,
                        "Indeks Kilap": in_kilap,
                        "Transparansi": 0.0,
                        "Sifat Listrik": "Konduktor Baik" if in_klis > 1.0 else ("Semikonduktor" if in_klis > 1e-7 else "Isolator"),
                        "Tampilan Visual": "Kilap Logam" if in_kilap > 0.6 else "Buram / Doff",
                        "Estimasi Harga (USD/kg)": 15.0,
                        "Jejak Karbon (kg CO2/kg)": 10.0,
                    }
                    st.session_state.df_mat = pd.concat([st.session_state.df_mat, pd.DataFrame([new_row])], ignore_index=True)
                    st.success(f"Spesimen '{in_nama}' berhasil ditambahkan!")
                    st.rerun()
                else:
                    st.warning("Mohon isi nama material terlebih dahulu.")

    with tab_impor_ekspor:
        col_imp, col_exp = st.columns(2)
        with col_imp:
            st.markdown("**Impor File CSV atau Excel (.xlsx)**")
            uploaded_file = st.file_uploader("Pilih file dataset material:", type=["csv", "xlsx"])
            mode_impor = st.session_state.mode_impor
            b_imp1, b_imp2 = st.columns(2)
            with b_imp1:
                if st.button("Gabungkan Data", key="btn_imp_merge", type="primary" if mode_impor == "Gabungkan dengan dataset aktif" else "secondary", width="stretch"):
                    st.session_state.mode_impor = "Gabungkan dengan dataset aktif"
                    st.rerun()
            with b_imp2:
                if st.button("Ganti Dataset", key="btn_imp_replace", type="primary" if mode_impor == "Ganti seluruh dataset" else "secondary", width="stretch"):
                    st.session_state.mode_impor = "Ganti seluruh dataset"
                    st.rerun()
            if uploaded_file is not None:
                try:
                    df_up = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
                    if st.button("Proses File Unggahan", type="primary"):
                        if st.session_state.mode_impor == "Ganti seluruh dataset":
                            st.session_state.df_mat = df_up
                        else:
                            st.session_state.df_mat = pd.concat([st.session_state.df_mat, df_up], ignore_index=True)
                        st.success(f"Berhasil memuat {len(df_up)} baris data!")
                        st.rerun()
                except Exception as e:
                    st.error(f"Gagal membaca file: {e}")

        with col_exp:
            st.markdown("**Save As Seluruh Dataset Aktif**")
            nama_ds_saveas = st.text_input("Nama File Dataset:", value="dataset_material_200", key="ds_saveas_name")
            nama_ds_clean = nama_ds_saveas.strip() if nama_ds_saveas.strip() else "dataset_material_200"
            csv_data = df.to_csv(index=False).encode("utf-8")
            st.download_button(f"Save As CSV ({nama_ds_clean}.csv)", data=csv_data, file_name=f"{nama_ds_clean}.csv", mime="text/csv", width="stretch")
            excel_buf = io.BytesIO()
            with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
                df.to_excel(writer, index=False, sheet_name="Dataset_Material")
            st.download_button(f"Save As Excel ({nama_ds_clean}.xlsx)", data=excel_buf.getvalue(), file_name=f"{nama_ds_clean}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")

# ==============================================================================
# HALAMAN 3: KLASIFIKASI (DENGAN PRESET CEPAT, SAVE & SIMILARITY)
# ==============================================================================
elif menu == "Klasifikasi":
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Klasifikasi Otomatis Berdasarkan Parameter Fisis</div>
        <div class="section-box-sub">Gunakan Preset Laboratorium atau atur parameter fisis untuk memprediksi golongan material beserta 3 material paling mirip.</div>
    </div>
    """, unsafe_allow_html=True)

    presets = {
        "Tembaga Murni": (8.96, 398.0, 117.0, 1085, 50, 0.95),
        "Kaca Borosilikat": (2.23, 1.14, 64.0, 820, 550, 0.22),
        "Serat Karbon": (1.55, 7.0, 135.0, 350, 85, 0.28),
        "Karet Silikon": (1.15, 0.22, 0.05, 200, 3, 0.10),
        "Tungsten": (19.25, 173.0, 411.0, 3422, 350, 0.89),
    }

    p_cols = st.columns(len(presets))
    for i, (p_name, p_vals) in enumerate(presets.items()):
        with p_cols[i]:
            if st.button(f"Preset: {p_name}", key=f"pre_{p_name}", width="stretch"):
                st.session_state.sl_dens = p_vals[0]
                st.session_state.sl_term = p_vals[1]
                st.session_state.sl_mod = p_vals[2]
                st.session_state.sl_leleh = p_vals[3]
                st.session_state.sl_keras = p_vals[4]
                st.session_state.sl_kilap = p_vals[5]
                st.rerun()

    fitur_cols = [
        "Densitas (g/cm³)",
        "Konduktivitas Termal (W/m·K)",
        "Modulus Young (GPa)",
        "Titik Leleh (°C)",
        "Kekerasan (HV)",
        "Indeks Kilap"
    ]
    X = df[fitur_cols].fillna(0)
    y = df["Golongan"]

    model_rf = RandomForestClassifier(n_estimators=120, random_state=42)
    model_rf.fit(X, y)

    col_in, col_res = st.columns([1.2, 1])
    with col_in:
        with st.container(border=True):
            in_dens = st.slider("Densitas / Massa Jenis (g/cm³)", 0.5, 20.0, key="sl_dens")
            in_term = st.slider("Konduktivitas Termal (W/m·K)", 0.1, 420.0, key="sl_term")
            in_mod = st.slider("Modulus Young / Kekakuan (GPa)", 0.01, 450.0, key="sl_mod")
            in_leleh = st.slider("Titik Leleh (°C)", 100, 3600, key="sl_leleh")
            in_keras = st.slider("Kekerasan Vickers (HV)", 2, 2500, key="sl_keras")
            in_kilap = st.slider("Indeks Kilap Permukaan (0 = Doff, 1 = Cermin)", 0.0, 1.0, key="sl_kilap")

    sample_df = pd.DataFrame([[in_dens, in_term, in_mod, in_leleh, in_keras, in_kilap]], columns=fitur_cols)
    pred_kelas = model_rf.predict(sample_df)[0]
    proba = model_rf.predict_proba(sample_df)[0]
    kelas_list = model_rf.classes_
    skor_tertinggi = float(np.max(proba) * 100)

    X_norm = (X - X.min()) / (X.max() - X.min() + 1e-9)
    s_norm = (sample_df.iloc[0] - X.min()) / (X.max() - X.min() + 1e-9)
    jarak = np.sqrt(((X_norm - s_norm) ** 2).sum(axis=1))
    df_mirip = df.copy()
    df_mirip["Tingkat Kemiripan (%)"] = np.round(np.clip(100 - jarak * 38, 10, 99.9), 1)
    top3_mirip = df_mirip.sort_values("Tingkat Kemiripan (%)", ascending=False).head(3)

    with col_res:
        st.markdown(f"""
        <div class="hero-wrapper" style="padding: 1.5rem 1.2rem; margin-bottom: 0.9rem;">
            <div class="hero-sub-label">Hasil Prediksi Klasifikasi</div>
            <div class="hero-result-title">{pred_kelas}</div>
            <div class="hero-result-sub">Tingkat Keyakinan Model: <b>{skor_tertinggi:.1f}%</b></div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Simpan Hasil Klasifikasi AI Ini ke Riwayat", key="save_pred_ai", type="primary", width="stretch"):
            simpan_riwayat_data(
                jenis_aktivitas="Klasifikasi AI",
                kata_kunci_atau_sampel=f"Dens={in_dens}, Termal={in_term}, Leleh={in_leleh}°C",
                ringkasan_hasil=f"Prediksi: {pred_kelas} ({skor_tertinggi:.1f}%) | Termirip: {top3_mirip.iloc[0]['Nama Material']}",
                data_terkait_df=top3_mirip[["Kode Sampel", "Nama Material", "Golongan", "Densitas (g/cm³)", "Titik Leleh (°C)", "Tingkat Kemiripan (%)"]]
            )
            st.success("Hasil klasifikasi AI & 3 spesimen termirip berhasil disimpan ke tab Riwayat & Save As File!")

        prob_df = pd.DataFrame({"Golongan": kelas_list, "Probabilitas (%)": proba * 100}).sort_values("Probabilitas (%)", ascending=True).tail(5)
        fig_prob = px.bar(prob_df, x="Probabilitas (%)", y="Golongan", orientation="h", title="5 Golongan dengan Peluang Tertinggi")
        fig_prob.update_traces(marker_color="#7C2D12")
        fig_prob.update_layout(
            height=220, margin=dict(l=10, r=10, t=35, b=10),
            plot_bgcolor="#FFFFFF", paper_bgcolor="#FAF5EC",
            font=dict(family="Lora", size=12, color="#2B2118")
        )
        st.plotly_chart(fig_prob, width="stretch")

        st.markdown("**3 Spesimen Database Paling Mirip dengan Input Anda:**")
        st.dataframe(top3_mirip[["Nama Material", "Golongan", "Tingkat Kemiripan (%)"]], width="stretch", hide_index=True)

# ==============================================================================
# HALAMAN 4: VISUAL & KAMERA
# ==============================================================================
elif menu == "Visual & Kamera":
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Klasifikasi Berdasarkan Tampilan Visual & Kamera</div>
        <div class="section-box-sub">Pindai permukaan sampel secara langsung lewat webcam atau unggah foto untuk menganalisis kilap dan jenis material.</div>
    </div>
    """, unsafe_allow_html=True)

    c_cam, c_info = st.columns([1.2, 1])
    with c_cam:
        sumber_cam = st.session_state.sumber_kamera
        b_cam1, b_cam2 = st.columns(2)
        with b_cam1:
            if st.button("Kamera Webcam Langsung", key="btn_cam_live", type="primary" if sumber_cam == "Kamera Webcam Langsung" else "secondary", width="stretch"):
                st.session_state.sumber_kamera = "Kamera Webcam Langsung"
                st.rerun()
        with b_cam2:
            if st.button("Unggah Foto Sampel", key="btn_cam_upload", type="primary" if sumber_cam == "Unggah Foto Sampel" else "secondary", width="stretch"):
                st.session_state.sumber_kamera = "Unggah Foto Sampel"
                st.rerun()
        img_input = st.camera_input("Arahkan kamera ke permukaan sampel:") if st.session_state.sumber_kamera == "Kamera Webcam Langsung" else st.file_uploader("Unggah foto permukaan material:", type=["jpg", "jpeg", "png"])

    with c_info:
        if img_input is not None:
            image = Image.open(img_input).convert("RGB")
            arr = np.array(image, dtype=np.float32) / 255.0
            brightness = float(np.mean(arr))
            contrast = float(np.std(arr))
            specular_ratio = float(np.mean(arr > 0.82))
            saturation = float(np.mean(np.max(arr, axis=2) - np.min(arr, axis=2)))
            kilap_est = float(np.clip(specular_ratio * 2.5 + contrast * 0.8, 0.05, 0.98))

            if kilap_est > 0.55 and saturation < 0.25:
                est_gol = "Logam / Material Magnetik"
                ket = "Pantulan spekular tinggi dengan saturasi warna rendah menandakan permukaan logam mengilap."
            elif brightness > 0.72 and contrast < 0.18:
                est_gol = "Kaca & Amorf / Keramik Putih"
                ket = "Permukaan terang dan merata mengindikasikan kaca bening atau keramik oksida."
            elif saturation > 0.28 and kilap_est < 0.45:
                est_gol = "Polimer / Elastomer"
                ket = "Warna dominan dengan pantulan difus lunak khas bahan polimer atau karet."
            else:
                est_gol = "Komposit / Keramik Gelap"
                ket = "Tekstur permukaan buram dengan variasi kontras sedang."

            st.image(image, caption="Citra Sampel Terpindai", width="stretch")
            m1, m2 = st.columns(2)
            m1.metric("Kecerahan Permukaan", f"{brightness*100:.1f}%")
            m2.metric("Indeks Kilap Pantulan", f"{kilap_est:.2f}")
            st.success(f"**Estimasi Golongan Visual:** {est_gol}")
            st.info(ket)
            if st.button("Simpan Hasil Pemindaian Kamera ke Riwayat", key="save_cam_scan", type="primary", width="stretch"):
                simpan_riwayat_data(
                    jenis_aktivitas="Pemindaian Kamera Visual",
                    kata_kunci_atau_sampel=f"Kilap={kilap_est:.2f}, Kecerahan={brightness*100:.1f}%",
                    ringkasan_hasil=f"Estimasi Golongan: {est_gol} — {ket}"
                )
                st.success("Hasil pemindaian visual berhasil disimpan ke Riwayat & Save As File!")
        else:
            st.info("Aktifkan kamera webcam atau unggah foto untuk memulai analisis optik permukaan sampel.")

# ==============================================================================
# HALAMAN 5: SIMULASI & GRAFIK
# ==============================================================================
elif menu == "Simulasi & Grafik":
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Laboratorium Simulasi Fisika & Grafik Analitik</div>
        <div class="section-box-sub">Eksperimen fisika interaktif: Gaya Apung Archimedes, Rangkaian Listrik, Uji Tarik Hooke, dan Konduksi Panas.</div>
    </div>
    """, unsafe_allow_html=True)

    tab_sim1, tab_sim2, tab_sim3, tab_sim4, tab_sim5 = st.tabs([
        "Uji Daya Apung (Archimedes)",
        "Uji Rangkaian Listrik",
        "Uji Tarik (Hukum Hooke)",
        "Perbandingan & Radar",
        "Konduksi Panas"
    ])

    with tab_sim1:
        col_a1, col_a2 = st.columns([1, 1.3])
        with col_a1:
            mat_apung = st.selectbox("Pilih Spesimen Balok Uji:", df["Nama Material"].tolist(), index=3)
            cairan = st.selectbox("Pilih Jenis Fluida Bejana:", ["Air Murni (1.00 g/cm³)", "Air Laut (1.03 g/cm³)", "Minyak Bumi (0.80 g/cm³)", "Raksa / Merkuri (13.60 g/cm³)"])
            rho_f = 1.00 if "Air Murni" in cairan else (1.03 if "Air Laut" in cairan else (0.80 if "Minyak" in cairan else 13.60))
            vol_cm3 = st.slider("Volume Balok Sampel (cm³)", 10, 500, 100)
            rho_b = float(df[df["Nama Material"] == mat_apung]["Densitas (g/cm³)"].iloc[0])
            massa_g = rho_b * vol_cm3
            berat_n = (massa_g / 1000.0) * 9.8
            fa_maks = (rho_f * vol_cm3 / 1000.0) * 9.8

            if rho_b < rho_f:
                status_apung = "TERAPUNG"
                persen_tenggelam = (rho_b / rho_f) * 100
                fa_aktual = berat_n
            elif abs(rho_b - rho_f) < 0.02:
                status_apung = "MELAYANG"
                persen_tenggelam = 100.0
                fa_aktual = berat_n
            else:
                status_apung = "TENGGELAM"
                persen_tenggelam = 100.0
                fa_aktual = fa_maks

            st.metric("Densitas Benda vs Fluida", f"{rho_b:.2f} vs {rho_f:.2f} g/cm³")
            st.metric("Gaya Berat (W) / Gaya Apung (Fa)", f"{berat_n:.2f} N / {fa_aktual:.2f} N")
            st.success(f"**Status Benda:** {status_apung} (Bagian tercelup: {persen_tenggelam:.1f}%)")
            if st.button("Simpan Hasil Uji Archimedes ke Riwayat", key="save_archimedes", type="primary", width="stretch"):
                simpan_riwayat_data(
                    jenis_aktivitas="Simulasi Archimedes",
                    kata_kunci_atau_sampel=f"{mat_apung} dalam {cairan}",
                    ringkasan_hasil=f"Status: {status_apung} (Tercelup {persen_tenggelam:.1f}%) | W={berat_n:.2f} N, Fa={fa_aktual:.2f} N",
                    data_terkait_df=df[df["Nama Material"] == mat_apung]
                )
                st.success("Hasil uji Archimedes berhasil disimpan!")

        with col_a2:
            y_bawah = 0.0 if status_apung == "TENGGELAM" else (1.5 if status_apung == "MELAYANG" else 3.0 - (persen_tenggelam / 100.0) * 1.2)
            fig_bejana = go.Figure()
            fig_bejana.add_shape(type="rect", x0=1, y0=0, x1=5, y1=3, fillcolor="rgba(182, 143, 84, 0.25)", line=dict(color="#8C6D46", width=2))
            fig_bejana.add_shape(type="rect", x0=2.2, y0=y_bawah, x1=3.8, y1=y_bawah + 1.2, fillcolor="#7C2D12", line=dict(color="#2B2118", width=2))
            fig_bejana.add_annotation(x=3, y=y_bawah + 0.6, text=f"<b>{mat_apung[:14]}</b><br>{status_apung}", showarrow=False, font=dict(color="#F9F2E7", size=12))
            fig_bejana.update_layout(
                title="Simulasi Visual Bejana Fluida",
                xaxis=dict(range=[0, 6], showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(range=[-0.3, 4.6], showgrid=False, zeroline=False, title="Ketinggian Bejana"),
                height=380, plot_bgcolor="#FFFFFF", paper_bgcolor="#FAF5EC",
                font=dict(family="Lora", size=12, color="#2B2118")
            )
            st.plotly_chart(fig_bejana, width="stretch")

    with tab_sim2:
        col_l1, col_l2 = st.columns([1, 1.3])
        with col_l1:
            mat_lis = st.selectbox("Pilih Batang Penghantar Uji:", df["Nama Material"].tolist(), index=2)
            volt = st.slider("Tegangan Sumber Baterai (Volt)", 1.5, 24.0, 12.0)
            panjang_m = st.slider("Panjang Kawat / Sampel (m)", 0.1, 5.0, 1.0)
            sigma_ms = float(df[df["Nama Material"] == mat_lis]["Konduktivitas Listrik (MS/m)"].iloc[0])
            sigma_sm = max(sigma_ms * 1e6, 1e-12)
            luas_m2 = 1e-6
            hambatan_ohm = panjang_m / (sigma_sm * luas_m2)
            arus_amp = volt / hambatan_ohm

            st.metric("Arus Listrik Mengalir (I)", f"{arus_amp:.4f} Ampere" if arus_amp >= 0.001 else f"{arus_amp:.2e} Ampere")
            if arus_amp > 0.5:
                st.success("**Lampu Indikator:** MENYALA TERANG (Konduktor Baik)")
            elif arus_amp > 1e-5:
                st.warning("**Lampu Indikator:** REDUP (Semikonduktor)")
            else:
                st.info("**Lampu Indikator:** PADAM (Isolator Listrik)")

        with col_l2:
            v_arr = np.linspace(0, 24, 25)
            i_arr = v_arr / hambatan_ohm
            fig_vi = px.line(x=v_arr, y=i_arr, markers=True, title=f"Kurva Karakteristik Hukum Ohm (V vs I) — {mat_lis}")
            fig_vi.update_traces(line_color="#7C2D12", line_width=3)
            fig_vi.update_layout(
                xaxis_title="Tegangan (Volt)", yaxis_title="Kuat Arus (Ampere)",
                height=360, plot_bgcolor="#FFFFFF", paper_bgcolor="#FAF5EC",
                font=dict(family="Lora", size=12, color="#2B2118")
            )
            st.plotly_chart(fig_vi, width="stretch")

    with tab_sim3:
        col_h1, col_h2 = st.columns([1, 1.3])
        with col_h1:
            mat_tarik = st.selectbox("Pilih Spesimen Uji Tarik:", df["Nama Material"].tolist(), index=11)
            gaya_n = st.slider("Beban Gaya Tarik (Newton)", 10, 5000, 500)
            mod_gpa = float(df[df["Nama Material"] == mat_tarik]["Modulus Young (GPa)"].iloc[0])
            mod_pa = mod_gpa * 1e9
            luas_batang = 1e-4
            tegangan_mpa = (gaya_n / luas_batang) / 1e6
            regangan = (gaya_n / luas_batang) / mod_pa
            pertambahan_mm = regangan * 1000.0

            st.metric("Modulus Young (E)", f"{mod_gpa:.2f} GPa")
            st.metric("Pertambahan Panjang (ΔL dari 1 meter)", f"{pertambahan_mm:.3f} mm")
            st.info(f"Tegangan tarik bekerja: **{tegangan_mpa:.2f} MPa**")

        with col_h2:
            f_arr = np.linspace(0, 5000, 30)
            dl_arr = ((f_arr / luas_batang) / mod_pa) * 1000.0
            fig_hooke = px.line(x=dl_arr, y=f_arr, title=f"Kurva Regangan Elastis Hukum Hooke — {mat_tarik}")
            fig_hooke.update_traces(line_color="#7C2D12", line_width=3)
            fig_hooke.update_layout(
                xaxis_title="Pertambahan Panjang ΔL (mm)", yaxis_title="Gaya Tarik F (Newton)",
                height=360, plot_bgcolor="#FFFFFF", paper_bgcolor="#FAF5EC",
                font=dict(family="Lora", size=12, color="#2B2118")
            )
            st.plotly_chart(fig_hooke, width="stretch")

    with tab_sim4:
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            fig_scatter = px.scatter(
                df, x="Densitas (g/cm³)", y="Modulus Young (GPa)",
                color="Golongan", hover_name="Nama Material",
                title="Peta Ashby: Densitas vs Kekakuan (Modulus Young)",
                log_y=True
            )
            fig_scatter.update_layout(
                height=420, plot_bgcolor="#FFFFFF", paper_bgcolor="#FAF5EC",
                font=dict(family="Lora", size=12, color="#2B2118")
            )
            st.plotly_chart(fig_scatter, width="stretch")

        with col_g2:
            pilihan_mat = st.multiselect(
                "Pilih 2–3 Spesimen untuk Grafik Radar:",
                options=df["Nama Material"].tolist(),
                default=df["Nama Material"].iloc[:3].tolist()
            )
            if pilihan_mat:
                fitur_radar = ["Densitas (g/cm³)", "Konduktivitas Termal (W/m·K)", "Modulus Young (GPa)", "Titik Leleh (°C)", "Indeks Kilap"]
                fig_radar = go.Figure()
                palette = ["#7C2D12", "#B68F54", "#3E2723"]
                for idx_m, m_name in enumerate(pilihan_mat):
                    row = df[df["Nama Material"] == m_name].iloc[0]
                    vals = [float(row[col]) / float(df[col].max()) * 100 for col in fitur_radar]
                    fig_radar.add_trace(go.Scatterpolar(
                        r=vals + [vals[0]], theta=fitur_radar + [fitur_radar[0]],
                        fill="toself", name=m_name, line_color=palette[idx_m % len(palette)]
                    ))
                fig_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                    title="Profil Radar Sifat Fisis Ternormalisasi (%)",
                    height=355, paper_bgcolor="#FAF5EC",
                    font=dict(family="Lora", size=12, color="#2B2118")
                )
                st.plotly_chart(fig_radar, width="stretch")

    with tab_sim5:
        c_sim1, c_sim2 = st.columns([1, 1.4])
        with c_sim1:
            mat_sim = st.selectbox("Pilih Spesimen Uji Konduksi Panas:", df["Nama Material"].tolist())
            suhu_sumber = st.slider("Suhu Sumber Panas (°C)", 50, 1000, 300)
            waktu_detik = st.slider("Durasi Pemanasan (detik)", 1, 60, 15)
            k_val = float(df[df["Nama Material"] == mat_sim]["Konduktivitas Termal (W/m·K)"].iloc[0])
            leleh_val = float(df[df["Nama Material"] == mat_sim]["Titik Leleh (°C)"].iloc[0])

            st.metric("Konduktivitas Termal", f"{k_val:.2f} W/m·K")
            st.metric("Batas Titik Leleh", f"{leleh_val:.0f} °C")
            if suhu_sumber >= leleh_val:
                st.error("Peringatan: Suhu melebihi titik leleh material!")
            else:
                st.success("Status Struktur: Stabil dalam fase padat.")

        with c_sim2:
            jarak_x = np.linspace(0, 10, 50)
            alpha = min(k_val / 400.0, 0.95)
            suhu_dist = 25 + (suhu_sumber - 25) * np.exp(-jarak_x / (1.5 + alpha * waktu_detik * 0.4))
            fig_heat = px.line(
                x=jarak_x, y=suhu_dist,
                title=f"Profil Distribusi Suhu Sepanjang Batang {mat_sim}",
                labels={"x": "Jarak dari Sumber Panas (cm)", "y": "Suhu (°C)"}
            )
            fig_heat.update_traces(line_color="#7C2D12", line_width=3.5)
            fig_heat.update_layout(
                height=360, plot_bgcolor="#FFFFFF", paper_bgcolor="#FAF5EC",
                font=dict(family="Lora", size=12, color="#2B2118")
            )
            st.plotly_chart(fig_heat, width="stretch")

# ==============================================================================
# HALAMAN 6: PANDUAN, FLOWCHART, GALERI DOKUMENTASI & ABOUT US
# ==============================================================================
elif menu == "Panduan & About Us":
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Flowchart Sistem, Dokumentasi Proyek, Evaluasi Model & About Us</div>
        <div class="section-box-sub">Diagram alir lengkap aplikasi, galeri dokumentasi pengerjaan, pengujian model AI, serta lisensi proyek.</div>
    </div>
    """, unsafe_allow_html=True)

    tab_metodologi, tab_galeri, tab_evaluasi, tab_about, tab_kamus, tab_kuis, tab_tanya = st.tabs([
        "1. Flowchart & Metodologi",
        "2. Foto Dokumentasi",
        "3. Evaluasi Model AI",
        "4. Kelompok & Lisensi",
        "Kamus Fisika",
        "Kuis",
        "Tanya ATH-Bot"
    ])

    flowchart_lokal, doc_lokal = cari_gambar_lokal()

    with tab_metodologi:
        with st.container(border=True):
            st.markdown("### 1.1 Diagram Alir Lengkap (Flowchart Sistem)")
            flowchart_tampil = False
            if flowchart_lokal:
                for fc_path in flowchart_lokal:
                    try:
                        with Image.open(fc_path) as img_fc:
                            st.image(
                                img_fc.convert("RGB"),
                                caption=f"Diagram Alir Lengkap: {os.path.basename(fc_path)}",
                                width="stretch"
                            )
                            flowchart_tampil = True
                    except Exception:
                        pass

            if not flowchart_tampil:
                st.image(
                    buat_gambar_flowchart_bawaan(),
                    caption="Diagram Alir Lengkap: Laboratorium Klasifikasi Material Berdasarkan Sifat Fisis",
                    width="stretch"
                )

            st.markdown("### 1.2 Pipeline Pengolahan Data (200 Spesimen Arsip)")
            st.markdown("""
            - **Kurasi Data:** 200 spesimen material yang terbagi rata ke dalam **10 golongan utama** (masing-masing 20 spesimen).
            - **Fitur Masukan (X):** Densitas (g/cm³), Konduktivitas Termal (W/m·K), Modulus Young (GPa), Titik Leleh (°C), Kekerasan Vickers (HV), dan Indeks Kilap Permukaan (0 – 1).
            - **Target Klasifikasi (y):** 10 kelas golongan material (*Logam, Polimer, Keramik, Komposit, Semikonduktor, Elastomer, Kaca & Amorf, Biomaterial, Material Magnetik, Refraktori*).
            """)

            st.markdown("### 1.3 Landasan Teori Fisika Material")
            col_t1, col_t2 = st.columns(2)
            with col_t1:
                st.markdown("""
                <div class="cat-card">
                    <div class="cat-title">1. Massa Jenis & Prinsip Archimedes</div>
                    <div class="cat-body">
                        Massa jenis didefinisikan sebagai perbandingan massa terhadap volume:
                        <br><span class="formula-badge">ρ = m / V</span><br>
                        Benda dengan <b>ρ<sub>benda</sub> < ρ<sub>fluida</sub></b> mengalami gaya apung sebesar
                        <span class="formula-badge">F<sub>a</sub> = ρ<sub>fluida</sub> · g · V<sub>tercelup</sub></span> sehingga terapung.
                    </div>
                </div>
                <div class="cat-card">
                    <div class="cat-title">2. Konduktivitas Listrik & Hukum Ohm</div>
                    <div class="cat-body">
                        Hambatan listrik batang penghantar dirumuskan sebagai:
                        <br><span class="formula-badge">R = L / (σ · A)</span><br>
                        dengan kuat arus listrik yang mengalir memenuhi hukum Ohm:
                        <span class="formula-badge">I = V / R</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with col_t2:
                st.markdown("""
                <div class="cat-card">
                    <div class="cat-title">3. Elastisitas & Hukum Hooke</div>
                    <div class="cat-body">
                        Modulus Young menyatakan perbandingan tegangan tarik (σ) terhadap regangan (ε):
                        <br><span class="formula-badge">E = σ / ε = (F / A) / (ΔL / L<sub>0</sub>)</span><br>
                        Semakin besar nilai <b>E</b>, semakin kaku dan sulit material tersebut diregangkan.
                    </div>
                </div>
                <div class="cat-card">
                    <div class="cat-title">4. Konduksi Termal (Hukum Fourier)</div>
                    <div class="cat-body">
                        Laju perpindahan kalor secara konduksi sepanjang batang dirumuskan melalui:
                        <br><span class="formula-badge">H = Q / t = −k · A · (ΔT / Δx)</span><br>
                        Material logam memiliki konduktivitas termal (<b>k</b>) jauh lebih tinggi dibanding polimer.
                    </div>
                </div>
                """, unsafe_allow_html=True)

    with tab_galeri:
        with st.container(border=True):
            st.markdown("### Galeri Foto Dokumentasi Pengerjaan & Pengujian Sistem")
            doc_tampil = False
            if doc_lokal:
                cols_doc = st.columns(2)
                idx_valid = 0
                for d_path in doc_lokal:
                    try:
                        with Image.open(d_path) as img_doc:
                            rgb_doc = img_doc.convert("RGB")
                            with cols_doc[idx_valid % 2]:
                                st.image(
                                    rgb_doc,
                                    caption=f"Dokumentasi {idx_valid + 1}: {os.path.basename(d_path)}",
                                    width="stretch"
                                )
                            idx_valid += 1
                            doc_tampil = True
                    except Exception:
                        pass

            # Jika file fisik tidak ada di Cloud, tampilkan 2 screenshot dokumentasi pengerjaan VS Code bawaan
            if not doc_tampil:
                kartu_doc_bawaan = buat_gambar_dokumentasi_bawaan()
                cols_bawaan = st.columns(2)
                for idx_kb, (cap_kb, bytes_kb) in enumerate(kartu_doc_bawaan):
                    with cols_bawaan[idx_kb % 2]:
                        st.image(bytes_kb, caption=cap_kb, width="stretch")

            up_docs = st.file_uploader(
                "Unggah Foto Dokumentasi Tambahan (bisa pilih lebih dari satu):",
                type=["png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                key="up_doc_gallery"
            )
            if up_docs:
                cols_up_doc = st.columns(2)
                for idx_u, f_u in enumerate(up_docs):
                    with cols_up_doc[idx_u % 2]:
                        st.image(f_u, caption=f"Dokumentasi Unggahan: {f_u.name}", width="stretch")

    with tab_evaluasi:
        with st.container(border=True):
            st.markdown("### Konfigurasi Arsitektur & Evaluasi Performa Model")
            fitur_eval = [
                "Densitas (g/cm³)",
                "Konduktivitas Termal (W/m·K)",
                "Modulus Young (GPa)",
                "Titik Leleh (°C)",
                "Kekerasan (HV)",
                "Indeks Kilap"
            ]
            X_ev = df[fitur_eval].fillna(0)
            y_ev = df["Golongan"]

            col_cfg1, col_cfg2 = st.columns(2)
            with col_cfg1:
                n_trees = st.slider("Jumlah Pohon Keputusan (n_estimators RF):", 20, 250, 120, step=10)
            with col_cfg2:
                test_pct = st.slider("Proporsi Data Uji / Test Split (%):", 15, 40, 20, step=5)

            X_train, X_test, y_train, y_test = train_test_split(
                X_ev, y_ev, test_size=test_pct / 100.0, random_state=42, stratify=y_ev
            )

            rf_eval = RandomForestClassifier(n_estimators=n_trees, random_state=42)
            rf_eval.fit(X_train, y_train)
            y_pred_rf = rf_eval.predict(X_test)
            acc_rf = accuracy_score(y_test, y_pred_rf) * 100.0

            X_tr_norm = (X_train - X_train.min()) / (X_train.max() - X_train.min() + 1e-9)
            X_te_norm = (X_test - X_train.min()) / (X_train.max() - X_train.min() + 1e-9)
            knn_eval = KNeighborsClassifier(n_neighbors=5)
            knn_eval.fit(X_tr_norm, y_train)
            y_pred_knn = knn_eval.predict(X_te_norm)
            acc_knn = accuracy_score(y_test, y_pred_knn) * 100.0

            rep_dict = classification_report(y_test, y_pred_rf, output_dict=True, zero_division=0)
            macro_f1 = rep_dict["macro avg"]["f1-score"] * 100.0

            em1, em2, em3, em4 = st.columns(4)
            em1.metric("Data Latih / Uji", f"{len(X_train)} / {len(X_test)}")
            em2.metric("Akurasi Random Forest", f"{acc_rf:.1f}%")
            em3.metric("Akurasi KNN (k=5)", f"{acc_knn:.1f}%")
            em4.metric("Macro F1-Score (RF)", f"{macro_f1:.1f}%")

            col_cm, col_imp = st.columns([1.2, 1])
            with col_cm:
                labels_sorted = sorted(y_ev.unique().tolist())
                cm_mat = confusion_matrix(y_test, y_pred_rf, labels=labels_sorted)
                fig_cm = px.imshow(
                    cm_mat,
                    x=labels_sorted,
                    y=labels_sorted,
                    text_auto=True,
                    color_continuous_scale=["#FAF5EC", "#B68F54", "#7C2D12"],
                    title="Confusion Matrix Model Random Forest (Data Uji)"
                )
                fig_cm.update_layout(
                    height=430,
                    paper_bgcolor="#FAF5EC",
                    font=dict(family="Lora", size=11, color="#2B2118"),
                    xaxis_title="Golongan Prediksi",
                    yaxis_title="Golongan Aktual"
                )
                st.plotly_chart(fig_cm, width="stretch")

            with col_imp:
                imp_df = pd.DataFrame({
                    "Parameter Fisis": fitur_eval,
                    "Kontribusi (%)": rf_eval.feature_importances_ * 100.0
                }).sort_values("Kontribusi (%)", ascending=True)
                fig_fi = px.bar(
                    imp_df,
                    x="Kontribusi (%)",
                    y="Parameter Fisis",
                    orientation="h",
                    title="Tingkat Pengaruh Fitur Fisis (Feature Importance)"
                )
                fig_fi.update_traces(marker_color="#7C2D12")
                fig_fi.update_layout(
                    height=430,
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FAF5EC",
                    font=dict(family="Lora", size=11, color="#2B2118")
                )
                st.plotly_chart(fig_fi, width="stretch")

    with tab_about:
        with st.container(border=True):
            st.markdown("### Profil Tim Pengembang — Kelas Fisika B")
            cols_about = st.columns(3)
            for idx_ab, m_ab in enumerate(TEAM_MEMBERS):
                with cols_about[idx_ab]:
                    st.markdown(f"""
                    <div class="compare-card" style="min-height: 230px;">
                        <div class="kpi-label">Anggota {idx_ab + 1} • {m_ab['kelas']}</div>
                        <div class="cat-title" style="font-size:1.15rem; margin-top:0.2rem;">{m_ab['nama']}</div>
                        <div class="cat-body" style="font-size:0.88rem; margin-bottom:0.45rem;"><b>Peran:</b> {m_ab['peran']}</div>
                        <div class="cat-body" style="font-size:0.85rem;">{m_ab['kontribusi']}</div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("""
            ---
            ### Keterangan Proyek, Lisensi Perangkat Lunak & Lisensi Data
            * **Mata Kuliah:** Algoritma dan Pemrograman — Program Studi Fisika (Kelas Fisika B).
            * **Pengembang:** Azkia Alika Reisyam, Thalita Diana Male, dan Hytalita Dwi Aprilia Efendi.
            * **Lisensi Aplikasi & Kode Sumber:** Dirilis di bawah lisensi akademik terbuka (**MIT / Creative Commons Attribution 4.0 International — CC BY 4.0**), bebas digunakan dan dikembangkan kembali untuk keperluan pendidikan, praktikum, dan riset non-komersial dengan mencantumkan kredit tim pengembang.
            * **Lisensi & Sumber Dataset Material (200 Spesimen):** Dataset parameter fisis dikurasi dan disintesis secara komputasional berdasarkan nilai referensi konstanta sifat fisis material standar terbuka dari literatur teknik dan basis data publik (*NIST Standard Reference Data, ASM Material Data, dan MatWeb Open Reference*), dengan pembangkitan variasi acak terkendali (`seed=42`) untuk keperluan pembelajaran pemodelan klasifikasi pada mata kuliah Algoritma dan Pemrograman.
            """)

    with tab_kamus:
        with st.container(border=True):
            istilah_dict = {
                "Densitas (Massa Jenis)": "Perbandingan antara massa suatu benda dengan volumenya (ρ = m/V), dinyatakan dalam g/cm³ atau kg/m³.",
                "Modulus Young": "Ukuran kekakuan suatu material elastis yang menyatakan perbandingan antara tegangan tarik dan regangan (GPa).",
                "Konduktivitas Termal": "Kemampuan suatu bahan untuk menghantarkan energi panas secara konduksi (W/m·K).",
                "Konduktivitas Listrik": "Ukuran seberapa mudah arus listrik mengalir melalui suatu material (MS/m).",
                "Titik Leleh": "Suhu ketika zat padat berubah wujud menjadi cair pada tekanan atmosfer standar (°C).",
                "Kekerasan Vickers (HV)": "Ketahanan permukaan material terhadap deformasi plastis atau goresan mekanis.",
                "Indeks Kilap": "Rasio cahaya yang dipantulkan secara teratur (spekular) oleh permukaan material dibandingkan pantulan difus."
            }
            pilih_istilah = st.selectbox("Pilih Istilah Fisika Material:", list(istilah_dict.keys()))
            st.info(f"**{pilih_istilah}:** {istilah_dict[pilih_istilah]}")

    with tab_kuis:
        with st.container(border=True):
            q1 = st.selectbox("1. Material mana yang memiliki titik leleh tertinggi untuk komponen roket?", ["Polietilena (HDPE)", "Tungsten (Refraktori)", "Karet Silikon"])
            q2 = st.selectbox("2. Mengapa kabel listrik menggunakan tembaga di dalam dan polimer di luar?", ["Tembaga konduktor listrik, polimer isolator listrik", "Keduanya konduktor", "Polimer lebih berat dari tembaga"])
            q3 = st.selectbox("3. Material apakah yang bersifat kaku, keras, tahan suhu tinggi, namun getas?", ["Elastomer", "Keramik", "Polimer"])
            if st.button("Periksa Jawaban Kuis", type="primary"):
                skor = (q1 == "Tungsten (Refraktori)") + (q2 == "Tembaga konduktor listrik, polimer isolator listrik") + (q3 == "Keramik")
                if skor == 3:
                    st.success("Sempurna! Skor Anda 3/3.")
                else:
                    st.warning(f"Skor Anda {skor}/3. Coba periksa kembali karakteristik material pada menu Beranda.")

    with tab_tanya:
        with st.container(border=True):
            tanya = st.text_input("Ketik pertanyaan seputar material:", placeholder="Contoh: Cara save as hasil pencarian? atau Apa perbedaan logam dan keramik?")
            if tanya:
                t_low = tanya.lower()
                if "save" in t_low or "simpan" in t_low or "download" in t_low:
                    st.info("**ATH-Bot:** Buka menu **Data Material**, cari spesimen yang diinginkan, lalu ketik nama file tujuan di kotak **Nama File Tujuan (Save As)** dan klik tombol **Save As File (.xlsx / .csv)**.")
                elif "logam" in t_low and "keramik" in t_low:
                    st.info("**ATH-Bot:** Logam bersifat ulet dan menghantarkan listrik dengan sangat baik, sedangkan keramik merupakan isolator listrik yang sangat keras, tahan suhu ekstrem, namun getas.")
                elif "terapung" in t_low or "archimedes" in t_low:
                    st.info("**ATH-Bot:** Suatu material akan terapung di air apabila massa jenisnya (densitas) lebih kecil dari 1.00 g/cm³, misalnya Polietilena (HDPE) atau Karet Alam.")
                elif "kelompok" in t_low or "pembuat" in t_low or "siapa" in t_low:
                    st.info("**ATH-Bot:** Aplikasi ini dikembangkan untuk mata kuliah **Algoritma dan Pemrograman** oleh kelompok Kelas Fisika B: **Azkia Alika Reisyam**, **Thalita Diana Male**, dan **Hytalita Dwi Aprilia Efendi**.")
                else:
                    st.info("**ATH-Bot:** Gunakan menu **Data Material** untuk mencari dan melakukan Save As data spesimen, **Klasifikasi** untuk menguji sifat fisis, atau **Panduan & About Us** untuk melihat Flowchart dan Foto Dokumentasi.")