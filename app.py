import json
import re
import urllib.request
from http.cookiejar import CookieJar
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

# Konfigurasi halaman
st.set_page_config(
    page_title="Klasifikasi Penyakit Daun Tomat",
    page_icon="🍅",
    layout="wide",
)

# CSS tambahan agar tampilan lebih rapi, modern, dan bersih
st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 60%, #43a047 100%);
            padding: 1.5rem 1.8rem;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 1.4rem;
            box-shadow: 0 6px 18px rgba(27, 94, 32, 0.14);
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: #ffffff;
        }
        .main-header p {
            margin: 0.4rem 0 0 0;
            font-size: 0.96rem;
            color: #e8f5e9;
        }
        .result-card {
            background-color: #f4fbf5;
            border: 1px solid #c8e6c9;
            border-left: 6px solid #2e7d32;
            border-radius: 12px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
        }
        .result-label {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #4b634d;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }
        .result-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #1b5e20;
            margin: 0;
        }
        div[data-testid="stFileUploader"] section {
            border-radius: 12px;
            border: 1.5px dashed #66bb6a;
            background-color: #fafdfb;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.keras"
LABELS_PATH = BASE_DIR / "class_names.json"

# Konfigurasi Google Drive
GDRIVE_FILE_ID = "1OzoOZwHpFZYd_TRvIQeqoAmjDI1W_Ya0"

FALLBACK_CLASSES = [
    "Bacterial_spot",
    "Early_blight",
    "Late_blight",
    "Leaf_Mold",
    "Septoria_leaf_spot",
    "Spider_mites",
    "Target_Spot",
    "Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato_mosaic_virus",
    "healthy",
]


def download_from_gdrive(file_id: str, dest_path: Path):
    """Mengunduh file dari Google Drive memakai urllib bawaan Python (termasuk penanganan konfirmasi virus scan)."""
    cj = CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    opener.addheaders = [("User-Agent", "Mozilla/5.0")]

    base_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    response = opener.open(base_url)
    content_type = response.headers.get("Content-Type", "")

    # Jika Google Drive menampilkan halaman konfirmasi unduhan file besar (text/html)
    if "text/html" in content_type:
        html = response.read().decode("utf-8", errors="ignore")

        # Cek token konfirmasi dari form/link halaman Google Drive
        confirm_match = re.search(r'name="confirm"\s+value="([^"]+)"', html)
        uuid_match = re.search(r'name="uuid"\s+value="([^"]+)"', html)

        if confirm_match:
            confirm_token = confirm_match.group(1)
            uuid_param = f"&uuid={uuid_match.group(1)}" if uuid_match else ""
            download_url = (
                f"https://drive.usercontent.google.com/download"
                f"?id={file_id}&export=download&confirm={confirm_token}{uuid_param}"
            )
            response = opener.open(download_url)
        else:
            # Alternatif URL langsung drive.usercontent
            fallback_url = (
                f"https://drive.usercontent.google.com/download"
                f"?id={file_id}&export=download&confirm=t"
            )
            response = opener.open(fallback_url)

    with open(dest_path, "wb") as f:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)


# Sidebar informasi proyek & panduan singkat
with st.sidebar:
    st.header("Informasi Model")
    st.write("**Arsitektur:** EfficientNetB0")
    st.write("**Epoch Training:** 100 Epoch")
    st.write("**Input Ukuran:** 224 × 224 px")
    st.divider()
    st.subheader("Tips Pengujian")
    st.write("1. Gunakan foto daun tomat yang jelas dan pencahayaan cukup.")
    st.write("2. Format file yang didukung: JPG, JPEG, atau PNG.")
    st.write("3. Periksa persentase keyakinan dan distribusi skor di grafik.")


@st.cache_
