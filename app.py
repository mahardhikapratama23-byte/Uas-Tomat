import json
from pathlib import Path
import gdown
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

# Link unduhan otomatis dari Google Drive
GDRIVE_FILE_ID = "1OzoOZwHpFZYd_TRvIQeqoAmjDI1W_Ya0"
GDRIVE_URL = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"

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


@st.cache_resource
def load_assets():
    if not MODEL_PATH.exists():
        with st.spinner("Mengunduh model dari Google Drive (hanya sekali saat awal)..."):
            gdown.download(GDRIVE_URL, str(MODEL_PATH), quiet=False)

    if not MODEL_PATH.exists():
        st.error("Gagal mengunduh model dari Google Drive. Pastikan akses link sudah publik (Anyone with the link).")
        st.stop()

    m = tf.keras.models.load_model(str(MODEL_PATH), compile=False)

    if LABELS_PATH.exists():
        with open(LABELS_PATH, "r", encoding="utf-8") as f:
            labels = json.load(f)
    else:
        labels = FALLBACK_CLASSES

    return m, labels


model, class_names = load_assets()

# Header utama
st.markdown(
    """
    <div class="main-header">
        <h1>🍅 Klasifikasi Penyakit Daun Tomat</h1>
        <p>Aplikasi Web Testing berbasis EfficientNetB0 (100 Epoch) • Tugas UAS Citra Digital</p>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Unggah gambar daun tomat",
    type=["jpg", "jpeg", "png"],
    help="Pilih file gambar daun tomat dari komputer Anda",
)

if uploaded_file is not None:
    col_img, col_res = st.columns([1, 1.25], gap="large")

    image = Image.open(uploaded_file).convert("RGB")

    with col_img:
        st.subheader("Citra Masukan")
        st.image(
            image,
            caption=f"File: {uploaded_file.name}",
            use_container_width=True,
        )

    with col_res:
        st.subheader("Hasil Analisis")
        with st.spinner("Sedang menganalisis citra daun tomat..."):
            img_resized = image.resize((224, 224))
            arr = tf.keras.utils.img_to_array(img_resized)
            arr = preprocess_input(arr)
            batch = np.expand_dims(arr, axis=0)

            preds = model.predict(batch, verbose=0)[0]

            if len(class_names) != len(preds):
                labels = [f"Kelas_{i}" for i in range(len(preds))]
            else:
                labels = class_names

            top_idx = int(np.argmax(preds))
            top_label = str(labels[top_idx]).replace("_", " ")
            confidence = float(preds[top_idx]) * 100.0

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Prediksi Utama</div>
                    <p class="result-value">{top_label}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2 = st.columns(2)
            m1.metric("Tingkat Keyakinan", f"{confidence:.2f}%")
            m2.metric("Jumlah Kelas", f"{len(labels)} Kelas")

            st.progress(min(max(confidence / 100.0, 0.0), 1.0))

    st.divider()
    st.subheader("Probabilitas Seluruh Kelas")

    df_probs = (
        pd.DataFrame(
            {
                "Kelas": [str(lbl).replace("_", " ") for lbl in labels],
                "Probabilitas (%)": [round(float(p) * 100.0, 2) for p in preds],
            }
        )
        .sort_values(by="Probabilitas (%)", ascending=False)
        .reset_index(drop=True)
    )

    tab_chart, tab_table = st.tabs(["📊 Grafik Batang", "📋 Tabel Skor"])

    with tab_chart:
        st.bar_chart(df_probs.set_index("Kelas")["Probabilitas (%)"], height=320)

    with tab_table:
        st.dataframe(df_probs, use_container_width=True, hide_index=True)
else:
    st.info("Silakan unggah gambar daun tomat terlebih dahulu untuk melihat hasil prediksi dan grafik probabilitas.")