from __future__ import annotations

from pathlib import Path
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models_smc3.joblib"
SAMPLE_PATH = BASE_DIR / "sample_history_24_jam.csv"
REQUIRED_COLUMNS = ["DATE", "SMC1", "SMC2", "SMC3"]
SENSOR_LABELS = {
    "SMC1": "Lapisan 0–10 cm",
    "SMC2": "Lapisan 10–42 cm",
    "SMC3": "Lapisan 42–68 cm",
}

st.set_page_config(
    page_title="SoilSense | Prediksi SMC3",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Visual theme
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --forest: #173F35;
        --forest-2: #245B49;
        --leaf: #6C987A;
        --mint: #E8F1E9;
        --cream: #F6F7F2;
        --ink: #1D2B26;
        --muted: #718078;
        --line: #DDE6DD;
        --amber: #D7A64A;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--ink);
    }
    [data-testid="stAppViewContainer"] {
        background: var(--cream);
    }
    [data-testid="stHeader"] {
        background: rgba(246,247,242,0.88);
    }
    .block-container {
        max-width: 1240px;
        padding-top: 1.65rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        background: #EEF3EC;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.6rem;
    }
    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--forest) !important;
        letter-spacing: -0.035em;
    }
    h2 { margin-top: .35rem !important; }
    p, li { color: #43534B; }

    .brand-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 1.2rem;
    }
    .brand-mark {
        width: 38px; height: 38px;
        border-radius: 12px;
        display: flex; align-items: center; justify-content: center;
        color: #F9FBF7; font-size: 19px; font-weight: 800;
        background: linear-gradient(145deg, #285D49, #173F35);
        box-shadow: 0 5px 14px rgba(23,63,53,.18);
    }
    .brand-name {
        color: var(--forest); font: 800 18px 'Manrope', sans-serif;
        line-height: 1.05;
    }
    .brand-sub {
        color: var(--muted); font-size: 10px; letter-spacing: .11em;
        text-transform: uppercase; margin-top: 3px;
    }
    .hero {
        position: relative;
        overflow: hidden;
        border-radius: 22px;
        padding: 30px 34px 28px 34px;
        background: linear-gradient(116deg, #173F35 0%, #245B49 62%, #3D765B 100%);
        box-shadow: 0 14px 32px rgba(25,69,53,.13);
        margin-bottom: 22px;
    }
    .hero:after {
        content: '';
        position: absolute;
        width: 310px; height: 310px;
        border: 1px solid rgba(255,255,255,.12);
        border-radius: 50%;
        right: -70px; top: -175px;
        box-shadow: 0 0 0 28px rgba(255,255,255,.035), 0 0 0 62px rgba(255,255,255,.025);
    }
    .hero-kicker {
        color: #C9DDCE; font-size: 10px; font-weight: 700;
        letter-spacing: .17em; text-transform: uppercase;
        margin-bottom: 12px;
    }
    .hero-title {
        color: #FFFFFF; font: 800 clamp(25px, 3.1vw, 37px) 'Manrope', sans-serif;
        letter-spacing: -.045em; line-height: 1.13;
        max-width: 720px;
    }
    .hero-copy {
        color: #E0EBE1; font-size: 14px; line-height: 1.65;
        max-width: 720px; margin-top: 11px;
    }
    .hero-pill {
        display: inline-block; margin-top: 17px;
        border: 1px solid rgba(233,244,234,.35);
        color: #F3F8F2; background: rgba(255,255,255,.09);
        border-radius: 999px; padding: 6px 11px;
        font-size: 10px; font-weight: 700; letter-spacing: .09em;
    }
    .section-eyebrow {
        color: #72917B; text-transform: uppercase; letter-spacing: .15em;
        font-size: 10px; font-weight: 800; margin-bottom: 4px;
    }
    .section-title {
        font: 800 21px 'Manrope', sans-serif; color: var(--forest);
        letter-spacing: -.035em; margin-bottom: 4px;
    }
    .section-copy { color: var(--muted); font-size: 12px; line-height: 1.55; }
    .soft-card {
        background: #FFFFFF; border: 1px solid var(--line);
        border-radius: 16px; padding: 17px 18px;
        box-shadow: 0 4px 14px rgba(26,55,40,.035);
        min-height: 100px;
    }
    .soft-card-label {
        color: var(--muted); font-size: 11px; font-weight: 700;
        letter-spacing: .035em; margin-bottom: 9px;
    }
    .soft-card-value {
        color: var(--forest); font: 800 23px 'Manrope', sans-serif;
        letter-spacing: -.04em; line-height: 1.15;
    }
    .soft-card-foot { color: #819087; font-size: 10px; margin-top: 7px; }
    .prediction-card {
        background: white; border: 1px solid var(--line);
        border-radius: 18px; padding: 19px 20px;
        box-shadow: 0 5px 17px rgba(26,55,40,.045);
        min-height: 172px;
    }
    .prediction-card.primary {
        background: linear-gradient(155deg, #F0F6EF, #FFFFFF 78%);
        border: 1px solid #BCD2C0;
    }
    .prediction-tag {
        display: inline-block; border-radius: 999px; padding: 4px 8px;
        background: #EDF3ED; color: #50735A; font-size: 9px;
        font-weight: 800; letter-spacing: .08em; text-transform: uppercase;
    }
    .prediction-name { color: #62736A; font-size: 12px; font-weight: 700; margin-top: 11px; }
    .prediction-value { color: var(--forest); font: 800 31px 'Manrope', sans-serif; letter-spacing: -.05em; margin-top: 5px; }
    .prediction-desc { color: #87938B; font-size: 10px; line-height: 1.45; margin-top: 5px; }
    .note-box {
        border-left: 4px solid var(--amber); border-radius: 10px;
        background: #FBF5E8; padding: 12px 15px;
        color: #6B5934; font-size: 12px; line-height: 1.55;
    }
    .info-box {
        border: 1px solid var(--line); border-radius: 15px;
        background: #FFFFFF; padding: 16px 18px;
    }
    .info-title { color: var(--forest); font: 800 14px 'Manrope', sans-serif; margin-bottom: 6px; }
    .info-text { color: #6F7D74; font-size: 11px; line-height: 1.6; }
    .footer {
        border-top: 1px solid var(--line); margin-top: 30px;
        padding-top: 15px; display:flex; justify-content:space-between;
        color: #8A978E; font-size: 10px;
    }
    div[data-testid="stTabs"] button {
        border-radius: 10px 10px 0 0;
        font-weight: 700;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--forest) !important;
        border-bottom-color: var(--forest) !important;
    }
    .stButton button, .stDownloadButton button {
        border-radius: 10px; font-weight: 700;
        border: 1px solid #245B49;
    }
    .stButton button[kind="primary"] {
        background: var(--forest); color: white;
    }
    div[data-testid="stAlert"] { border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Data and model helpers
# -----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "File models_smc3.joblib tidak ditemukan. Pastikan file model berada di folder yang sama dengan app.py."
        )
    return joblib.load(MODEL_PATH)


def get_sample_history() -> pd.DataFrame:
    if not SAMPLE_PATH.exists():
        raise FileNotFoundError("File sample_history_24_jam.csv tidak ditemukan.")
    return pd.read_csv(SAMPLE_PATH, parse_dates=["DATE"])


def validate_history(raw: pd.DataFrame) -> tuple[pd.DataFrame | None, list[str]]:
    errors: list[str] = []
    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        errors.append("Kolom wajib tidak ditemukan: " + ", ".join(missing))
        return None, errors

    history = raw[REQUIRED_COLUMNS].copy()
    history["DATE"] = pd.to_datetime(history["DATE"], errors="coerce")
    for sensor in ["SMC1", "SMC2", "SMC3"]:
        history[sensor] = pd.to_numeric(history[sensor], errors="coerce")

    if history["DATE"].isna().any():
        errors.append("Kolom DATE memiliki tanggal kosong atau format tanggal tidak terbaca.")
    if history[["SMC1", "SMC2", "SMC3"]].isna().any().any():
        errors.append("Kolom SMC1, SMC2, atau SMC3 memiliki nilai kosong/non-numerik.")
    if len(history) != 24:
        errors.append(f"File harus berisi tepat 24 baris pengamatan; ditemukan {len(history)} baris.")
    if errors:
        return None, errors

    history = history.sort_values("DATE").reset_index(drop=True)
    if history["DATE"].duplicated().any():
        errors.append("Terdapat timestamp duplikat pada kolom DATE.")
    intervals = history["DATE"].diff().dropna()
    if not (intervals == pd.Timedelta(hours=1)).all():
        errors.append("Timestamp harus berurutan dengan interval tepat 1 jam tanpa jeda.")

    values = history[["SMC1", "SMC2", "SMC3"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        errors.append("Data sensor mengandung nilai tak hingga atau tidak valid.")
    if errors:
        return None, errors
    return history, errors


def make_feature_rows(history: pd.DataFrame, artifacts: dict):
    row_single = {
        f"SMC3_lag_{lag}": float(history["SMC3"].iloc[-1 - lag])
        for lag in range(24)
    }
    row_multi = {}
    for sensor in ["SMC1", "SMC2", "SMC3"]:
        for lag in range(24):
            row_multi[f"{sensor}_lag_{lag}"] = float(
                history[sensor].iloc[-1 - lag]
            )
    X_single = pd.DataFrame([row_single], columns=artifacts["single_features"])
    X_multi = pd.DataFrame([row_multi], columns=artifacts["multi_features"])
    return X_single, X_multi


def build_prediction(history: pd.DataFrame, artifacts: dict) -> dict:
    X_single, X_multi = make_feature_rows(history, artifacts)
    pred_single = float(artifacts["rf_single"].predict(X_single)[0])
    pred_multi = float(artifacts["rf_multi"].predict(X_multi)[0])
    baseline = float(history["SMC3"].iloc[-1])
    prediction_time = history["DATE"].iloc[-1]
    target_time = prediction_time + timedelta(hours=24)
    return {
        "prediction_time": prediction_time,
        "target_time": target_time,
        "baseline": baseline,
        "rf_single": pred_single,
        "rf_multi": pred_multi,
    }


def metric_card(label: str, value: str, foot: str) -> str:
    return f"""
    <div class="soft-card">
      <div class="soft-card-label">{label}</div>
      <div class="soft-card-value">{value}</div>
      <div class="soft-card-foot">{foot}</div>
    </div>
    """


def prediction_card(tag: str, name: str, value: float, desc: str, primary: bool = False) -> str:
    style = "primary" if primary else ""
    return f"""
    <div class="prediction-card {style}">
      <span class="prediction-tag">{tag}</span>
      <div class="prediction-name">{name}</div>
      <div class="prediction-value">{value:.4f}</div>
      <div class="prediction-desc">{desc}</div>
    </div>
    """


def section_heading(kicker: str, title: str, copy: str = ""):
    st.markdown(
        f'<div class="section-eyebrow">{kicker}</div>'
        f'<div class="section-title">{title}</div>'
        f'<div class="section-copy">{copy}</div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Main application
# -----------------------------------------------------------------------------
def main():
    st.markdown(
        """
        <div class="brand-row">
          <div class="brand-mark">S</div>
          <div>
            <div class="brand-name">SoilSense</div>
            <div class="brand-sub">Oil Palm Soil Monitoring</div>
          </div>
        </div>
        <div class="hero">
          <div class="hero-kicker">Machine Learning Project · Politeknik Caltex Riau</div>
          <div class="hero-title">Prediksi Kelembapan Tanah<br>untuk 24 Jam ke Depan</div>
          <div class="hero-copy">Membandingkan prediksi SMC3 pada kedalaman 42–68 cm melalui Persistence Baseline, Random Forest Single-depth, dan Random Forest Multidepth.</div>
          <span class="hero-pill">FORECAST HORIZON&nbsp; · &nbsp;24 JAM</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        artifacts = load_artifacts()
    except Exception as exc:
        st.error(f"Model gagal dimuat: {exc}")
        st.stop()

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-row" style="margin-bottom:8px">
              <div class="brand-mark">S</div>
              <div><div class="brand-name">Panel Input</div>
              <div class="brand-sub">Data sensor</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("Pilih sumber data untuk membentuk prediksi.")
        input_mode = st.radio(
            "Sumber data",
            ["Contoh dari dataset", "Unggah CSV 24 jam"],
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("**Format input**")
        st.caption(
            "CSV harus memiliki kolom DATE, SMC1, SMC2, dan SMC3 dengan tepat 24 pengamatan berurutan setiap satu jam."
        )
        template_bytes = SAMPLE_PATH.read_bytes() if SAMPLE_PATH.exists() else b""
        st.download_button(
            "Unduh template CSV",
            data=template_bytes,
            file_name="template_input_24_jam.csv",
            mime="text/csv",
            disabled=not bool(template_bytes),
            use_container_width=True,
        )
        st.divider()
        st.markdown("**Keterangan sensor**")
        for sensor, label in SENSOR_LABELS.items():
            st.caption(f"{sensor} · {label}")
        st.markdown(
            '<div class="info-text" style="margin-top:16px">Prototipe akademik. Tidak menggunakan data sensor real-time.</div>',
            unsafe_allow_html=True,
        )

    history = None
    data_label = ""
    errors: list[str] = []
    if input_mode == "Contoh dari dataset":
        try:
            history, errors = validate_history(get_sample_history())
            data_label = "Data contoh historis dari dataset sumber · bukan data real-time"
        except Exception as exc:
            errors = [str(exc)]
    else:
        uploaded = st.file_uploader(
            "Unggah CSV berisi 24 pengamatan per jam",
            type=["csv"],
            help="Gunakan template CSV yang tersedia di panel input.",
        )
        if uploaded is not None:
            try:
                history, errors = validate_history(pd.read_csv(uploaded))
                data_label = f"Sumber input: {uploaded.name}"
            except Exception as exc:
                errors = [f"File CSV tidak dapat dibaca: {exc}"]
        else:
            st.info("Unggah CSV untuk menampilkan hasil prediksi. Gunakan tombol template di panel input sebagai acuan format.")

    if errors:
        for error in errors:
            st.error(error)
        st.stop()
    if history is None:
        st.stop()

    prediction = build_prediction(history, artifacts)
    st.markdown(
        f'<div class="section-copy" style="margin:2px 0 15px 2px">{data_label}</div>',
        unsafe_allow_html=True,
    )

    tab_predict, tab_eval, tab_about = st.tabs(
        ["Prediksi", "Evaluasi Model", "Tentang Proyek"]
    )

    with tab_predict:
        section_heading(
            "Ringkasan input",
            "Kondisi pengamatan terakhir",
            "Prediksi menggunakan 24 observasi terakhir. Waktu target berada 24 jam setelah pengamatan terbaru.",
        )
        a, b, c = st.columns(3)
        with a:
            st.markdown(
                metric_card("JENDELA RIWAYAT", "24 jam", "24 data per sensor untuk input model"),
                unsafe_allow_html=True,
            )
        with b:
            st.markdown(
                metric_card("WAKTU PREDIKSI", prediction["prediction_time"].strftime("%d %b %Y · %H:%M"), "Waktu observasi terbaru (t)"),
                unsafe_allow_html=True,
            )
        with c:
            st.markdown(
                metric_card("WAKTU TARGET", prediction["target_time"].strftime("%d %b %Y · %H:%M"), "Estimasi 24 jam setelah waktu input"),
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        section_heading(
            "Output model",
            "Hasil prediksi SMC3",
            "Ketiga pendekatan memprediksi target yang sama menggunakan input waktu yang sama.",
        )
        p1, p2, p3 = st.columns(3)
        with p1:
            st.markdown(
                prediction_card(
                    "PEMBANDING", "Persistence Baseline", prediction["baseline"],
                    "Menggunakan nilai SMC3 terbaru sebagai prediksi 24 jam ke depan.", True
                ),
                unsafe_allow_html=True,
            )
        with p2:
            st.markdown(
                prediction_card(
                    "24 FITUR", "Random Forest Single-depth", prediction["rf_single"],
                    "Menggunakan riwayat SMC3 selama 24 jam pada satu kedalaman.",
                ),
                unsafe_allow_html=True,
            )
        with p3:
            st.markdown(
                prediction_card(
                    "72 FITUR", "Random Forest Multidepth", prediction["rf_multi"],
                    "Menggunakan riwayat SMC1, SMC2, dan SMC3 selama 24 jam.",
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        with st.container(border=True):
            section_heading(
                "Pola sensor",
                "Riwayat kelembapan 24 jam",
                "Perubahan nilai dari tiga kedalaman sensor pada periode input.",
            )
            chart_data = history.set_index("DATE")[["SMC1", "SMC2", "SMC3"]]
            st.line_chart(chart_data, height=320, use_container_width=True)
            latest = history.iloc[-1]
            x1, x2, x3 = st.columns(3)
            x1.metric("SMC1 · 0–10 cm", f"{latest['SMC1']:.4f}")
            x2.metric("SMC2 · 10–42 cm", f"{latest['SMC2']:.4f}")
            x3.metric("SMC3 · 42–68 cm", f"{latest['SMC3']:.4f}")

        with st.expander("Lihat tabel 24 pengamatan input"):
            st.dataframe(history, use_container_width=True, hide_index=True)

        if prediction["rf_single"] < artifacts["training_target_min"] or prediction["rf_single"] > artifacts["training_target_max"]:
            st.warning("Prediksi Random Forest Single-depth berada di luar rentang target training. Interpretasikan hasil dengan hati-hati.")
        if prediction["rf_multi"] < artifacts["training_target_min"] or prediction["rf_multi"] > artifacts["training_target_max"]:
            st.warning("Prediksi Random Forest Multidepth berada di luar rentang target training. Interpretasikan hasil dengan hati-hati.")

    with tab_eval:
        section_heading(
            "Pengujian historis",
            "Performa model pada data testing",
            "Metrik ini berasal dari evaluasi kronologis proyek (1.076 data testing), bukan dihitung ulang dari satu file input.",
        )
        metrics = artifacts["metrics"]
        metrics_df = pd.DataFrame(
            [
                {"Model": name, "MAE": values["MAE"], "RMSE": values["RMSE"]}
                for name, values in metrics.items()
            ]
        )
        st.dataframe(
            metrics_df.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        chart_left, chart_right = st.columns(2)
        with chart_left:
            with st.container(border=True):
                section_heading("METRIK 01", "Mean Absolute Error", "Semakin kecil nilai MAE, semakin rendah rata-rata kesalahan absolut.")
                st.bar_chart(metrics_df.set_index("Model")[["MAE"]], height=250)
        with chart_right:
            with st.container(border=True):
                section_heading("METRIK 02", "Root Mean Squared Error", "RMSE memberi penalti lebih besar pada kesalahan yang besar.")
                st.bar_chart(metrics_df.set_index("Model")[["RMSE"]], height=250)

        baseline_mae = metrics["Persistence Baseline"]["MAE"]
        baseline_rmse = metrics["Persistence Baseline"]["RMSE"]
        best_rf_mae = min(
            metrics["Random Forest Single-depth"]["MAE"],
            metrics["Random Forest Multidepth"]["MAE"],
        )
        best_rf_rmse = min(
            metrics["Random Forest Single-depth"]["RMSE"],
            metrics["Random Forest Multidepth"]["RMSE"],
        )
        if best_rf_mae > baseline_mae and best_rf_rmse > baseline_rmse:
            st.markdown(
                '<div class="note-box"><b>Catatan hasil eksperimen.</b> Pada pengujian historis proyek, Persistence Baseline memperoleh MAE dan RMSE lebih rendah daripada kedua Random Forest. Model Random Forest belum menunjukkan peningkatan akurasi pada periode testing ini.</div>',
                unsafe_allow_html=True,
            )
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div class="info-box"><div class="info-title">Cara membaca metrik</div><div class="info-text">MAE menunjukkan rata-rata besar kesalahan prediksi dalam satuan target. RMSE menonjolkan kesalahan yang besar. Kedua metrik digunakan bersama untuk menilai performa regresi.</div></div>',
            unsafe_allow_html=True,
        )

    with tab_about:
        section_heading(
            "Informasi akademik",
            "Tentang aplikasi dan model",
            "Prototipe demonstrasi untuk proyek Machine Learning prediksi kelembapan tanah pada perkebunan kelapa sawit.",
        )
        about1, about2 = st.columns(2)
        with about1:
            with st.container(border=True):
                st.markdown("**Rancangan eksperimen**")
                st.write("- Target: SMC3, kedalaman 42–68 cm.")
                st.write("- Horizon prediksi: 24 jam ke depan.")
                st.write("- Input: 24 pengamatan per sensor.")
                st.write("- Single-depth: 24 fitur riwayat SMC3.")
                st.write("- Multidepth: 72 fitur riwayat SMC1, SMC2, dan SMC3.")
        with about2:
            with st.container(border=True):
                st.markdown("**Konfigurasi model**")
                st.write("- Algoritma: Random Forest Regressor.")
                st.write("- Jumlah pohon: 100.")
                st.write("- Random state: 42.")
                st.write("- Training: 4.279 baris.")
                st.write("- Testing: 1.076 baris.")
                st.write("- Split: kronologis 80:20 dengan gap 24 jam.")

        st.markdown("<br>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("**Batasan penggunaan**")
            st.write(
                "Aplikasi menggunakan satu dataset dan satu lokasi pemantauan. Contoh input berasal dari data historis, bukan sensor real-time. Hasil prediksi merupakan keluaran model dan tidak dapat digunakan sebagai rekomendasi irigasi atau keputusan operasional."
            )
            st.write(
                f"Rentang target yang dipelajari saat training: {artifacts['training_target_min']:.4f}–{artifacts['training_target_max']:.4f}."
            )
        st.markdown(
            '<div class="info-box"><div class="info-title">Sumber dataset</div><div class="info-text">Wiratmoko, A., & Nugroho, A. P. (2026). Dataset for: Smart Multidepth Soil Sensing System with an Embedded Hydrothermal Root Zone Stress Index (HRZSI) in Hardpan-Limited Tropical Spodosol Oil Palm Systems (Version 3). Zenodo. DOI: 10.5281/zenodo.20092399 · Lisensi dataset: CC BY 4.0.</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="footer"><span>SoilSense · Machine Learning Project</span><span>Cinta Dwi Arianti · Politeknik Caltex Riau</span></div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
