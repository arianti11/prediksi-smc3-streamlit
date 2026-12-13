from __future__ import annotations

from pathlib import Path
from datetime import timedelta
import io

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models_smc3.joblib"
SAMPLE_PATH = BASE_DIR / "sample_history_24_jam.csv"
REQUIRED_COLUMNS = ["DATE", "SMC1", "SMC2", "SMC3"]

st.set_page_config(
    page_title="Prediksi Kelembapan Tanah SMC3",
    page_icon="🌱",
    layout="wide",
)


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
    # File input disusun dari waktu paling lama ke paling baru.
    # lag_0 = waktu terbaru (t), lag_1 = t-1 jam, ..., lag_23 = t-23 jam.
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


def main():
    st.title("Prediksi Kelembapan Tanah 24 Jam ke Depan")
    st.subheader("Studi kasus kelembapan tanah perkebunan kelapa sawit")
    st.write(
        "Aplikasi ini menggunakan riwayat sensor SMC1, SMC2, dan SMC3 untuk "
        "menampilkan prediksi SMC3 (kedalaman 42–68 cm) pada 24 jam berikutnya."
    )

    try:
        artifacts = load_artifacts()
    except Exception as exc:
        st.error(f"Model gagal dimuat: {exc}")
        st.stop()

    with st.sidebar:
        st.header("Input data")
        input_mode = st.radio(
            "Pilih sumber data",
            ["Contoh dari dataset", "Unggah CSV 24 jam"],
        )
        st.caption(
            "CSV wajib memiliki kolom DATE, SMC1, SMC2, dan SMC3 serta berisi "
            "24 pengamatan berurutan dengan interval satu jam."
        )
        template_bytes = SAMPLE_PATH.read_bytes() if SAMPLE_PATH.exists() else b""
        st.download_button(
            "Unduh contoh format CSV",
            data=template_bytes,
            file_name="template_input_24_jam.csv",
            mime="text/csv",
            disabled=not bool(template_bytes),
            use_container_width=True,
        )

    history = None
    data_label = ""
    if input_mode == "Contoh dari dataset":
        try:
            raw_history = get_sample_history()
            history, errors = validate_history(raw_history)
            data_label = "Contoh historis dari dataset sumber (bukan data real-time)."
        except Exception as exc:
            errors = [str(exc)]
    else:
        uploaded = st.file_uploader("Unggah CSV dengan 24 pengamatan per jam", type=["csv"])
        if uploaded is not None:
            try:
                raw_history = pd.read_csv(uploaded)
                history, errors = validate_history(raw_history)
                data_label = f"File yang diunggah: {uploaded.name}"
            except Exception as exc:
                errors = [f"File CSV tidak dapat dibaca: {exc}"]
        else:
            errors = []
            st.info("Unggah file CSV untuk menjalankan prediksi. Kamu juga dapat mengunduh contoh format CSV di sidebar.")

    if errors:
        for error in errors:
            st.error(error)
        st.stop()
    if history is None:
        st.stop()

    st.caption(data_label)
    prediction = build_prediction(history, artifacts)

    st.markdown("### Riwayat pengamatan yang digunakan")
    col1, col2, col3 = st.columns(3)
    col1.metric("Pengamatan", "24 jam")
    col2.metric("Waktu terakhir tersedia", prediction["prediction_time"].strftime("%d %b %Y, %H:%M"))
    col3.metric("Waktu target prediksi", prediction["target_time"].strftime("%d %b %Y, %H:%M"))

    with st.expander("Lihat 24 baris data input", expanded=False):
        st.dataframe(history, use_container_width=True, hide_index=True)

    st.markdown("### Hasil prediksi SMC3")
    c1, c2, c3 = st.columns(3)
    c1.metric("Persistence Baseline", f"{prediction['baseline']:.4f}")
    c2.metric("Random Forest Single-depth", f"{prediction['rf_single']:.4f}")
    c3.metric("Random Forest Multidepth", f"{prediction['rf_multi']:.4f}")
    st.caption(
        "Persistence Baseline menggunakan nilai SMC3 terakhir sebagai pembanding. "
        "Nilai di atas merupakan keluaran prediksi, bukan rekomendasi irigasi."
    )

    st.markdown("### Pola kelembapan 24 jam terakhir")
    chart_data = history.set_index("DATE")[["SMC1", "SMC2", "SMC3"]]
    st.line_chart(chart_data, use_container_width=True)

    st.markdown("### Performa pada pengujian historis")
    st.write(
        "Metrik berikut berasal dari pengujian kronologis pada dataset proyek, "
        "bukan hasil evaluasi terhadap file input yang baru diunggah."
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

    baseline_mae = metrics["Persistence Baseline"]["MAE"]
    best_rf_mae = min(
        metrics["Random Forest Single-depth"]["MAE"],
        metrics["Random Forest Multidepth"]["MAE"],
    )
    if best_rf_mae > baseline_mae:
        st.warning(
            "Pada data testing proyek, Persistence Baseline memiliki MAE lebih rendah "
            "daripada kedua Random Forest. Karena itu, aplikasi ini ditujukan sebagai "
            "prototipe demonstrasi dan belum layak digunakan sebagai dasar keputusan "
            "operasional atau rekomendasi irigasi."
        )

    with st.expander("Informasi model dan batasan"):
        st.write(
            "- Target: SMC3, kedalaman 42–68 cm, 24 jam setelah waktu input.\n"
            "- Single-depth: 24 fitur riwayat SMC3 (lag_0 sampai lag_23).\n"
            "- Multidepth: 72 fitur riwayat SMC1, SMC2, dan SMC3.\n"
            "- Algoritma: Random Forest Regressor, 100 pohon, random_state=42.\n"
            "- Data training: 4.279 baris; data testing: 1.076 baris; split kronologis 80:20 dengan gap 24 jam.\n"
            "- Hasil dibatasi pada satu dataset dan satu lokasi pengamatan."
        )
        if "training_target_min" in artifacts and "training_target_max" in artifacts:
            st.write(
                f"Rentang target training: {artifacts['training_target_min']:.4f} "
                f"sampai {artifacts['training_target_max']:.4f}."
            )
        ranges = artifacts.get("training_input_ranges", {})
        out_of_range = []
        for sensor in ["SMC1", "SMC2", "SMC3"]:
            if sensor in ranges:
                low, high = ranges[sensor]["min"], ranges[sensor]["max"]
                observed_low, observed_high = history[sensor].min(), history[sensor].max()
                if observed_low < low or observed_high > high:
                    out_of_range.append(
                        f"{sensor}: input {observed_low:.4f}–{observed_high:.4f}; "
                        f"rentang fitur training {low:.4f}–{high:.4f}"
                    )
        if out_of_range:
            st.warning(
                "Beberapa nilai input berada di luar rentang sensor yang ditemukan "
                "pada data training. Prediksi dapat kurang andal:\n\n- "
                + "\n- ".join(out_of_range)
            )

    st.divider()
    st.caption(
        "Proyek Machine Learning — Cinta Dwi Arianti | Politeknik Caltex Riau"
    )


if __name__ == "__main__":
    main()
