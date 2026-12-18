from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="UAS Machine Learning - Regresi",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
CANDIDATE_FILES = ["AmesHousing.csv", "train.csv"]


@st.cache_data
def load_data(file_source) -> pd.DataFrame:
    """Memuat dataset CSV dengan caching Streamlit."""
    return pd.read_csv(file_source)


def get_default_target(columns: list[str]) -> str:
    """Menentukan kolom target default: SalePrice jika ada, fallback ke W, lalu kolom numerik pertama."""
    if "SalePrice" in columns:
        return "SalePrice"
    if "W" in columns:
        return "W"
    return columns[0]


def is_id_column(col_name: str) -> bool:
    """Mengecek apakah nama kolom merupakan kolom pengenal/ID (ID, Id, Order, PID)."""
    return col_name.strip().lower() in {"id", "order", "pid"}


def build_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    n_estimators: int,
) -> Pipeline:
    """Membangun Pipeline preprocessing (ColumnTransformer) dan RandomForestRegressor."""
    transformers = []

    if numeric_cols:
        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_transformer, numeric_cols))

    if categorical_cols:
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", categorical_transformer, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    return model


def get_feature_names(
    preprocessor: ColumnTransformer,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> list[str]:
    """Mengambil nama fitur setelah transformasi ColumnTransformer dengan aman."""
    try:
        names = preprocessor.get_feature_names_out()
        return [name.split("__", 1)[-1] for name in names]
    except Exception:
        feature_names = list(numeric_cols)
        if categorical_cols and "cat" in preprocessor.named_transformers_:
            ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
            feature_names.extend(ohe.get_feature_names_out(categorical_cols).tolist())
        return feature_names


def main() -> None:
    st.title("📊 Aplikasi Web Machine Learning (Tugas UAS)")
    st.caption(
        "Alur lengkap End-to-End: Eksplorasi Data (EDA), Preprocessing, Pelatihan Random Forest, "
        "Evaluasi Metrik, dan Simulasi Prediksi."
    )

    # Muat data lokal (AmesHousing.csv / train.csv) atau sediakan fallback upload
    df = None
    data_source_label = ""
    available_files = [BASE_DIR / name for name in CANDIDATE_FILES if (BASE_DIR / name).exists()]

    if len(available_files) == 1:
        selected_path = available_files[0]
        df = load_data(selected_path)
        data_source_label = selected_path.name
    elif len(available_files) > 1:
        chosen_name = st.sidebar.selectbox(
            "Pilih File Dataset Lokal",
            options=[p.name for p in available_files],
            index=0,
        )
        selected_path = BASE_DIR / chosen_name
        df = load_data(selected_path)
        data_source_label = chosen_name
    else:
        st.warning(
            "File lokal `AmesHousing.csv` atau `train.csv` belum ditemukan di direktori aplikasi. "
            "Silakan unggah file CSV secara manual di bawah ini atau letakkan dataset di folder proyek."
        )
        uploaded_file = st.file_uploader("Unggah dataset CSV", type=["csv"])
        if uploaded_file is not None:
            df = load_data(uploaded_file)
            data_source_label = uploaded_file.name

    if df is None or df.empty:
        st.info("Menunggu dataset tersedia untuk memulai analisis.")
        st.stop()

    # Deteksi skema dataset (Ames Housing vs fallback Baseball / lainnya)
    has_sale_price = "SalePrice" in df.columns
    if not has_sale_price:
        fallback_note = "`W` (Wins)" if "W" in df.columns else "kolom target yang dipilih"
        st.warning(
            f"⚠️ **Catatan Skema Dataset:** Topik kelompok adalah *Ames Housing Dataset*, namun file "
            f"`{data_source_label}` yang tersedia tidak memiliki kolom `SalePrice`. "
            f"Aplikasi menggunakan target fallback {fallback_note}. Anda tetap dapat mengganti kolom target "
            f"secara dinamis melalui sidebar jika file diganti ke Ames Housing (`SalePrice`)."
        )

    numeric_all = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_all:
        st.error("Dataset tidak memiliki kolom numerik untuk target regresi.")
        st.stop()

    # ==================== SIDEBAR ====================
    st.sidebar.header("⚙️ Pengaturan Model & Fitur")

    default_target = get_default_target(numeric_all)
    target_col = st.sidebar.selectbox(
        "Pilih Kolom Target (y)",
        options=numeric_all,
        index=numeric_all.index(default_target),
    )

    candidate_features = [col for col in df.columns if col != target_col]
    default_features = [col for col in candidate_features if not is_id_column(col)]

    selected_features = st.sidebar.multiselect(
        "Pilih Fitur (X)",
        options=candidate_features,
        default=default_features,
        help="Kolom pengenal (ID/Id/Order/PID) dikecualikan secara default, namun dapat dipilih manual jika diperlukan.",
    )

    if not selected_features:
        st.error("Pilih minimal 1 kolom fitur pada sidebar untuk melanjutkan pemodelan.")
        st.stop()

    test_size = st.sidebar.slider(
        "Rasio Data Uji (test_size)",
        min_value=0.1,
        max_value=0.4,
        value=0.2,
        step=0.05,
    )

    n_estimators = st.sidebar.slider(
        "Jumlah Pohon RandomForest (n_estimators)",
        min_value=50,
        max_value=300,
        value=100,
        step=25,
    )

    show_top_corr = st.sidebar.checkbox("Tampilkan Korelasi Fitur Teratas", value=True)
    top_n_corr = st.sidebar.slider(
        "Jumlah Fitur Korelasi Teratas",
        min_value=3,
        max_value=max(3, min(20, len(numeric_all) - 1 if len(numeric_all) > 1 else 3)),
        value=min(10, max(3, len(numeric_all) - 1)),
        disabled=not show_top_corr,
    )

    # ==================== BAGIAN 1: EDA STANDAR ====================
    st.header("1. Exploratory Data Analysis (EDA) Standar")

    m1, m2, m3 = st.columns(3)
    m1.metric("Jumlah Baris", f"{df.shape[0]:,}")
    m2.metric("Jumlah Kolom", f"{df.shape[1]:,}")
    m3.metric("Total Missing Values", f"{int(df.isna().sum().sum()):,}")

    st.subheader("Pratinjau Data (10 Baris Pertama)")
    st.dataframe(df.head(10), use_container_width=True)

    col_eda_1, col_eda_2 = st.columns([1, 2])
    with col_eda_1:
        st.subheader(f"Ringkasan Statistik Target (`{target_col}`)")
        target_stats = df[target_col].describe().to_frame(name="Nilai")
        st.dataframe(target_stats, use_container_width=True)

    with col_eda_2:
        st.subheader(f"Distribusi Target (`{target_col}`)")
        fig_hist, ax_hist = plt.subplots(figsize=(7, 4))
        ax_hist.hist(df[target_col].dropna(), bins=25, color="#2563eb", edgecolor="white", alpha=0.85)
        ax_hist.set_xlabel(target_col)
        ax_hist.set_ylabel("Frekuensi")
        ax_hist.set_title(f"Histogram Distribusi {target_col}")
        ax_hist.grid(axis="y", linestyle="--", alpha=0.4)
        st.pyplot(fig_hist)
        plt.close(fig_hist)

    if show_top_corr:
        st.subheader(f"Korelasi Fitur Numerik terhadap `{target_col}` (Top {top_n_corr})")
        numeric_feature_cols = [c for c in selected_features if c in numeric_all]
        if numeric_feature_cols:
            corr_series = (
                df[numeric_feature_cols + [target_col]]
                .corr(numeric_only=True)[target_col]
                .drop(labels=[target_col], errors="ignore")
                .dropna()
            )
            top_corr = corr_series.reindex(
                corr_series.abs().sort_values(ascending=False).head(top_n_corr).index
            )
            if not top_corr.empty:
                fig_corr, ax_corr = plt.subplots(figsize=(8, max(3.5, len(top_corr) * 0.38)))
                colors = ["#16a34a" if v >= 0 else "#dc2626" for v in top_corr.sort_values().values]
                top_corr.sort_values().plot(kind="barh", ax=ax_corr, color=colors)
                ax_corr.axvline(0, color="black", linewidth=0.8)
                ax_corr.set_xlabel("Korelasi Pearson")
                ax_corr.set_title(f"Top {len(top_corr)} Korelasi Fitur terhadap {target_col}")
                ax_corr.grid(axis="x", linestyle="--", alpha=0.4)
                st.pyplot(fig_corr)
                plt.close(fig_corr)
            else:
                st.info("Tidak ada korelasi yang dapat dihitung untuk fitur terpilih.")
        else:
            st.info("Tidak ada fitur numerik yang dipilih untuk menghitung korelasi.")

    # ==================== BAGIAN 2: PREPROCESSING & MODELING ====================
    st.header("2. Preprocessing & Modeling")

    model_df = df[selected_features + [target_col]].dropna(subset=[target_col]).copy()
    X = model_df[selected_features]
    y = model_df[target_col]

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    pipeline = build_pipeline(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        n_estimators=n_estimators,
    )
    pipeline.fit(X_train, y_train)

    c_info1, c_info2, c_info3 = st.columns(3)
    c_info1.info(f"**Data Latih:** {len(X_train):,} baris")
    c_info2.info(f"**Data Uji:** {len(X_test):,} baris")
    c_info3.info(
        f"**Fitur:** {len(numeric_cols)} numerik, {len(categorical_cols)} kategorikal"
    )

    st.markdown(
        "- **Pipeline Numerik:** `SimpleImputer(strategy='median')` → `StandardScaler()`\n"
        "- **Pipeline Kategorikal:** "
        + (
            "`SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(handle_unknown='ignore')`"
            if categorical_cols
            else "_Tidak ada kolom kategorikal pada dataset ini (dilewati dengan aman)._"
        )
        + f"\n- **Model Regresi:** `RandomForestRegressor(n_estimators={n_estimators}, random_state=42)`"
    )

    # ==================== BAGIAN 3: EVALUASI METRIK & VISUALISASI ====================
    st.header("3. Evaluasi Metrik & Visualisasi")

    y_pred = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = r2_score(y_test, y_pred)

    e1, e2, e3 = st.columns(3)
    e1.metric("MAE (Mean Absolute Error)", f"{mae:,.4f}")
    e2.metric("RMSE (Root Mean Squared Error)", f"{rmse:,.4f}")
    e3.metric("R² Score", f"{r2:.4f}")

    col_eval_1, col_eval_2 = st.columns([1.2, 1])

    with col_eval_1:
        st.subheader("Actual vs Predicted")
        fig_scatter, ax_scatter = plt.subplots(figsize=(6.5, 5))
        ax_scatter.scatter(y_test, y_pred, alpha=0.7, color="#2563eb", edgecolors="white", linewidth=0.5)
        min_val = min(float(y_test.min()), float(y_pred.min()))
        max_val = max(float(y_test.max()), float(y_pred.max()))
        ax_scatter.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Garis Ideal (y = x)")
        ax_scatter.set_xlabel(f"Nilai Aktual ({target_col})")
        ax_scatter.set_ylabel(f"Nilai Prediksi ({target_col})")
        ax_scatter.set_title("Scatter Plot Actual vs Predicted")
        ax_scatter.legend()
        ax_scatter.grid(True, linestyle="--", alpha=0.4)
        st.pyplot(fig_scatter)
        plt.close(fig_scatter)

    with col_eval_2:
        st.subheader("Top 10 Feature Importances")
        preprocessor = pipeline.named_steps["preprocessor"]
        regressor = pipeline.named_steps["regressor"]
        feature_names = get_feature_names(preprocessor, numeric_cols, categorical_cols)
        importances = regressor.feature_importances_

        fi_df = (
            pd.DataFrame({"Fitur": feature_names, "Importance": importances})
            .sort_values(by="Importance", ascending=False)
            .head(10)
            .reset_index(drop=True)
        )
        fi_df["Importance (%)"] = (fi_df["Importance"] * 100).round(2)
        st.dataframe(fi_df, use_container_width=True)

    # ==================== BAGIAN 4: SIMULASI PREDIKSI SINGKAT ====================
    st.header("4. Simulasi Prediksi Real-Time")
    st.write(
        "Masukkan nilai untuk fitur-fitur utama di bawah ini. Fitur lain yang tidak ditampilkan "
        "pada form akan diisi otomatis menggunakan nilai median/modus dari data latih."
    )

    # Ambil maksimal 6 fitur teratas dari feature importance (yang cocok dengan nama kolom asli)
    top_raw_features = [f for f in fi_df["Fitur"].tolist() if f in selected_features][:6]
    if not top_raw_features:
        top_raw_features = selected_features[:6]

    with st.form("prediction_form"):
        input_values = {}
        cols_form = st.columns(2)
        for idx, feat in enumerate(top_raw_features):
            col_widget = cols_form[idx % 2]
            if feat in numeric_cols:
                col_min = float(X_train[feat].min())
                col_max = float(X_train[feat].max())
                col_med = float(X_train[feat].median())
                is_int_like = pd.api.types.is_integer_dtype(X_train[feat])
                step_val = 1.0 if is_int_like else max((col_max - col_min) / 100.0, 0.001)
                input_values[feat] = col_widget.number_input(
                    label=feat,
                    min_value=col_min,
                    max_value=col_max,
                    value=col_med,
                    step=step_val,
                )
            else:
                options = X_train[feat].dropna().unique().tolist()
                if not options:
                    options = ["Missing"]
                default_opt = X_train[feat].mode().iloc[0] if not X_train[feat].mode().empty else options[0]
                input_values[feat] = col_widget.selectbox(
                    label=feat,
                    options=options,
                    index=options.index(default_opt) if default_opt in options else 0,
                )

        submitted = st.form_submit_button("🔮 Prediksi Sekarang")

    if submitted:
        row_data = {}
        for feat in selected_features:
            if feat in input_values:
                row_data[feat] = input_values[feat]
            elif feat in numeric_cols:
                row_data[feat] = float(X_train[feat].median())
            else:
                mode_series = X_train[feat].mode()
                row_data[feat] = mode_series.iloc[0] if not mode_series.empty else None

        input_df = pd.DataFrame([row_data])
        pred_result = float(pipeline.predict(input_df)[0])
        st.success(f"**Hasil Prediksi `{target_col}`:** `{pred_result:,.4f}`")


if __name__ == "__main__":
    main()
