import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import altair as alt
import optuna
import lightgbm as lgb
from scipy.optimize import minimize_scalar
from sklearn.cluster import SpectralClustering
from sklearn.metrics import (silhouette_score, mean_absolute_error,
                             mean_squared_error, mean_absolute_percentage_error)
from tslearn.metrics import cdist_dtw

optuna.logging.set_verbosity(optuna.logging.WARNING)
st.set_page_config(page_title="Analisis Harga Pangan Jawa Timur", layout="wide")

FITUR = ["lag_1", "lag_7", "lag_14", "lag_30",
         "rolling_mean_7", "rolling_mean_14", "rolling_mean_30",
         "hari", "bulan", "hari_minggu", "tahun"]
NAMA_PARAMETER = ["learning_rate", "subsample", "colsample_bytree", "reg_lambda"]
BOUNDS = np.array([[0.01, 0.20], [0.60, 1.00], [0.60, 1.00], [0.00, 10.00]])


# ---------------- data ----------------
@st.cache_data(show_spinner="Membaca data...")
def baca_data(berkas):
    df = pd.read_excel(berkas)
    df = df.rename(columns={"18/98/2023": pd.Timestamp("2023-07-18"),
                            "22/23/2023": pd.Timestamp("2023-07-22")})
    wilayah = df["Kabupaten/Kota"].astype(str).str.strip()
    data = df.drop(columns=["Kabupaten/Kota"])
    data.columns = pd.to_datetime(data.columns)
    data = data.sort_index(axis=1).apply(pd.to_numeric, errors="coerce")
    jumlah_kosong = int(data.isna().sum().sum())
    data = data.interpolate(axis=1, method="linear", limit_direction="both")
    data.index = wilayah.values
    return data, jumlah_kosong


def cek_outlier(data):
    median = data.T.rolling(31, center=True, min_periods=8).median().T
    tanda = ((data / median - 1).abs() > 0.15).to_numpy()
    temuan = []
    for i, nama in enumerate(data.index):
        kolom = np.flatnonzero(tanda[i])
        if len(kolom) == 0:
            continue
        for blok in np.split(kolom, np.flatnonzero(np.diff(kolom) != 1) + 1):
            if len(blok) > 7:
                continue
            temuan.append({"Kabupaten/Kota": nama,
                           "Mulai": data.columns[blok[0]].date(),
                           "Selesai": data.columns[blok[-1]].date(),
                           "Harga tercatat": data.iloc[i, blok[0]],
                           "Median sekitar": median.iloc[i, blok[0]]})
    return pd.DataFrame(temuan)


# ---------------- clustering ----------------
@st.cache_data(show_spinner="Menghitung DTW dan clustering...")
def clustering(data):
    X = data.to_numpy(dtype=float)
    rentang = X.max(axis=1, keepdims=True) - X.min(axis=1, keepdims=True)
    X_scaled = (X - X.min(axis=1, keepdims=True)) / np.where(rentang == 0, 1, rentang)

    dtw = cdist_dtw(X_scaled[:, :, np.newaxis])
    sigma = np.median(dtw[dtw > 0])
    similarity = np.exp(-(dtw ** 2) / (2 * sigma ** 2))
    np.fill_diagonal(similarity, 1)

    skor, label = {}, {}
    for k in range(2, 9):
        model = SpectralClustering(n_clusters=k, affinity="precomputed",
                                   assign_labels="kmeans", random_state=42, n_init=20)
        label[k] = model.fit_predict(similarity) + 1
        skor[k] = silhouette_score(dtw, label[k], metric="precomputed")
    best_k = max(skor, key=skor.get)
    return dtw, skor, best_k, label[best_k]


# ---------------- prediksi ----------------
def buat_fitur(deret):
    d = pd.DataFrame({"Harga": deret})
    for k in [1, 7, 14, 30]:
        d[f"lag_{k}"] = d["Harga"].shift(k)
    for w in [7, 14, 30]:
        d[f"rolling_mean_{w}"] = d["Harga"].shift(1).rolling(w).mean()
    d["hari"], d["bulan"] = d.index.day, d.index.month
    d["hari_minggu"], d["tahun"] = d.index.dayofweek, d.index.year
    return d.dropna()


def buat_model(params):
    learning_rate, subsample, colsample, reg_lambda = params
    return lgb.LGBMRegressor(objective="regression", n_estimators=300, max_depth=6,
                             num_leaves=31, min_child_samples=20,
                             learning_rate=learning_rate, subsample=subsample, subsample_freq=1,
                             colsample_bytree=colsample, reg_lambda=reg_lambda,
                             random_state=42, n_jobs=1, deterministic=True,
                             force_row_wise=True, verbosity=-1)


def frank_wolfe(objective, max_iter=20, tol=1e-4):
    lower, upper = BOUNDS[:, 0], BOUNDS[:, 1]

    def convert(z):
        return lower + z * (upper - lower)

    z = np.full(len(lower), 0.5)
    best_z, best_loss = z.copy(), objective(convert(z))
    for _ in range(max_iter):
        current_loss = objective(convert(z))
        gradient = np.zeros(len(z))
        for i in range(len(z)):
            z_plus, z_minus = z.copy(), z.copy()
            z_plus[i] = min(1, z[i] + 1e-2)
            z_minus[i] = max(0, z[i] - 1e-2)
            gradient[i] = (objective(convert(z_plus)) - objective(convert(z_minus))) / (z_plus[i] - z_minus[i])
        s = np.where(gradient > 0, 0.0, 1.0)
        direction = s - z
        gap = np.dot(gradient, z - s)
        if current_loss < best_loss:
            best_loss, best_z = current_loss, z.copy()
        if gap <= tol:
            break

        def line_search(gamma):
            return objective(convert(z + gamma * direction))

        result = minimize_scalar(line_search, bounds=(0, 1), method="bounded")
        gamma = min([0.0, 1.0, result.x], key=line_search)
        if gamma == 0.0:
            break
        z = z + gamma * direction
        new_loss = objective(convert(z))
        if new_loss < best_loss:
            best_loss, best_z = new_loss, z.copy()
    return convert(best_z), best_loss


def metrik(aktual, prediksi):
    return {"MAE": mean_absolute_error(aktual, prediksi),
            "RMSE": np.sqrt(mean_squared_error(aktual, prediksi)),
            "MAPE (%)": mean_absolute_percentage_error(aktual, prediksi) * 100}


@st.cache_data(show_spinner="Melatih dan mengoptimasi model...")
def prediksi(deret):
    d = buat_fitur(deret)
    X, y = d[FITUR], d["Harga"]
    a, b = int(len(d) * 0.70), int(len(d) * 0.85)
    jumlah = [0]

    def objective(params):
        jumlah[0] += 1
        model = buat_model(params).fit(X.iloc[:a], y.iloc[:a])
        return np.sqrt(mean_squared_error(y.iloc[a:b], model.predict(X.iloc[a:b])))

    p_fw, rmse_fw = frank_wolfe(objective)
    n_latih = jumlah[0]

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(lambda t: objective([t.suggest_float(n, lo, hi)
                                        for n, (lo, hi) in zip(NAMA_PARAMETER, BOUNDS)]),
                   n_trials=n_latih)
    p_op = [study.best_params[n] for n in NAMA_PARAMETER]

    hasil = pd.DataFrame({"Harga Aktual": y.iloc[b:]})
    evaluasi, parameter = {}, {"Frank-Wolfe": p_fw, "Optuna": p_op}
    for metode, rmse_val in [("Frank-Wolfe", rmse_fw), ("Optuna", study.best_value)]:
        model = buat_model(parameter[metode]).fit(X.iloc[:b], y.iloc[:b])
        hasil[metode] = model.predict(X.iloc[b:])
        evaluasi[metode] = {"RMSE validasi": rmse_val, **metrik(y.iloc[b:], hasil[metode])}
    evaluasi["Naive (harga kemarin)"] = {"RMSE validasi": np.nan,
                                         **metrik(y.iloc[b:], X["lag_1"].iloc[b:])}
    tabel_param = pd.DataFrame(parameter, index=NAMA_PARAMETER)
    return hasil, pd.DataFrame(evaluasi).T, tabel_param, n_latih


@st.cache_data(show_spinner="Membuat ramalan...")
def ramalan(deret, params, hari):
    d = buat_fitur(deret)
    model = buat_model(params).fit(d[FITUR], d["Harga"])
    riwayat = deret.copy()
    awal = riwayat.index.max() + pd.Timedelta(days=1)
    for tgl in pd.date_range(awal, periods=hari):
        baris = {f"lag_{k}": riwayat.iloc[-k] for k in [1, 7, 14, 30]}
        for w in [7, 14, 30]:
            baris[f"rolling_mean_{w}"] = riwayat.iloc[-w:].mean()
        baris.update({"hari": tgl.day, "bulan": tgl.month,
                      "hari_minggu": tgl.dayofweek, "tahun": tgl.year})
        riwayat.loc[tgl] = model.predict(pd.DataFrame([baris])[FITUR])[0]
    return riwayat.loc[awal:]


def grafik(df):
    """Grafik garis dengan sumbu harga yang tidak dipaksa mulai dari nol."""
    panjang = (df.rename_axis("Tanggal").reset_index()
                 .melt("Tanggal", var_name="Seri", value_name="Harga").dropna())
    st.altair_chart(alt.Chart(panjang).mark_line().encode(
        x="Tanggal:T",
        y=alt.Y("Harga:Q", scale=alt.Scale(zero=False), title="Harga (Rp)"),
        color="Seri:N",
        tooltip=["Tanggal:T", "Seri:N", alt.Tooltip("Harga:Q", format=",.2f")],
    ).interactive(), width="stretch")


# ---------------- tampilan ----------------
st.title("Clustering dan Prediksi Harga Pangan Jawa Timur")

with st.sidebar:
    st.header("Data")
    komoditas = st.selectbox("Komoditas", ["Minyak Goreng", "Tepung Terigu", "Telur Ayam Ras"])
    berkas = st.file_uploader(f"Unggah file Excel {komoditas}", type="xlsx",
                              key=f"file_{komoditas}")

if berkas is None:
    st.info("Unggah file Excel di panel kiri. Format: kolom pertama 'Kabupaten/Kota', "
            "kolom berikutnya tanggal berisi harga harian.")
    st.stop()

data, jumlah_kosong = baca_data(berkas)
dtw, skor, best_k, label = clustering(data)

tab_data, tab_klaster, tab_prediksi, tab_ramalan = st.tabs(
    ["Data", "Clustering", "Prediksi", "Ramalan"])

with tab_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("Kabupaten/Kota", len(data))
    c2.metric("Hari pengamatan", data.shape[1])
    c3.metric("Nilai kosong (diinterpolasi)", jumlah_kosong)
    st.caption(f"Periode {data.columns.min():%d-%m-%Y} sampai {data.columns.max():%d-%m-%Y}")

    st.subheader("Grafik harga per wilayah")
    pilihan = st.multiselect("Wilayah", list(data.index), default=list(data.index[:3]))
    if pilihan:
        grafik(data.loc[pilihan].T.rename_axis(columns=None))

    st.subheader("Statistika deskriptif (Rp)")
    st.dataframe(pd.DataFrame({"Mean": data.mean(axis=1), "Median": data.median(axis=1),
                               "Minimum": data.min(axis=1), "Maximum": data.max(axis=1),
                               "Std. Deviasi": data.std(axis=1)}).round(2))

    st.subheader("Terindikasi outlier (data tidak diubah)")
    outlier = cek_outlier(data)
    if len(outlier):
        st.dataframe(outlier, hide_index=True)
    else:
        st.success("Tidak ada temuan.")

with tab_klaster:
    c1, c2 = st.columns(2)
    c1.metric("Jumlah klaster terbaik", best_k)
    c2.metric("Silhouette Score", f"{skor[best_k]:.4f}")

    st.subheader("Silhouette Score tiap K")
    st.line_chart(pd.DataFrame({"Silhouette": skor}))

    st.subheader("Anggota klaster")
    for kolom, k in zip(st.columns(best_k), range(1, best_k + 1)):
        anggota = data.index[label == k]
        kolom.markdown(f"**Klaster {k}** ({len(anggota)} wilayah)")
        kolom.dataframe(pd.DataFrame({"Kabupaten/Kota": anggota}), hide_index=True)

    with st.expander("Heatmap jarak DTW"):
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(dtw, xticklabels=data.index, yticklabels=data.index, cmap="viridis", ax=ax)
        st.pyplot(fig)
        plt.close(fig)

klaster = st.sidebar.selectbox("Klaster untuk prediksi", range(1, best_k + 1))
deret = data[label == klaster].mean(axis=0)

# tombol sekali klik; hasil disimpan per kombinasi data dan klaster
kunci = f"{komoditas}-{berkas.file_id}-{klaster}"
if st.sidebar.button("Jalankan prediksi", type="primary"):
    st.session_state[kunci] = True

with tab_prediksi:
    if not st.session_state.get(kunci):
        st.info("Klik **Jalankan prediksi** di panel kiri.")
    else:
        hasil, evaluasi, parameter, n_latih = prediksi(deret)
        st.subheader(f"{komoditas}, Klaster {klaster}: data uji")
        grafik(hasil)
        st.subheader("Evaluasi")
        st.dataframe(evaluasi.style.format("{:.4f}", na_rep="-"))
        terbaik = evaluasi.loc[["Frank-Wolfe", "Optuna"], "MAE"].min()
        naive = evaluasi.loc["Naive (harga kemarin)", "MAE"]
        if terbaik < naive:
            st.success("Model terbaik lebih akurat daripada tebakan 'harga besok = harga hari ini'.")
        else:
            st.warning("Model belum lebih akurat daripada tebakan 'harga besok = harga hari ini'.")
        st.subheader("Hiperparameter terbaik")
        st.dataframe(parameter)
        st.caption(f"Tiap metode melatih model sebanyak {n_latih} kali saat optimasi.")
        st.download_button("Unduh hasil prediksi (CSV)",
                           hasil.to_csv().encode(), f"prediksi_klaster_{klaster}.csv")

with tab_ramalan:
    if not st.session_state.get(kunci):
        st.info("Klik **Jalankan prediksi** di panel kiri terlebih dahulu.")
    else:
        _, _, parameter, _ = prediksi(deret)
        hari = st.slider("Jumlah hari ke depan", 7, 30, 30)
        metode = st.radio("Metode optimasi", ["Frank-Wolfe", "Optuna"], horizontal=True)
        r = ramalan(deret, parameter[metode].tolist(), hari)
        grafik(pd.DataFrame({"Harga Aktual": deret.iloc[-90:], "Ramalan": r}))
        st.dataframe(r.rename("Ramalan (Rp)").round(2))
        st.caption("Ramalan belum teruji. Galat dapat menumpuk karena hasil ramalan "
                   "dipakai kembali sebagai masukan.")
