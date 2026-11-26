import re
import joblib
import numpy as np
from flask import Flask, render_template, request
from train_jst import bersihkan_teks

app = Flask(__name__)

# Muat paket model JST yang sudah dilatih oleh train_jst.py
paket = joblib.load("model_jst.joblib")
jst = paket["jst"]
tfidf = paket["tfidf"]
kamus_alay = paket["kamus_alay"]
daftar_kasar = paket["daftar_kasar"]
info_evaluasi = paket["info_evaluasi"]


# Fungsi untuk memeriksa apakah masukan pengguna valid
def validasi_masukan(teks):
    teks_rapi = teks.strip()
    if not teks_rapi:
        return "Masukan tidak boleh kosong. Silakan tulis komentar terlebih dahulu."

    if len(teks_rapi) > 500:
        return "Komentar terlalu panjang (maksimal 500 karakter)."

    # Cek apakah ada huruf sama sekali (menolak jika hanya angka, simbol, atau emoji)
    if not re.search(r"[a-zA-Z]", teks_rapi):
        return "Komentar harus mengandung huruf, tidak boleh hanya simbol, angka, atau emoji."

    # Hitung jumlah kata yang mengandung huruf (minimal 3 kata)
    kata_huruf = re.findall(r"[a-zA-Z]+", teks_rapi)
    if len(kata_huruf) < 3:
        return "Komentar terlalu pendek. Masukkan minimal 3 kata untuk dianalisis."

    return None


# Fungsi untuk menganalisis komentar menggunakan JST
def analisis_komentar(teks_asli):
    # 1. Praproses teks dan hitung skor (probabilitas) dari JST
    teks_bersih = bersihkan_teks(teks_asli, kamus_alay)
    vektor = tfidf.transform([teks_bersih])
    skor_menghina = float(jst.predict_proba(vektor)[0][1])

    # 2. Tentukan segmen dengan ambang batas (threshold) 0,50
    apakah_menghina = skor_menghina >= 0.50

    # 3. Cari kata kasar yang cocok dengan daftar abusive.csv
    kata_asli = re.findall(r"[a-z0-9]+", teks_asli.lower())
    kata_bersih = teks_bersih.split()
    semua_kata = kata_asli + kata_bersih

    kata_kasar_ditemukan = []
    for k in semua_kata:
        if k in daftar_kasar and k not in kata_kasar_ditemukan:
            kata_kasar_ditemukan.append(k)

    # 4. Hitung kata dengan pengaruh terbesar menuju kelas Menghina (metode occlusion sederhana)
    # Caranya: hapus satu per satu kata dari teks_bersih, lalu lihat kata mana yang paling menurunkan skor menghina
    kata_unik = list(dict.fromkeys(kata_bersih))
    kata_pengaruh = None
    selisih_terbesar = 0.0

    for k in kata_unik:
        sisa_kata = [w for w in kata_bersih if w != k]
        teks_tanpa_k = " ".join(sisa_kata)
        skor_baru = float(jst.predict_proba(tfidf.transform([teks_tanpa_k]))[0][1])
        selisih = skor_menghina - skor_baru

        if selisih > selisih_terbesar:
            selisih_terbesar = selisih
            kata_pengaruh = k

    return {
        "menghina": apakah_menghina,
        "segmen": "Menghina" if apakah_menghina else "Bukan Menghina",
        "skor": skor_menghina,
        "skor_teks": f"{skor_menghina:.2f}".replace(".", ","),
        "persen_bar": round(skor_menghina * 100, 1),
        "kata_kasar": kata_kasar_ditemukan,
        "kata_pengaruh": kata_pengaruh,
        "nilai_pengaruh": f"{selisih_terbesar:+.2f}".replace(".", ","),
        "pengaruh_positif": selisih_terbesar >= 0.10,
    }


# Fungsi untuk membedah langkah demi langkah perhitungan JST (untuk halaman Visualisasi)
def simulasi_jst(teks_asli):
    # Tahap 1: Praproses teks secara bertahap agar perubahannya terlihat jelas
    teks_kecil = str(teks_asli).lower()
    teks_tanpa_penanda = re.sub(r"\b(user|url|rt)\b", " ", teks_kecil)
    teks_tanpa_ulang = re.sub(r"(.)\1{2,}", r"\1", teks_tanpa_penanda)
    teks_huruf_angka = " ".join(re.sub(r"[^a-z0-9\s]", " ", teks_tanpa_ulang).split())

    kata_awal = teks_huruf_angka.split()
    perubahan_alay = []
    kata_baku = []
    for k in kata_awal:
        baku = kamus_alay.get(k, k)
        kata_baku.append(baku)
        if baku != k and (k, baku) not in perubahan_alay:
            perubahan_alay.append((k, baku))

    teks_bersih = " ".join(kata_baku)

    # Tahap 2: Ekstraksi fitur TF-IDF (3.000 neuron masukan)
    vektor = tfidf.transform([teks_bersih])
    nama_fitur = tfidf.get_feature_names_out()
    indeks_aktif = vektor.nonzero()[1]

    fitur_aktif = []
    for idx in indeks_aktif:
        fitur_aktif.append({
            "indeks": int(idx) + 1,
            "kata": str(nama_fitur[idx]),
            "nilai": float(vektor[0, idx]),
            "nilai_teks": f"{float(vektor[0, idx]):.4f}".replace(".", ","),
            "persen": round(float(vektor[0, idx]) * 100, 1),
        })
    fitur_aktif.sort(key=lambda x: x["nilai"], reverse=True)

    kata_bersih_unik = list(dict.fromkeys(teks_bersih.split()))
    kata_dikenal_set = set(tfidf.vocabulary_.keys())
    kata_tidak_dikenal = []
    for k in kata_bersih_unik:
        if k not in kata_dikenal_set:
            kata_tidak_dikenal.append(k)

    # Tahap 3: Perhitungan maju (Forward Pass) di dalam JST
    # Rumus Hidden Layer: h = sigmoid(X * W1 + b1)
    z_hidden = vektor.dot(jst.coefs_[0])[0] + jst.intercepts_[0]
    aktivasi_hidden = 1.0 / (1.0 + np.exp(-z_hidden))

    neuron_hidden = []
    for i in range(len(aktivasi_hidden)):
        bobot_out = float(jst.coefs_[1][i, 0])
        nilai_h = float(aktivasi_hidden[i])
        neuron_hidden.append({
            "nomor": i + 1,
            "z_teks": f"{float(z_hidden[i]):+.2f}".replace(".", ","),
            "nilai": nilai_h,
            "nilai_teks": f"{nilai_h:.2f}".replace(".", ","),
            "bobot_out": bobot_out,
            "bobot_out_teks": f"{bobot_out:+.2f}".replace(".", ","),
            "arah_menghina": bobot_out > 0,
            "y_pos": 56 + i * 23,
            "cy": 65.5 + i * 23,
        })

    # Rumus Output Layer: skor = sigmoid(h * W2 + b2)
    z_output = float(np.dot(aktivasi_hidden, jst.coefs_[1][:, 0]) + jst.intercepts_[1][0])
    skor_menghina = float(1.0 / (1.0 + np.exp(-z_output)))
    apakah_menghina = skor_menghina >= 0.50

    # Siapkan maksimal 5 fitur aktif teratas untuk digambar pada diagram SVG
    fitur_svg = []
    for idx_urut, item in enumerate(fitur_aktif[:5]):
        y_box = 70 + idx_urut * 54
        fitur_svg.append({
            **item,
            "y_box": y_box,
            "cy": y_box + 18,
        })

    # Tahap 4: Uji penghapusan kata satu per satu (Word Occlusion) & cek abusive.csv
    kata_semua = re.findall(r"[a-z0-9]+", teks_asli.lower()) + teks_bersih.split()
    kata_kasar = list(dict.fromkeys([k for k in kata_semua if k in daftar_kasar]))

    daftar_occlusion = []
    kata_terbesar = None
    selisih_terbesar = 0.0
    semua_kata_bersih = teks_bersih.split()

    for k in kata_bersih_unik:
        sisa = [w for w in semua_kata_bersih if w != k]
        skor_tanpa = float(jst.predict_proba(tfidf.transform([" ".join(sisa)]))[0][1])
        selisih = skor_menghina - skor_tanpa
        if selisih > selisih_terbesar:
            selisih_terbesar = selisih
            kata_terbesar = k
        daftar_occlusion.append({
            "kata": k,
            "skor_tanpa_teks": f"{skor_tanpa:.2f}".replace(".", ","),
            "selisih": selisih,
            "selisih_teks": f"{selisih:+.2f}".replace(".", ","),
        })

    return {
        "teks_asli": teks_asli,
        "teks_huruf_angka": teks_huruf_angka,
        "perubahan_alay": perubahan_alay,
        "teks_bersih": teks_bersih,
        "fitur_aktif": fitur_aktif,
        "fitur_svg": fitur_svg,
        "jumlah_aktif": len(fitur_aktif),
        "jumlah_nol": 3000 - len(fitur_aktif),
        "kata_tidak_dikenal": kata_tidak_dikenal,
        "neuron_hidden": neuron_hidden,
        "z_output_teks": f"{z_output:+.2f}".replace(".", ","),
        "bias_output_teks": f"{float(jst.intercepts_[1][0]):+.2f}".replace(".", ","),
        "skor_teks": f"{skor_menghina:.2f}".replace(".", ","),
        "persen_bar": round(skor_menghina * 100, 1),
        "menghina": apakah_menghina,
        "segmen": "Menghina" if apakah_menghina else "Bukan Menghina",
        "kata_kasar": kata_kasar,
        "daftar_occlusion": daftar_occlusion,
        "kata_terbesar": kata_terbesar if selisih_terbesar > 0.02 else None,
    }


@app.route("/", methods=["GET", "POST"])
def beranda():
    komentar = ""
    pesan_error = None
    hasil = None

    if request.method == "POST":
        komentar = request.form.get("komentar", "")
        pesan_error = validasi_masukan(komentar)
        if not pesan_error:
            hasil = analisis_komentar(komentar)

    return render_template(
        "index.html",
        komentar=komentar,
        pesan_error=pesan_error,
        hasil=hasil,
        info=info_evaluasi,
    )


@app.route("/visualisasi", methods=["GET", "POST"])
def visualisasi():
    contoh_default = "@kompascom Menteri itu goblokkk dan ga berguna!!"
    komentar = contoh_default
    pesan_error = None

    if request.method == "POST":
        komentar = request.form.get("komentar", "")
        pesan_error = validasi_masukan(komentar)

    # Jika masukan valid gunakan komentar pengguna, jika tidak tampilkan contoh default di diagram
    teks_disimulasikan = komentar if not pesan_error else contoh_default
    sim = simulasi_jst(teks_disimulasikan)

    return render_template(
        "visualisasi.html",
        komentar=komentar,
        pesan_error=pesan_error,
        sim=sim,
        info=info_evaluasi,
        jumlah_iterasi=int(getattr(jst, "n_iter_", 41)),
    )


if __name__ == "__main__":
    app.run(debug=True, port=8000)
