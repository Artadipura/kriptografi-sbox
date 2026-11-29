APLIKASI STREAMLIT — ENKRIPSI CITRA AES-128 DENGAN S-BOX HASIL KONSTRUKSI
UAS Kriptografi

Kelompok:
  Syafiq Akmal Fauzan       2404130118
  Muhammad Naufal Alghifari 2404130057
  Muhammad Falih Akbar      2404130054
  Hamdan Syakuro            2404130036

S-box dibangun dari permutasi acak 0-255 yang dioptimasi (Simulated Annealing
hibrid), tanpa polinomial / konstruksi aljabar.

MENJALANKAN (lokal) — dari dalam folder streamlit_app:
  pip install -r requirements.txt
  streamlit run app.py
  (jika perintah streamlit tidak dikenali: python -m streamlit run app.py)

DEPLOY (Streamlit Community Cloud):
  1. Unggah isi folder streamlit_app ke repository GitHub
     (app.py, requirements.txt, folder hasil_sbox/ berisi sbox_hasil.json).
  2. share.streamlit.io -> Create app -> pilih repo, branch, dan app.py -> Deploy.

CATATAN
  - S-box custom dibaca dari hasil_sbox/sbox_hasil.json (hasil notebook).
    Untuk mengganti S-box: jalankan ulang notebook, salin sbox_hasil.json yang baru ke sini.
  - File .bin hasil unduhan = 16 byte IV diikuti ciphertext.
