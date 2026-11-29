"""
Aplikasi Streamlit — S-box dari Permutasi Acak 0–255 (Optimasi SA Hibrid) dan Demo AES-128 CBC
UAS Kriptografi

Kelompok:
  Syafiq Akmal Fauzan       2404130118
  Muhammad Naufal Alghifari 2404130057
  Muhammad Falih Akbar      2404130054
  Hamdan Syakuro            2404130036

Menjalankan:  pip install -r requirements.txt  lalu  streamlit run app.py
S-box custom dibaca dari hasil_sbox/sbox_hasil.json (keluaran notebook).
"""
import hashlib
import io
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="S-box Permutasi + AES-128 CBC", layout="wide")
DIR = Path(__file__).parent

# =====================================================================
# 1. GF(2^8): hanya untuk S-box AES pembanding dan MixColumns
# =====================================================================
def gmul(a, b, m=0x11B):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a & 0x100:
            a ^= m
        b >>= 1
    return r


PAR = np.array([bin(i).count("1") & 1 for i in range(256)], dtype=np.uint8)
V = np.arange(256, dtype=np.uint8)


@st.cache_data(show_spinner=False)
def sbox_aes():
    inv = np.zeros(256, dtype=int)
    for a in range(1, 256):
        for b in range(1, 256):
            if gmul(a, b) == 1:
                inv[a] = b
                break
    baris = [int(s[::-1], 2) for s in ["10001111", "11000111", "11100011", "11110001",
                                        "11111000", "01111100", "00111110", "00011111"]]
    lin = np.zeros(256, dtype=np.uint8)
    for i, r in enumerate(baris):
        lin |= (PAR[V & r] << i).astype(np.uint8)
    return (lin[inv] ^ 0x63).astype(np.uint8)


@st.cache_data(show_spinner=False)
def sbox_44():
    """S-box44 artikel rujukan 2025 (invers GF + affine sirkulan) — hanya pembanding."""
    S_aes_inv = np.zeros(256, dtype=int)
    for a in range(1, 256):
        for b in range(1, 256):
            if gmul(a, b) == 1:
                S_aes_inv[a] = b
                break
    s = format(0b01010111, "08b")
    baris = [int((s[-i:] + s[:-i] if i else s)[::-1], 2) for i in range(8)]
    lin = np.zeros(256, dtype=np.uint8)
    for i, r in enumerate(baris):
        lin |= (PAR[V & r] << i).astype(np.uint8)
    return (lin[S_aes_inv] ^ 0x63).astype(np.uint8)


@st.cache_data(show_spinner=False)
def muat_sbox():
    for p in [DIR / "hasil_sbox" / "sbox_hasil.json", DIR / "sbox_hasil.json"]:
        if p.exists():
            d = json.loads(p.read_text())
            return np.array(d["sbox"], dtype=np.uint8), d
    return sbox_aes(), {"parameter": {"metode": "file sbox_hasil.json tidak ditemukan — memakai S-box AES"}}


def invers(S):
    I = np.zeros(256, dtype=np.uint8)
    I[S] = V
    return I


# =====================================================================
# 2. Fungsi penilai S-box
# =====================================================================
def fwht(F):
    F = F.astype(np.int32).copy()
    h = 1
    while h < 256:
        F = F.reshape(*F.shape[:-1], 256 // (2 * h), 2, h)
        a, b = F[..., 0, :], F[..., 1, :]
        F = np.stack([a + b, a - b], axis=-2).reshape(*F.shape[:-3], 256)
        h *= 2
    return F


PASANGAN = [(j, k) for j in range(8) for k in range(j + 1, 8)]
MASK2 = np.array([(1 << j) | (1 << k) for j, k in PASANGAN])
XFLIP = np.array([V ^ (1 << i) for i in range(8)])


def matriks_sac(S):
    d = (S[None, :] ^ S[XFLIP])[:, None, :]
    sac = ((d >> np.arange(8, dtype=np.uint8)[None, :, None]) & 1).mean(-1)
    bic = PAR[d & MASK2.astype(np.uint8)[None, :, None]].mean(-1)
    return sac, bic


def siklus(S):
    lihat = np.zeros(256, bool)
    out = []
    for x in range(256):
        if lihat[x]:
            continue
        n, y = 0, x
        while not lihat[y]:
            lihat[y] = True
            y = int(S[y])
            n += 1
        out.append(n)
    return sorted(out)


def derajat(S):
    F = PAR[S[None, :] & np.arange(1, 256)[:, None]].astype(np.uint8)
    for k in range(8):
        F = F.reshape(255, -1, 2, 1 << k)
        F[:, :, 1, :] ^= F[:, :, 0, :]
        F = F.reshape(255, 256)
    w = np.array([bin(m).count("1") for m in range(256)])
    return int(min(w[F[b] == 1].max() for b in range(255)))


@st.cache_data(show_spinner=False)
def nilai_sbox(S_tuple):
    S = np.array(S_tuple, dtype=np.uint8)
    W = np.abs(fwht(1 - 2 * PAR[S[None, :] & np.arange(1, 256)[:, None]].astype(np.int32)))
    Wb = np.abs(fwht(1 - 2 * PAR[S[None, :] & MASK2[:, None]].astype(np.int32)))
    sac, bic = matriks_sac(S)
    du = max(np.bincount(S ^ S[V ^ dx], minlength=256).max() for dx in range(1, 256))
    cyc = siklus(S)
    return {
        "Balance": all(int(((S >> j) & 1).sum()) == 128 for j in range(8)),
        "Bijektif": len(set(S.tolist())) == 256,
        "NL": int(128 - W.max() // 2), "SAC": float(sac.mean()),
        "BIC-NL": int(128 - Wb.max() // 2), "BIC-SAC": float(bic.mean()),
        "LAP": float(W[:, 1:].max() / 512), "DAP": float(du / 256), "DU": int(du),
        "SAC maks dev": float(np.abs(sac - .5).max()),
        "Titik tetap": int((S == V).sum() + (S == (V ^ 0xFF)).sum()),
        "Siklus (jumlah / min / maks)": f"{len(cyc)} / {cyc[0]} / {cyc[-1]}",
        "Derajat aljabar": derajat(S),
    }


# =====================================================================
# 3. AES-128 mode CBC dengan S-box sembarang
# =====================================================================
RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]
SR = [0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11]
ISR = [0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3]
MUL = {k: [gmul(a, k) for a in range(256)] for k in (2, 3, 9, 11, 13, 14)}


class AES128:
    def __init__(self, kunci, sbox):
        assert len(kunci) == 16
        self.sb = [int(v) for v in sbox]
        self.isb = [0] * 256
        for x, y in enumerate(self.sb):
            self.isb[y] = x
        w = [list(kunci[4 * i:4 * i + 4]) for i in range(4)]
        for i in range(4, 44):
            t = w[i - 1][:]
            if i % 4 == 0:
                t = [self.sb[b] for b in t[1:] + t[:1]]
                t[0] ^= RCON[i // 4 - 1]
            w.append([a ^ b for a, b in zip(w[i - 4], t)])
        self.rk = [sum(w[4 * r:4 * r + 4], []) for r in range(11)]

    def enk_blok(self, blk):
        sb, rk, M2, M3 = self.sb, self.rk, MUL[2], MUL[3]
        s = [a ^ b for a, b in zip(blk, rk[0])]
        for r in range(1, 10):
            s = [sb[s[i]] for i in SR]
            t = []
            for c in range(0, 16, 4):
                a0, a1, a2, a3 = s[c:c + 4]
                t += [M2[a0] ^ M3[a1] ^ a2 ^ a3, a0 ^ M2[a1] ^ M3[a2] ^ a3,
                      a0 ^ a1 ^ M2[a2] ^ M3[a3], M3[a0] ^ a1 ^ a2 ^ M2[a3]]
            s = [a ^ b for a, b in zip(t, rk[r])]
        s = [sb[s[i]] for i in SR]
        return bytes(a ^ b for a, b in zip(s, rk[10]))

    def dek_blok(self, blk):
        isb, rk = self.isb, self.rk
        M9, M11, M13, M14 = MUL[9], MUL[11], MUL[13], MUL[14]
        s = [a ^ b for a, b in zip(blk, rk[10])]
        for r in range(9, 0, -1):
            s = [isb[s[i]] for i in ISR]
            s = [a ^ b for a, b in zip(s, rk[r])]
            t = []
            for c in range(0, 16, 4):
                a0, a1, a2, a3 = s[c:c + 4]
                t += [M14[a0] ^ M11[a1] ^ M13[a2] ^ M9[a3], M9[a0] ^ M14[a1] ^ M11[a2] ^ M13[a3],
                      M13[a0] ^ M9[a1] ^ M14[a2] ^ M11[a3], M11[a0] ^ M13[a1] ^ M9[a2] ^ M14[a3]]
            s = t
        s = [isb[s[i]] for i in ISR]
        return bytes(a ^ b for a, b in zip(s, rk[0]))

    def enkripsi(self, data, iv):
        n = 16 - len(data) % 16
        data = bytes(data) + bytes([n]) * n
        out, prev = bytearray(), iv
        for i in range(0, len(data), 16):
            prev = self.enk_blok([a ^ b for a, b in zip(data[i:i + 16], prev)])
            out += prev
        return bytes(out)

    def dekripsi(self, ct, iv):
        out, prev = bytearray(), iv
        for i in range(0, len(ct), 16):
            blk = ct[i:i + 16]
            out += bytes(a ^ b for a, b in zip(self.dek_blok(blk), prev))
            prev = blk
        n = out[-1]
        if not 1 <= n <= 16 or out[-n:] != bytes([n]) * n:
            raise ValueError("padding tidak valid (kunci/IV salah)")
        return bytes(out[:-n])


def kunci_dari(teks):
    """32 karakter hex dipakai langsung; selain itu diturunkan dengan SHA-256 (16 byte pertama)."""
    t = teks.strip()
    try:
        if len(t) == 32:
            return bytes.fromhex(t)
    except ValueError:
        pass
    return hashlib.sha256(t.encode()).digest()[:16]


def iv_dari(teks):
    try:
        b = bytes.fromhex(teks.strip())
        if len(b) == 16:
            return b
    except ValueError:
        pass
    return None


# =====================================================================
# 4. Metrik citra
# =====================================================================
def entropi(a):
    p = np.bincount(a.ravel(), minlength=256) / a.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def entropi_citra(a):
    return entropi(a) if a.ndim == 2 else float(np.mean([entropi(a[..., k]) for k in range(3)]))


def chi2(a):
    if a.ndim == 3:
        return max(chi2(a[..., k]) for k in range(3))
    o = np.bincount(a.ravel(), minlength=256)
    e = a.size / 256
    return float(((o - e) ** 2 / e).sum())


def korelasi(a):
    if a.ndim == 3:
        return tuple(np.mean([korelasi(a[..., k]) for k in range(3)], axis=0))
    a = a.astype(float)
    pas = [(a[:, :-1], a[:, 1:]), (a[:-1, :], a[1:, :]), (a[:-1, :-1], a[1:, 1:])]
    hasil = []
    for x, y in pas:
        if x.std() == 0 or y.std() == 0:
            hasil.append(1.0)
        else:
            hasil.append(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]))
    return tuple(hasil)


def npcr_uaci(c1, c2):
    a, b = c1.astype(int), c2.astype(int)
    return float((a != b).mean() * 100), float((np.abs(a - b) / 255).mean() * 100)


def batas_wu(n, F=255):
    """Batas kritis NPCR / UACI (Wu dkk., 2011), alpha = 0,05."""
    npcr = (F - 1.6449 * math.sqrt(F / n)) / (F + 1) * 100
    mu = (F + 2) / (3 * F + 3)
    sd = math.sqrt((F + 2) * (F ** 2 + 2 * F + 3) / (18 * (F + 1) ** 2 * F * n))
    return npcr, (mu - 1.96 * sd) * 100, (mu + 1.96 * sd) * 100


def enk_citra(arr, aes, iv):
    ct = aes.enkripsi(arr.tobytes(), iv)
    return ct, np.frombuffer(ct[:arr.size], dtype=np.uint8).reshape(arr.shape)


def hist_fig(arr, judul, warna):
    fig, ax = plt.subplots(figsize=(4.2, 2.5))
    if arr.ndim == 2:
        ax.hist(arr.ravel(), bins=256, range=(0, 255), color=warna)
    else:
        for k, c in enumerate(["#c0392b", "#27ae60", "#2e86c1"]):
            ax.hist(arr[..., k].ravel(), bins=256, range=(0, 255), color=c, alpha=.5)
    ax.set_title(judul, fontsize=9)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig


def preset(nama, ukuran):
    p = DIR / "assets" / nama
    img = Image.open(p) if p.exists() else Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (256, 1)))
    return img


# =====================================================================
# 5. Antarmuka
# =====================================================================
SBOX, META = muat_sbox()
SAES, S44 = sbox_aes(), sbox_44()
N_BARU, N_AES, N_44 = (nilai_sbox(tuple(x.tolist())) for x in (SBOX, SAES, S44))

with st.sidebar:
    st.header("S-box Permutasi + AES")
    st.caption(META.get("parameter", {}).get("metode", ""))
    st.metric("NL", N_BARU["NL"], f"{N_BARU['NL'] - N_AES['NL']} vs AES")
    st.metric("SAC", f"{N_BARU['SAC']:.5f}", f"simpangan {abs(N_BARU['SAC'] - .5):.5f} (AES {abs(N_AES['SAC'] - .5):.5f})",
              delta_color="off")
    st.metric("BIC-SAC", f"{N_BARU['BIC-SAC']:.5f}", f"simpangan {abs(N_BARU['BIC-SAC'] - .5):.5f} (AES {abs(N_AES['BIC-SAC'] - .5):.5f})",
              delta_color="off")
    st.metric("DU / titik tetap", f"{N_BARU['DU']} / {N_BARU['Titik tetap']}")
    st.divider()
    st.markdown("**Kelompok**")
    for n in META.get("kelompok", []):
        st.caption(n)

st.title("S-box dari Permutasi Acak 0–255 dan Demo AES-128 CBC")
st.caption("S-box dibangun tanpa polinomial/aljabar: permutasi acak 0–255 dioptimasi dengan Simulated Annealing "
           "multi-tujuan + local search, lalu dipakai pada AES-128 mode CBC. Pembanding: S-box AES standar (FIPS-197).")

tab1, tab2, tab3 = st.tabs(["1 · Evaluasi S-box", "2 · Demo Enkripsi Teks", "3 · Demo Enkripsi Citra"])

# --------------------------------------------------------------------- Tab 1
with tab1:
    st.subheader("Kriteria S-box sesuai ketentuan tugas")
    wajib = N_BARU["Balance"] and N_BARU["Bijektif"]
    st.markdown(f"**Syarat wajib** (balance 128:128 dan bijektif): **{'TERPENUHI' if wajib else 'TIDAK TERPENUHI'}**")
    target_t = {"NL": "112", "SAC": "0,5", "BIC-NL": "112", "BIC-SAC": "0,5", "LAP": "0,0625 (makin kecil makin baik)",
                "DAP": "0,015625 (makin kecil makin baik)"}
    st.dataframe(pd.DataFrame({"Kriteria": list(target_t), "Target tugas": list(target_t.values()),
                               "S-box AES": [f"{N_AES[k]:.6g}" for k in target_t],
                               "S-box44 (rujukan 2025)": [f"{N_44[k]:.6g}" for k in target_t],
                               "S-box permutasi (SA hibrid)": [f"{N_BARU[k]:.6g}" for k in target_t]}),
                 hide_index=True, width="stretch")

    st.subheader("Hasil uji kriteria S-box (lengkap)")
    kunci_tabel = ["Balance", "Bijektif", "NL", "SAC", "BIC-NL", "BIC-SAC", "LAP", "DAP", "DU",
                   "SAC maks dev", "Titik tetap", "Siklus (jumlah / min / maks)", "Derajat aljabar"]
    target = {"Balance": "True", "Bijektif": "True", "NL": "112", "SAC": "0,5", "BIC-NL": "112", "BIC-SAC": "0,5",
              "LAP": "0,0625", "DAP": "0,015625", "DU": "4", "SAC maks dev": "0", "Titik tetap": "0",
              "Siklus (jumlah / min / maks)": "tanpa siklus pendek", "Derajat aljabar": "7"}
    df = pd.DataFrame({"Kriteria": kunci_tabel, "Target": [target[k] for k in kunci_tabel],
                       "S-box AES": [str(N_AES[k]) for k in kunci_tabel],
                       "S-box44 (rujukan 2025)": [str(N_44[k]) for k in kunci_tabel],
                       "S-box permutasi (SA hibrid)": [str(N_BARU[k]) for k in kunci_tabel]})
    st.dataframe(df, hide_index=True, width="stretch")

    st.info("Balance dan bijektif terjamin karena S-box selalu berupa permutasi 0–255. NL 112, LAP 0,0625 dan DU 4 "
            "milik AES berasal dari struktur aljabar (invers GF(2⁸)); S-box ini sengaja dibangun tanpa aljabar, "
            "sehingga NL 104 dan DU 8 termasuk tinggi untuk metode pencarian. SAC dan BIC-SAC lebih dekat ke 0,5 dibanding AES.")

    c1, c2 = st.columns(2)
    for kol, S, judul in [(c1, SAES, "Matriks SAC — S-box AES"), (c2, SBOX, "Matriks SAC — S-box permutasi")]:
        sac, _ = matriks_sac(S)
        fig, ax = plt.subplots(figsize=(4.4, 3.8))
        im = ax.imshow(sac, cmap="RdBu_r", vmin=.42, vmax=.58)
        for (i, j), v in np.ndenumerate(sac):
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=6)
        ax.set_title(judul, fontsize=10)
        ax.set_xlabel("bit output")
        ax.set_ylabel("bit input")
        fig.colorbar(im, ax=ax, shrink=.8)
        kol.pyplot(fig)

    st.subheader("Tabel S-box dan inverse S-box (16×16, heksadesimal)")
    tab_s = pd.DataFrame([[f"{int(SBOX[16 * r + c]):02X}" for c in range(16)] for r in range(16)],
                         index=[f"{r:X}" for r in range(16)], columns=[f"{c:X}" for c in range(16)])
    INV = invers(SBOX)
    tab_i = pd.DataFrame([[f"{int(INV[16 * r + c]):02X}" for c in range(16)] for r in range(16)],
                         index=[f"{r:X}" for r in range(16)], columns=[f"{c:X}" for c in range(16)])
    c1, c2 = st.columns(2)
    c1.markdown("**S-box**")
    c1.dataframe(tab_s, width="stretch")
    c2.markdown("**Inverse S-box**")
    c2.dataframe(tab_i, width="stretch")
    d1, d2 = st.columns(2)
    d1.download_button("Unduh spesifikasi S-box (JSON)", json.dumps(META, indent=2), "sbox_hasil.json", "application/json")
    d2.download_button("Unduh tabel S-box & inverse (CSV)",
                       pd.DataFrame({"x": range(256), "S(x)": SBOX, "S^-1(x)": INV}).to_csv(index=False),
                       "sbox_dan_inverse.csv", "text/csv")

# --------------------------------------------------------------------- Tab 2
with tab2:
    st.subheader("Enkripsi & dekripsi teks — AES-128 CBC (padding PKCS#7)")
    st.caption("Membandingkan S-box AES standar dan S-box permutasi dengan kunci dan IV yang sama.")
    c1, c2 = st.columns([2, 1])
    teks = c1.text_area("Plaintext", "Kriptografi AES-128 CBC dengan S-box hasil optimasi permutasi 0-255.", height=100)
    kunci_t = c2.text_input("Kunci (passphrase atau 32 karakter hex)", "KriptografiKelompok2026")
    if "iv_teks" not in st.session_state:
        st.session_state["iv_teks"] = bytes(range(16)).hex()
    if c2.button("Acak IV baru"):
        st.session_state["iv_teks"] = np.random.default_rng().integers(0, 256, 16, dtype=np.uint8).tobytes().hex()
    iv_t = c2.text_input("IV (32 karakter hex)", key="iv_teks")
    key, iv = kunci_dari(kunci_t), iv_dari(iv_t)
    st.caption(f"Kunci AES-128 (hex): `{key.hex()}`")

    if iv is None:
        st.error("IV harus 32 karakter hex (16 byte).")
    elif teks:
        pt = teks.encode()
        rng = np.random.default_rng(0)
        kolom = st.columns(2)
        for kol, nama, S in [(kolom[0], "S-box AES standar", SAES), (kolom[1], "S-box permutasi (SA hibrid)", SBOX)]:
            aes = AES128(key, S)
            t0 = time.perf_counter()
            ct = aes.enkripsi(pt, iv)
            t1 = time.perf_counter()
            dec = aes.dekripsi(ct, iv)
            t2 = time.perf_counter()
            kol.markdown(f"**{nama}**")
            kol.code(ct.hex(), language=None)
            (kol.success if dec == pt else kol.error)(
                f"Dekripsi cocok: {dec == pt}  ({(t1 - t0) * 1e3:.2f} ms / {(t2 - t1) * 1e3:.2f} ms)")
            kol.text_area("Hasil dekripsi", dec.decode(errors="replace"), height=80, key=f"dek_{nama}", disabled=True)

            # avalanche: rata-rata 30 percobaan, bit dibalik di blok pertama
            def beda(a, b):
                return sum(bin(x ^ y).count("1") for x, y in zip(a, b)) / (8 * len(a)) * 100
            pa, ka = [], []
            for _ in range(30):
                bit = int(rng.integers(min(128, 8 * len(pt))))
                p2 = bytearray(pt)
                p2[bit // 8] ^= 1 << (bit % 8)
                pa.append(beda(ct, aes.enkripsi(bytes(p2), iv)))
                k2 = bytearray(key)
                k2[bit // 8 % 16] ^= 1 << (bit % 8)
                ka.append(beda(ct, AES128(bytes(k2), S).enkripsi(pt, iv)))
            m1, m2 = kol.columns(2)
            m1.metric("Avalanche plaintext (1 bit)", f"{np.mean(pa):.2f}%", "ideal ≈ 50%", delta_color="off")
            m2.metric("Avalanche kunci (1 bit)", f"{np.mean(ka):.2f}%", "ideal ≈ 50%", delta_color="off")

# --------------------------------------------------------------------- Tab 3
with tab3:
    st.subheader("Enkripsi & dekripsi citra — AES-128 CBC")
    st.caption("Pengujian: entropi, histogram (χ²), korelasi piksel H/V/D, NPCR & UACI sensitivitas plaintext dan kunci "
               "(batas uji Wu dkk. 2011, α = 0,05), serta verifikasi dekripsi lossless (MSE = 0).")
    c1, c2 = st.columns(2)
    sumber = c1.selectbox("Citra", ["Preset — Mandrill (berwarna)", "Preset — Cameraman (grayscale)", "Unggah citra sendiri"])
    berkas = c1.file_uploader("Unggah citra", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"]) if sumber.startswith("Unggah") else None
    mode = c1.radio("Mode warna", ["Grayscale", "RGB"], horizontal=True,
                    index=0 if "Cameraman" in sumber else 1)
    res = c1.radio("Resolusi (piksel)", [128, 256, "asli"], horizontal=True,
                   help="Resolusi kecil lebih cepat. AES ditulis murni Python, jadi citra besar butuh beberapa detik.")
    kunci_c = c2.text_input("Kunci citra (passphrase atau 32 hex)", "KunciCitraAES2026")
    iv_c = c2.text_input("IV citra (32 hex)", bytes(range(15, -1, -1)).hex())
    jalan = c2.button("Jalankan enkripsi & analisis", type="primary")

    img = None
    if sumber.startswith("Preset — Mandrill"):
        img = preset("mandrill.png", res)
    elif sumber.startswith("Preset — Cameraman"):
        img = preset("cameraman.png", res)
    elif berkas is not None:
        img = Image.open(berkas)

    if jalan and img is not None:
        key, iv = kunci_dari(kunci_c), iv_dari(iv_c)
        if iv is None:
            st.error("IV harus 32 karakter hex.")
            st.stop()
        img = img.convert("L" if mode == "Grayscale" else "RGB")
        if res != "asli":
            img = img.resize((res, res))
        arr = np.array(img, dtype=np.uint8)
        with st.spinner("Mengenkripsi dan menghitung metrik..."):
            aes_a, aes_b = AES128(key, SAES), AES128(key, SBOX)
            t0 = time.perf_counter(); ct_a, enc_a = enk_citra(arr, aes_a, iv); ta = time.perf_counter() - t0
            t0 = time.perf_counter(); ct_b, enc_b = enk_citra(arr, aes_b, iv); tb = time.perf_counter() - t0
            dec_b = np.frombuffer(aes_b.dekripsi(ct_b, iv), dtype=np.uint8).reshape(arr.shape)

            arr2 = arr.copy().ravel(); arr2[0] = (int(arr2[0]) + 1) % 256; arr2 = arr2.reshape(arr.shape)
            k1 = bytes([key[0] ^ 1]) + key[1:]
            hasil = {}
            for nama, S, enc in [("AES standar", SAES, enc_a), ("S-box permutasi", SBOX, enc_b)]:
                aes_ = AES128(key, S)
                np_, ua = npcr_uaci(enc, enk_citra(arr2, aes_, iv)[1])
                nk, uk = npcr_uaci(enc, enk_citra(arr, AES128(k1, S), iv)[1])
                hasil[nama] = dict(entropi=entropi_citra(enc), chi2=chi2(enc), kor=korelasi(enc),
                                   npcr=np_, uaci=ua, npcr_k=nk, uaci_k=uk)
        mse = float(((dec_b.astype(float) - arr) ** 2).mean())

        k = st.columns(4)
        k[0].image(arr, caption=f"Citra asli {arr.shape}", width="stretch")
        k[1].image(enc_a, caption=f"Cipher — S-box AES ({ta * 1e3:.0f} ms)", width="stretch")
        k[2].image(enc_b, caption=f"Cipher — S-box permutasi ({tb * 1e3:.0f} ms)", width="stretch")
        k[3].image(dec_b, caption=f"Dekripsi (MSE = {mse:.1f}, lossless = {mse == 0})", width="stretch")

        h = st.columns(3)
        h[0].pyplot(hist_fig(arr, f"Histogram asli (χ² = {chi2(arr):.0f})", "0.4"))
        h[1].pyplot(hist_fig(enc_a, f"Histogram cipher AES (χ² = {hasil['AES standar']['chi2']:.1f})", "#2e86c1"))
        h[2].pyplot(hist_fig(enc_b, f"Histogram cipher permutasi (χ² = {hasil['S-box permutasi']['chi2']:.1f})", "#17a589"))

        nmin, ulo, uhi = batas_wu(arr.size)
        ok = lambda b: "PASS" if b else "FAIL"
        kor0 = korelasi(arr)
        baris = [
            ("Entropi (ideal ≈ 8)", f"{entropi_citra(arr):.5f}", *[f"{hasil[n]['entropi']:.5f}" for n in hasil]),
            ("Histogram χ² (< 293,25 = PASS)", f"{chi2(arr):.1f} ({ok(chi2(arr) < 293.25)})",
             *[f"{hasil[n]['chi2']:.2f} ({ok(hasil[n]['chi2'] < 293.25)})" for n in hasil]),
            ("Korelasi horizontal (ideal ≈ 0)", f"{kor0[0]:+.5f}", *[f"{hasil[n]['kor'][0]:+.5f}" for n in hasil]),
            ("Korelasi vertikal (ideal ≈ 0)", f"{kor0[1]:+.5f}", *[f"{hasil[n]['kor'][1]:+.5f}" for n in hasil]),
            ("Korelasi diagonal (ideal ≈ 0)", f"{kor0[2]:+.5f}", *[f"{hasil[n]['kor'][2]:+.5f}" for n in hasil]),
            (f"NPCR plaintext (≥ {nmin:.3f}%)", "—", *[f"{hasil[n]['npcr']:.4f}% ({ok(hasil[n]['npcr'] >= nmin)})" for n in hasil]),
            (f"UACI plaintext ({ulo:.2f}–{uhi:.2f}%)", "—", *[f"{hasil[n]['uaci']:.4f}% ({ok(ulo <= hasil[n]['uaci'] <= uhi)})" for n in hasil]),
            (f"NPCR kunci (≥ {nmin:.3f}%)", "—", *[f"{hasil[n]['npcr_k']:.4f}% ({ok(hasil[n]['npcr_k'] >= nmin)})" for n in hasil]),
            (f"UACI kunci ({ulo:.2f}–{uhi:.2f}%)", "—", *[f"{hasil[n]['uaci_k']:.4f}% ({ok(ulo <= hasil[n]['uaci_k'] <= uhi)})" for n in hasil]),
            ("Dekripsi lossless (MSE)", "—", "—", f"{mse:.1f} ({ok(mse == 0)})"),
        ]
        st.dataframe(pd.DataFrame(baris, columns=["Metrik", "Citra asli", "AES standar (CBC)", "S-box permutasi (CBC)"]),
                     hide_index=True, width="stretch")
        st.caption("NPCR/UACI plaintext diukur dengan mengubah piksel pertama sebesar +1; NPCR/UACI kunci dengan "
                   "membalik 1 bit kunci. Pada mode CBC, perubahan menjalar ke blok-blok sesudahnya.")
        st.download_button("Unduh citra terenkripsi (.bin = IV + ciphertext)", iv + ct_b, "citra_terenkripsi.bin")
    elif jalan:
        st.warning("Pilih preset atau unggah citra dulu.")
    else:
        st.info("Atur pilihan lalu tekan **Jalankan enkripsi & analisis**.")
