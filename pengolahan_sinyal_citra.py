import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path
from scipy.io import wavfile
from scipy.fft import dct

FS_TARGET = 16000
BIT_DEPTH = 16
POWER_MS = 10
NOISE_MS = 500
THRESHOLD_K = 5.0
FRAME_MS = 25
OVERLAP_MS = 10
JUMLAH_FRAME_DISPLAY = 5
TAMPILKAN_FFT_DB = True
N_FILTERS = 26
N_CEPS = 13

FOLDER_WAV = Path('data_wav')
HASIL_PREPROCESSING = Path('hasil_preprocessing')
HASIL_HAMMING_FFT = Path('hasil_hamming_fft')
HASIL_MFCC = Path('hasil_mfcc')


def baca_wav(path):
    fs, data = wavfile.read(path)
    if fs != FS_TARGET:
        raise ValueError(f'{path.name}: sample rate harus {FS_TARGET} Hz')
    if data.dtype != np.int16:
        raise ValueError(f'{path.name}: harus PCM {BIT_DEPTH}-bit')
    if data.ndim != 1:
        raise ValueError(f'{path.name}: harus mono')
    return fs, data.astype(np.float64) / 32768.0


def level_clipping(sinyal, fs):
    panjang_blok = round(fs * POWER_MS / 1000)
    jumlah_blok = int(np.ceil(len(sinyal) / panjang_blok))
    power = np.array([
        np.mean(sinyal[i * panjang_blok:min((i + 1) * panjang_blok, len(sinyal))] ** 2)
        for i in range(jumlah_blok)
    ])
    jumlah_noise = min(round(NOISE_MS / POWER_MS), len(power))
    noise = power[:jumlah_noise]
    threshold_noise = np.mean(noise) + THRESHOLD_K * np.std(noise)
    threshold_signal = 0.01 * np.max(power)
    threshold = max(threshold_noise, threshold_signal)
    aktif = np.where(power > threshold)[0]
    if len(aktif) == 0:
        raise ValueError('Suara aktif tidak ditemukan')
    blok_awal = max(0, aktif[0] - 5)
    blok_akhir = min(jumlah_blok - 1, aktif[-1] + 10)
    sample_awal = blok_awal * panjang_blok
    sample_akhir = min(len(sinyal), (blok_akhir + 1) * panjang_blok)
    clipped = sinyal[sample_awal:sample_akhir]
    waktu_power = np.arange(len(power)) * panjang_blok / fs
    return clipped, power, waktu_power, threshold


def frame_blocking(sinyal, fs):
    panjang_frame = round(fs * FRAME_MS / 1000)
    overlap = round(fs * OVERLAP_MS / 1000)
    shift = panjang_frame - overlap
    jumlah_frame = int(np.ceil(max(0, len(sinyal) - panjang_frame) / shift)) + 1
    panjang_total = (jumlah_frame - 1) * shift + panjang_frame
    padding = panjang_total - len(sinyal)
    if padding > 0:
        sinyal = np.pad(sinyal, (0, padding))
    frames = np.array([
        sinyal[i * shift:i * shift + panjang_frame]
        for i in range(jumlah_frame)
    ])
    return frames, panjang_frame, overlap, shift


def simpan_preprocessing(nama, sinyal, fs, clipped, power, waktu_power, threshold, frames):
    waktu = np.arange(len(sinyal)) / fs
    plt.figure(figsize=(10, 4)); plt.plot(waktu, sinyal)
    plt.title(f'Sinyal Asli - {nama}'); plt.xlabel('Waktu (detik)'); plt.ylabel('Amplitudo'); plt.grid(); plt.tight_layout()
    plt.savefig(HASIL_PREPROCESSING / f'{nama}_01_asli.png', dpi=150); plt.close()

    plt.figure(figsize=(10, 4)); plt.plot(waktu_power, power); plt.axhline(threshold, linestyle='--', label='Threshold')
    plt.title(f'Power dan Threshold - {nama}'); plt.xlabel('Waktu (detik)'); plt.ylabel('Power'); plt.grid(); plt.legend(); plt.tight_layout()
    plt.savefig(HASIL_PREPROCESSING / f'{nama}_02_power.png', dpi=150); plt.close()

    waktu_clip = np.arange(len(clipped)) / fs
    plt.figure(figsize=(10, 4)); plt.plot(waktu_clip, clipped)
    plt.title(f'Level Clipping - {nama}'); plt.xlabel('Waktu (detik)'); plt.ylabel('Amplitudo'); plt.grid(); plt.tight_layout()
    plt.savefig(HASIL_PREPROCESSING / f'{nama}_03_clipping.png', dpi=150); plt.close()

    waktu_frame = np.arange(frames.shape[1]) / fs
    plt.figure(figsize=(10, 4))
    for i in range(min(JUMLAH_FRAME_DISPLAY, len(frames))):
        plt.plot(waktu_frame, frames[i], label=f'Frame {i + 1}')
    plt.title(f'Frame Blocking - {nama}'); plt.xlabel('Waktu dalam frame (detik)'); plt.ylabel('Amplitudo'); plt.grid(); plt.legend(); plt.tight_layout()
    plt.savefig(HASIL_PREPROCESSING / f'{nama}_04_frame.png', dpi=150); plt.close()

    pd.DataFrame({'amplitudo': sinyal}).to_excel(HASIL_PREPROCESSING / f'{nama}_sinyal_asli.xlsx', index=False)
    pd.DataFrame({'amplitudo': clipped}).to_excel(HASIL_PREPROCESSING / f'{nama}_clipping.xlsx', index=False)
    pd.DataFrame(frames.T, columns=[f'Frame_{i+1}' for i in range(len(frames))]).to_excel(
        HASIL_PREPROCESSING / f'{nama}_frame.xlsx', index=False
    )
    np.savez(HASIL_PREPROCESSING / f'{nama}_frames.npz', frames=frames, fs=fs)


def hamming_window(frames):
    window = np.hamming(frames.shape[1])
    return frames * window, window


def proses_fft(frames_hamming, fs):
    panjang_frame = frames_hamming.shape[1]
    fft_result = np.fft.rfft(frames_hamming, axis=1)
    magnitude = np.abs(fft_result) / panjang_frame
    if panjang_frame % 2 == 0:
        magnitude[:, 1:-1] *= 2
    else:
        magnitude[:, 1:] *= 2
    power = magnitude ** 2
    frekuensi = np.fft.rfftfreq(panjang_frame, d=1/fs)
    magnitude_db = 20 * np.log10(np.maximum(magnitude, 1e-12))
    return fft_result, magnitude, power, magnitude_db, frekuensi


def simpan_hamming_fft(nama, frames, frames_hamming, window, fft_result, magnitude, power, magnitude_db, frekuensi, fs):
    jumlah_frame = min(JUMLAH_FRAME_DISPLAY, len(frames))
    panjang_frame = frames.shape[1]
    waktu_frame_ms = np.arange(panjang_frame) / fs * 1000

    plt.figure(figsize=(10, 4)); plt.plot(np.arange(len(window)), window)
    plt.title(f'Koefisien Hamming Window - {nama}'); plt.xlabel('Sample'); plt.ylabel('Nilai Window'); plt.grid(True); plt.tight_layout()
    plt.savefig(HASIL_HAMMING_FFT / f'{nama}_01_hamming_coefficients.png', dpi=150); plt.close()

    fig, axes = plt.subplots(jumlah_frame, 1, figsize=(12, 3 * jumlah_frame), sharex=True)
    if jumlah_frame == 1: axes = [axes]
    for i in range(jumlah_frame):
        axes[i].plot(waktu_frame_ms, frames[i], label='Sebelum Hamming', alpha=0.65)
        axes[i].plot(waktu_frame_ms, frames_hamming[i], label='Setelah Hamming', linewidth=1.2)
        axes[i].set_title(f'Frame {i+1}'); axes[i].set_ylabel('Amplitudo'); axes[i].grid(True); axes[i].legend()
    axes[-1].set_xlabel('Waktu (ms)'); fig.suptitle(f'Perbandingan Sebelum dan Sesudah Hamming - {nama}'); fig.tight_layout()
    plt.savefig(HASIL_HAMMING_FFT / f'{nama}_02_hamming_5frame.png', dpi=150); plt.close()

    fig, axes = plt.subplots(jumlah_frame, 1, figsize=(12, 3 * jumlah_frame), sharex=True)
    if jumlah_frame == 1: axes = [axes]
    for i in range(jumlah_frame):
        axes[i].plot(frekuensi, magnitude[i]); axes[i].set_title(f'FFT Magnitude Frame {i+1}'); axes[i].set_ylabel('Magnitude'); axes[i].grid(True)
    axes[-1].set_xlabel('Frekuensi (Hz)'); fig.suptitle(f'FFT Magnitude Spectrum - {nama}'); fig.tight_layout()
    plt.savefig(HASIL_HAMMING_FFT / f'{nama}_03_fft_5frame.png', dpi=150); plt.close()

    if TAMPILKAN_FFT_DB:
        fig, axes = plt.subplots(jumlah_frame, 1, figsize=(12, 3 * jumlah_frame), sharex=True)
        if jumlah_frame == 1: axes = [axes]
        for i in range(jumlah_frame):
            axes[i].plot(frekuensi, magnitude_db[i]); axes[i].set_title(f'FFT Magnitude dB Frame {i+1}'); axes[i].set_ylabel('Magnitude (dB)'); axes[i].grid(True)
        axes[-1].set_xlabel('Frekuensi (Hz)'); fig.suptitle(f'FFT Magnitude dalam dB - {nama}'); fig.tight_layout()
        plt.savefig(HASIL_HAMMING_FFT / f'{nama}_04_fft_db_5frame.png', dpi=150); plt.close()

    pd.DataFrame(frames_hamming.T, columns=[f'Frame_{i+1}' for i in range(len(frames_hamming))]).to_excel(
        HASIL_HAMMING_FFT / f'{nama}_hamming.xlsx', index=False
    )
    df_magnitude = pd.DataFrame(magnitude.T, columns=[f'Frame_{i+1}' for i in range(len(magnitude))]); df_magnitude.insert(0, 'Frekuensi_Hz', frekuensi)
    df_magnitude.to_excel(HASIL_HAMMING_FFT / f'{nama}_fft_magnitude.xlsx', index=False)
    df_power = pd.DataFrame(power.T, columns=[f'Frame_{i+1}' for i in range(len(power))]); df_power.insert(0, 'Frekuensi_Hz', frekuensi)
    df_power.to_excel(HASIL_HAMMING_FFT / f'{nama}_fft_power.xlsx', index=False)
    if TAMPILKAN_FFT_DB:
        df_db = pd.DataFrame(magnitude_db.T, columns=[f'Frame_{i+1}' for i in range(len(magnitude_db))]); df_db.insert(0, 'Frekuensi_Hz', frekuensi)
        df_db.to_excel(HASIL_HAMMING_FFT / f'{nama}_fft_magnitude_db.xlsx', index=False)
    np.savez(
        HASIL_HAMMING_FFT / f'{nama}_fft_data.npz',
        frames_hamming=frames_hamming, fft_result=fft_result, magnitude=magnitude,
        power=power, magnitude_db=magnitude_db, frekuensi=frekuensi, window=window, fs=fs
    )


def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10 ** (mel / 2595.0) - 1.0)


def buat_mel_filterbank(fs, nfft, n_filters=N_FILTERS):
    mel_points = np.linspace(hz_to_mel(0), hz_to_mel(fs / 2), n_filters + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((nfft + 1) * hz_points / fs).astype(int)
    n_bins = nfft // 2 + 1
    bins = np.clip(bins, 0, n_bins - 1)
    fbank = np.zeros((n_filters, n_bins))
    for m in range(1, n_filters + 1):
        kiri, tengah, kanan = bins[m - 1], bins[m], bins[m + 1]
        if tengah > kiri:
            fbank[m - 1, kiri:tengah] = (np.arange(kiri, tengah) - kiri) / (tengah - kiri)
        if kanan > tengah:
            fbank[m - 1, tengah:kanan] = (kanan - np.arange(tengah, kanan)) / (kanan - tengah)
    return fbank


def proses_mfcc(power_spectrum, fs, nfft):
    expected_bins = nfft // 2 + 1
    if power_spectrum.shape[1] != expected_bins:
        raise ValueError(f'Jumlah bin FFT = {power_spectrum.shape[1]}, seharusnya {expected_bins}')
    fbank = buat_mel_filterbank(fs, nfft)
    mel_energy = np.dot(power_spectrum, fbank.T)
    mel_energy = np.maximum(mel_energy, np.finfo(float).eps)
    log_mel = np.log10(mel_energy)
    mfcc = dct(log_mel, type=2, axis=1, norm='ortho')[:, :N_CEPS]
    return mfcc, mel_energy, log_mel, fbank


def simpan_mfcc(nama, mfcc, log_mel, fbank, fs, nfft):
    # Log Mel Spectrum
    plt.figure(figsize=(8, 4))
    plt.imshow(
        log_mel.T,
        aspect="auto",
        origin="lower",
        interpolation="nearest"
    )
    plt.colorbar(label="Log Energy")
    plt.title(f"Log Mel Spectrum - {nama}")
    plt.xlabel("Indeks Frame")
    plt.ylabel("Mel Filter")
    plt.tight_layout()
    plt.savefig(
        HASIL_MFCC / f"{nama}_02_log_mel.png",
        dpi=150
    )
    plt.close("all")

    # MFCC
    plt.figure(figsize=(8, 4))
    plt.imshow(
        mfcc.T,
        aspect="auto",
        origin="lower",
        interpolation="nearest"
    )
    plt.colorbar(label="Nilai Koefisien")
    plt.title(f"MFCC - {nama}")
    plt.xlabel("Indeks Frame")
    plt.ylabel("Koefisien MFCC")
    plt.yticks(
        np.arange(N_CEPS),
        [f"C{i}" for i in range(N_CEPS)]
    )
    plt.tight_layout()
    plt.savefig(
        HASIL_MFCC / f"{nama}_03_mfcc.png",
        dpi=150
    )
    plt.close("all")

    df_mfcc = pd.DataFrame(
        mfcc,
        columns=[f"MFCC_{i}" for i in range(N_CEPS)]
    )
    df_mfcc.index.name = "Frame"

    df_mfcc.to_csv(
        HASIL_MFCC / f"{nama}_mfcc.csv"
    )

    df_mfcc.to_excel(
        HASIL_MFCC / f"{nama}_mfcc.xlsx"
    )

    df_log_mel = pd.DataFrame(
        log_mel,
        columns=[f"Mel_{i+1}" for i in range(N_FILTERS)]
    )
    df_log_mel.index.name = "Frame"

    df_log_mel.to_excel(
        HASIL_MFCC / f"{nama}_log_mel.xlsx"
    )

    np.save(
        HASIL_MFCC / f"{nama}_mfcc.npy",
        mfcc
    )

    mean_vec = np.mean(mfcc, axis=0)

    record = {
        "File": nama,
        "Total_Frame": mfcc.shape[0]
    }

    for i in range(N_CEPS):
        record[f"Mean_C{i}"] = round(float(mean_vec[i]), 6)

    return record


def proses_file(path):
    nama = path.stem

    fs, sinyal = baca_wav(path)
    clipped, power_time, waktu_power, threshold = level_clipping(sinyal, fs)
    frames, panjang_frame, overlap, shift = frame_blocking(clipped, fs)
    simpan_preprocessing(nama, sinyal, fs, clipped, power_time, waktu_power, threshold, frames)

    frames_hamming, window = hamming_window(frames)
    fft_result, magnitude, power_fft, magnitude_db, frekuensi = proses_fft(frames_hamming, fs)
    simpan_hamming_fft(nama, frames, frames_hamming, window, fft_result, magnitude, power_fft, magnitude_db, frekuensi, fs)

    mfcc, mel_energy, log_mel, fbank = proses_mfcc(power_fft, fs, panjang_frame)
    record = simpan_mfcc(nama, mfcc, log_mel, fbank, fs, panjang_frame)

    print(f'\n{path.name}')
    print(f'Durasi asli      : {len(sinyal)/fs:.3f} s')
    print(f'Durasi clipping  : {len(clipped)/fs:.3f} s')
    print(f'Threshold        : {threshold:.8e}')
    print(f'Jumlah frame     : {len(frames)}')
    print(f'Panjang frame    : {panjang_frame} sample')
    print(f'Overlap          : {overlap} sample')
    print(f'Frame shift      : {shift} sample')
    print(f'FFT bin          : {len(frekuensi)}')
    print(f'MFCC             : {mfcc.shape[0]} x {mfcc.shape[1]}')

    return record


# ============================================================
# SIMPAN MEL FILTER BANK SEKALI
# ============================================================

def simpan_filterbank_sekali(fs, nfft):
    fbank = buat_mel_filterbank(fs, nfft)
    frekuensi = np.fft.rfftfreq(nfft, d=1 / fs)

    plt.figure(figsize=(9, 4))
    for i in range(N_FILTERS):
        plt.plot(frekuensi, fbank[i])

    plt.title("Mel-Frequency Filter Bank")
    plt.xlabel("Frekuensi (Hz)")
    plt.ylabel("Bobot Filter")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(HASIL_MFCC / "mel_filterbank.png", dpi=150)
    plt.close("all")


def main():
    FOLDER_WAV.mkdir(exist_ok=True)
    HASIL_PREPROCESSING.mkdir(exist_ok=True)
    HASIL_HAMMING_FFT.mkdir(exist_ok=True)
    HASIL_MFCC.mkdir(exist_ok=True)

    files = sorted(FOLDER_WAV.glob('*.wav'))

    print('=' * 65)
    print('PENGOLAHAN SINYAL DAN CITRA')
    print('WAV -> CLIPPING -> FRAME -> HAMMING -> FFT -> MFCC')
    print('=' * 65)
    print(f'Jumlah WAV: {len(files)}')

    if not files:
        print('Tidak ada file WAV di folder data_wav')
        return

    # Mel Filter Bank sama untuk semua audio karena fs dan panjang frame sama
    simpan_filterbank_sekali(FS_TARGET, round(FS_TARGET * FRAME_MS / 1000))

    rekap_mfcc = []
    berhasil = 0

    for file in files:
        try:
            rekap_mfcc.append(proses_file(file))
            berhasil += 1
        except Exception as e:
            print(f'\nGAGAL {file.name}: {e}')

    if rekap_mfcc:
        df_rekap = pd.DataFrame(rekap_mfcc)
        df_rekap.to_csv(HASIL_MFCC / 'rekap_mfcc_semua_audio.csv', index=False)
        df_rekap.to_excel(HASIL_MFCC / 'rekap_mfcc_semua_audio.xlsx', index=False)

    print('\n' + '=' * 65)
    print(f'Selesai: {berhasil}/{len(files)} file berhasil')
    print(f'Anggota 1: {HASIL_PREPROCESSING.resolve()}')
    print(f'Anggota 2: {HASIL_HAMMING_FFT.resolve()}')
    print(f'Anggota 3: {HASIL_MFCC.resolve()}')
    print('=' * 65)


if __name__ == '__main__':
    main()
