import os
import glob
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa
from scipy.signal import find_peaks, medfilt

# ==============================================================================
# 1. PEMBANGKIT SAMPEL UJI BIOLA SINTETIS (OPSIONAL JIKA BELUM ADA FILE .WAV)
# ==============================================================================
def generate_synthetic_violin_demo(save_dir="dataset_violin", sr=22050):
    """Membuat contoh melodi solo biola (legato & detaché) lengkap dengan harmonik & vibrato."""
    os.makedirs(save_dir, exist_ok=True)
    wav_path = os.path.join(save_dir, "demo_violin.wav")
    gt_path = os.path.join(save_dir, "demo_violin_gt.csv")

    # urutan nada: (frekuensi Hz, durasi detik) -> G3, A3, B3, C4, D4, E4, D4, A4, dst.
    notes = [
        (196.00, 0.55), (220.00, 0.50), (246.94, 0.50), (261.63, 0.60),
        (293.66, 0.50), (329.63, 0.50), (293.66, 0.45), (440.00, 0.70),
        (392.00, 0.50), (329.63, 0.50), (293.66, 0.55), (196.00, 0.80)
    ]

    audio = []
    gt_onsets = []
    t_curr = 0.0

    for idx, (f0, dur) in enumerate(notes):
        n_samples = int(sr * dur)
        t = np.linspace(0, dur, n_samples, endpoint=False)
        gt_onsets.append(t_curr)

        # toleransi vibrato
        vib = 1.0 + 0.006 * np.sin(2 * np.pi * 5.5 * t)
        phase = 2 * np.pi * np.cumsum(f0 * vib) / sr

        sig = np.zeros_like(t)
        amps = [1.0, 0.65, 0.45, 0.30, 0.18, 0.10]
        for h, a in enumerate(amps, start=1):
            sig += a * np.sin(h * phase)

        att = int(0.06 * sr)
        rel = int(0.05 * sr)
        env = np.ones(n_samples)
        env[:att] = np.linspace(0, 1, att)
        env[-rel:] = np.linspace(1, 0.15 if idx < len(notes) - 1 else 0, rel)
        sig *= env

        audio.append(sig)
        t_curr += dur

    y = np.concatenate(audio)
    y = y / (np.max(np.abs(y)) + 1e-8) * 0.9

    import soundfile as sf
    sf.write(wav_path, y, sr)
    pd.DataFrame({"onset_sec": gt_onsets}).to_csv(gt_path, index=False)
    print(f"[INFO] Demo audio biola dibuat di: {wav_path}")
    return wav_path, y, sr, np.array(gt_onsets), notes

# ==============================================================================
# 2. PENAMBAHAN DERAU AWGN BERDASARKAN SNR (dB)
# ==============================================================================
def add_awgn(signal, snr_db, seed=42):
    if snr_db is None:
        return signal.copy()
    rng = np.random.default_rng(seed)
    p_sig = np.mean(signal ** 2)
    p_noise = p_sig / (10 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(p_noise), size=signal.shape)
    return signal + noise

# ==============================================================================
# 3. PEMBENTUKAN CITRA MEL-SPECTROGRAM 8-BIT
# ==============================================================================
def audio_to_mel_image(y, sr=22050, n_fft=2048, hop_length=256, n_mels=256, fmin=150, fmax=4000):
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, fmin=fmin, fmax=fmax, power=2.0
    )
    S_db = librosa.power_to_db(S, ref=np.max, top_db=80.0)
    # Normalisasi ke 0-255 (uint8) dan balik sumbu vertikal (frekuensi rendah di bawah)
    img = cv2.normalize(S_db, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    img = np.flipud(img)
    mel_freqs = librosa.mel_frequencies(n_mels=n_mels + 2, fmin=fmin, fmax=fmax)[1:-1]
    return img, mel_freqs

# ==============================================================================
# 4. PEMFILTERAN SPASIAL + DETEKSI TEPI CANNY + PROYEKSI ONSET
# ==============================================================================
def apply_spatial_filter(spec_img, method="none"):
    if method == "none":
        return spec_img.copy()
    elif method == "gaussian":
        return cv2.GaussianBlur(spec_img, (5, 5), 1.2)
    elif method == "median":
        return cv2.medianBlur(spec_img, 3)
    elif method == "bilateral":
        return cv2.bilateralFilter(spec_img, d=7, sigmaColor=50, sigmaSpace=50)
    return spec_img.copy()

def detect_onsets_canny(filt_img, sr=22050, hop_length=256, t_low=50, t_high=150, peak_thresh=0.25):
    edges = cv2.Canny(filt_img, threshold1=t_low, threshold2=t_high, apertureSize=3)

    # menonjolkan tepi vertikal dan menekan sisa garis horizontal
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    edges_vert = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vert_kernel)

    # proyeksi profil energi vertikal terhadap waktu
    profile = np.sum(edges_vert.astype(np.float32), axis=0)
    if np.max(profile) > 0:
        profile = profile / np.max(profile)

    # peak picking dengan jarak minimum ~70 ms
    min_dist = max(1, int(0.07 * sr / hop_length))
    peaks, _ = find_peaks(profile, height=peak_thresh, distance=min_dist)
    onset_times = librosa.frames_to_time(peaks, sr=sr, hop_length=hop_length)
    return edges, edges_vert, profile, onset_times

# ==============================================================================
# 5. ESTIMASI PITCH FUNDAMENTAL (f0) DARI CITRA SPEKTROGRAM
# ==============================================================================
def estimate_pitch_from_spec(filt_img, mel_freqs, f_low=180.0, f_high=1400.0):
    # kembalikan urutan sumbu agar indeks 0 = frekuensi terendah
    spec_asc = np.flipud(filt_img)
    valid_idx = np.where((mel_freqs >= f_low) & (mel_freqs <= f_high))[0]
    sub_spec = spec_asc[valid_idx, :]

    f0_est = np.zeros(sub_spec.shape[1], dtype=np.float32)
    for t in range(sub_spec.shape[1]):
        col = sub_spec[:, t]
        if np.max(col) > 95:
            best_local = np.argmax(col)
            f0_est[t] = mel_freqs[valid_idx[best_local]]

    f0_smooth = medfilt(f0_est, kernel_size=5)
    return f0_smooth

# ==============================================================================
# 6. METRIK EVALUASI: F1-SCORE ONSET (±50 ms) & RAW PITCH ACCURACY (±50 cent)
# ==============================================================================
def evaluate_onsets(gt_onsets, pred_onsets, tol=0.05):
    matched_gt = set()
    tp = 0
    for p in pred_onsets:
        dists = np.abs(gt_onsets - p)
        best_idx = np.argmin(dists)
        if dists[best_idx] <= tol and best_idx not in matched_gt:
            matched_gt.add(best_idx)
            tp += 1
    fp = len(pred_onsets) - tp
    fn = len(gt_onsets) - tp
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    return prec * 100, rec * 100, f1 * 100

def evaluate_rpa(gt_f0, est_f0):
    voiced = (gt_f0 > 0)
    if not np.any(voiced):
        return 0.0
    valid_est = est_f0[voiced]
    valid_gt = gt_f0[voiced]
    correct = np.zeros_like(valid_gt, dtype=bool)
    nonzero = valid_est > 0
    cents = np.abs(1200.0 * np.log2(valid_est[nonzero] / valid_gt[nonzero]))
    correct[nonzero] = (cents <= 50.0)
    return float(np.mean(correct) * 100.0)

# ==============================================================================
# 7. UJI KUALITATIF REKAMAN BERDERAU ASLI (TERPISAH DARI TABEL SNR)
# ==============================================================================
def run_real_noisy_tests(
    noisy_dir="dataset_violin_noisy",
    output_dir="hasil_makalah2",
    sr=22050,
    hop_length=256,
    peak_thresh=0.25
):
    noisy_files = sorted(
        [f for f in glob.glob(os.path.join(noisy_dir, "*")) if f.lower().endswith((".wav", ".mp3", ".flac", ".m4a"))]
    )
    if not noisy_files:
        print(f"\n[INFO] Folder '{noisy_dir}' kosong atau belum ada. Uji derau asli dilewati.")
        return

    noisy_out_dir = os.path.join(output_dir, "visual_derau_asli")
    os.makedirs(noisy_out_dir, exist_ok=True)
    filters = ["none", "gaussian", "median", "bilateral"]
    noisy_records = []

    print(f"\nMemproses {len(noisy_files)} rekaman berderau asli dari '{noisy_dir}'...")
    for fpath in noisy_files:
        fname = os.path.basename(fpath)
        base = os.path.splitext(fname)[0]
        print(f"  -> {fname}")

        y_noisy, _ = librosa.load(fpath, sr=sr, mono=True)
        y_noisy = y_noisy / (np.max(np.abs(y_noisy)) + 1e-8) * 0.9

        gt_csv = os.path.join(noisy_dir, f"{base}_gt.csv")
        gt_onsets = pd.read_csv(gt_csv)["onset_sec"].to_numpy() if os.path.exists(gt_csv) else None

        spec_img, mel_freqs = audio_to_mel_image(y_noisy, sr=sr, hop_length=hop_length)

        fig_grid, axes = plt.subplots(2, 4, figsize=(14.0, 6.2))
        fig_prof, ax_prof = plt.subplots(figsize=(10.5, 3.8))

        for i, f_method in enumerate(filters):
            filt_img = apply_spatial_filter(spec_img, method=f_method)
            edges, edges_vert, profile, pred_onsets = detect_onsets_canny(
                filt_img, sr=sr, hop_length=hop_length, peak_thresh=peak_thresh
            )
            est_f0 = estimate_pitch_from_spec(filt_img, mel_freqs)

            edge_density = float(np.mean(edges > 0) * 100.0)
            vert_edge_density = float(np.mean(edges_vert > 0) * 100.0)
            voiced_ratio = float(np.mean(est_f0 > 0) * 100.0)
            n_onsets = len(pred_onsets)

            row = {
                "File": fname,
                "Filter": f_method,
                "Jumlah_Onset": n_onsets,
                "Kepadatan_Tepi_Canny (%)": round(edge_density, 2),
                "Kepadatan_Tepi_Vert (%)": round(vert_edge_density, 2),
                "Rasio_Voiced_Frame (%)": round(voiced_ratio, 2)
            }
            if gt_onsets is not None:
                prec, rec, f1 = evaluate_onsets(gt_onsets, pred_onsets, tol=0.05)
                row["Precision (%)"] = round(prec, 2)
                row["Recall (%)"] = round(rec, 2)
                row["F1-Score (%)"] = round(f1, 2)
                canny_title = f"Canny - {f_method.upper()}\nOnset: {n_onsets} | F1: {f1:.1f}% | Tepi: {edge_density:.2f}%"
            else:
                canny_title = f"Canny - {f_method.upper()}\nOnset: {n_onsets} | Tepi: {edge_density:.2f}%"

            noisy_records.append(row)

            # Baris atas: citra Mel-Spectrogram 8-bit pasca-filter
            axes[0, i].imshow(filt_img, cmap="gray", vmin=0, vmax=255, aspect="auto")
            axes[0, i].set_title(f"Mel-Spec - {f_method.upper()}", fontsize=9.5, fontweight="bold")
            axes[0, i].axis("off")

            # Baris bawah: peta tepi Canny
            axes[1, i].imshow(edges, cmap="gray", vmin=0, vmax=255, aspect="auto")
            axes[1, i].set_title(canny_title, fontsize=9.0)
            axes[1, i].axis("off")

            # Kurva profil aktivasi onset O(x)
            times_prof = librosa.frames_to_time(np.arange(len(profile)), sr=sr, hop_length=hop_length)
            ax_prof.plot(times_prof, profile, label=f"{f_method.upper()} ({n_onsets} onset)", linewidth=1.1, alpha=0.85)

        fig_grid.suptitle(f"Uji Kualitatif Derau Asli: {fname}", fontsize=11.5, fontweight="bold")
        fig_grid.tight_layout(rect=[0, 0, 1, 0.94])
        fig_grid.savefig(os.path.join(noisy_out_dir, f"{base}_grid_derau_asli.png"), dpi=300)
        plt.close(fig_grid)

        ax_prof.axhline(peak_thresh, color="black", linestyle="--", linewidth=0.9, label=f"Ambang ({peak_thresh})")
        ax_prof.set_title(f"Profil Aktivasi Onset O(x) pada Derau Asli ({fname})", fontsize=10.5, fontweight="bold")
        ax_prof.set_xlabel("Waktu (detik)", fontsize=9.5)
        ax_prof.set_ylabel("Aktivasi Ternormalisasi", fontsize=9.5)
        ax_prof.grid(True, linestyle="--", alpha=0.4)
        ax_prof.legend(loc="upper right", fontsize=8.5, ncol=2)
        fig_prof.tight_layout()
        fig_prof.savefig(os.path.join(noisy_out_dir, f"{base}_profil_onset.png"), dpi=300)
        plt.close(fig_prof)

    df_noisy = pd.DataFrame(noisy_records)
    df_noisy.to_csv(os.path.join(output_dir, "hasil_kualitatif_derau_asli.csv"), index=False)
    print("\n=== HASIL UJI REKAMAN BERDERAU ASLI ===")
    print(df_noisy.to_string(index=False))

# ==============================================================================
# 8. EKSPERIMEN UTAMA & VISUALISASI
# ==============================================================================
def run_paper2_experiments(
    data_dir="dataset_violin",
    noisy_dir="dataset_violin_noisy",
    output_dir="hasil_makalah2"
):
    os.makedirs(output_dir, exist_ok=True)
    sr = 22050
    hop_length = 256
    peak_thresh = 0.25

    audio_files = sorted(
        [f for f in glob.glob(os.path.join(data_dir, "*")) if f.lower().endswith((".wav", ".mp3", ".flac", ".m4a"))]
    )

    if not audio_files:
        print(f"[INFO] Folder '{data_dir}' kosong. Menggunakan sampel demo sintetis...")
        wav_path, _, _, _, _ = generate_synthetic_violin_demo(save_dir=data_dir, sr=sr)
        audio_files = [wav_path]

    snr_levels = [("Clean", None), ("SNR_15dB", 15), ("SNR_5dB", 5)]
    filters = ["none", "gaussian", "median", "bilateral"]
    records = []

    for fpath in audio_files:
        fname = os.path.basename(fpath)
        base = os.path.splitext(fname)[0]
        print(f"Memproses rekaman bersih: {fname}...")

        y_clean, _ = librosa.load(fpath, sr=sr, mono=True)
        y_clean = y_clean / (np.max(np.abs(y_clean)) + 1e-8) * 0.9

        gt_csv = os.path.join(data_dir, f"{base}_gt.csv")
        if os.path.exists(gt_csv):
            gt_onsets = pd.read_csv(gt_csv)["onset_sec"].to_numpy()
        else:
            gt_onsets = librosa.onset.onset_detect(y=y_clean, sr=sr, hop_length=hop_length, units="time")

        gt_f0, _, _ = librosa.pyin(
            y_clean, fmin=180.0, fmax=1400.0, sr=sr, hop_length=hop_length
        )
        gt_f0 = np.nan_to_num(gt_f0, nan=0.0)

        for snr_label, snr_val in snr_levels:
            y_noisy = add_awgn(y_clean, snr_val, seed=42)
            spec_img, mel_freqs = audio_to_mel_image(y_noisy, sr=sr, hop_length=hop_length)

            _, axes = plt.subplots(2, 2, figsize=(10.5, 6.5))
            axes = axes.flatten()

            for i, f_method in enumerate(filters):
                filt_img = apply_spatial_filter(spec_img, method=f_method)
                edges, _, _, pred_onsets = detect_onsets_canny(
                    filt_img, sr=sr, hop_length=hop_length, peak_thresh=peak_thresh
                )
                est_f0 = estimate_pitch_from_spec(filt_img, mel_freqs)

                min_len = min(len(gt_f0), len(est_f0))
                prec, rec, f1 = evaluate_onsets(gt_onsets, pred_onsets, tol=0.05)
                rpa = evaluate_rpa(gt_f0[:min_len], est_f0[:min_len])

                records.append({
                    "File": fname,
                    "Kondisi": snr_label,
                    "Filter": f_method,
                    "Precision (%)": round(prec, 2),
                    "Recall (%)": round(rec, 2),
                    "F1-Score (%)": round(f1, 2),
                    "RPA (%)": round(rpa, 2)
                })

                axes[i].imshow(edges, cmap="gray", aspect="auto")
                axes[i].set_title(
                    f"Canny - {f_method.upper()} ({snr_label})\nF1: {f1:.1f}% | RPA: {rpa:.1f}%",
                    fontsize=9.5
                )
                axes[i].axis("off")

            plt.suptitle(f"{fname} - {snr_label}", fontsize=11, fontweight="bold")
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f"{base}_grid_canny_{snr_label}.png"), dpi=300)
            plt.close()

    df = pd.DataFrame(records)
    summary = (
        df.groupby(["Kondisi", "Filter"])[["Precision (%)", "Recall (%)", "F1-Score (%)", "RPA (%)"]]
        .mean()
        .round(2)
    )
    df.to_csv(os.path.join(output_dir, "hasil_detail_makalah2.csv"), index=False)
    summary.to_csv(os.path.join(output_dir, "ringkasan_tabel_makalah2.csv"))

    print("\n=== RINGKASAN TABEL I MAKALAH 2 (SOLO BIOLA BERSIH + AWGN) ===")
    print(summary)

    # Uji tambahan untuk rekaman berderau asli (dipisahkan dari evaluasi SNR)
    run_real_noisy_tests(
        noisy_dir=noisy_dir,
        output_dir=output_dir,
        sr=sr,
        hop_length=hop_length,
        peak_thresh=peak_thresh
    )

    print(f"\nSelesai! Semua hasil CSV dan gambar tersimpan di '{output_dir}/'.")

if __name__ == "__main__":
    run_paper2_experiments(
        data_dir="dataset_violin",
        noisy_dir="dataset_violin_noisy",
        output_dir="hasil_makalah2"
    )