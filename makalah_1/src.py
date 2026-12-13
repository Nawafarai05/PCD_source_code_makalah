import os
import glob
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.filters import threshold_sauvola
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# ==============================================================================
# 0. HELPER RESIZE PROPORSIONAL AGAR CEPAT & SKALA PARANADA SERAGAM
# ==============================================================================
def load_and_resize_gray(fpath, max_width=1200):
    img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape
    if w > max_width:
        scale = max_width / float(w)
        new_h = int(h * scale)
        img = cv2.resize(img, (max_width, new_h), interpolation=cv2.INTER_AREA)
    return img

# ==============================================================================
# 1. PEMBANGKIT DEGRADASI SINTETIS
# ==============================================================================
def synthesize_degradation(clean_gray, mode="combined", seed=42):
    rng = np.random.default_rng(seed)
    img = clean_gray.astype(np.float32)
    h, w = img.shape
    y, x = np.ogrid[:h, :w]

    if mode in ["shadow", "combined"]:
        illumination = 0.45 + 0.55 * (x / max(w, 1)) * (1.0 - 0.3 * (y / max(h, 1)))
        img = img * illumination

    if mode in ["faded", "combined"]:
        img = img * 0.65 + 75.0

    if mode in ["bleed", "combined"]:
        bleed = cv2.flip(clean_gray, 1).astype(np.float32)
        bleed = cv2.GaussianBlur(bleed, (15, 15), 0)
        img = img - 0.18 * (255.0 - bleed)

    if mode in ["noise", "combined"]:
        noise = rng.normal(0, 8.0, img.shape)
        img = img + noise

    return np.clip(img, 0, 255).astype(np.uint8)

# ==============================================================================
# 2. PIPELINE RESTORASI MORFOLOGIS (BACKGROUND ESTIMATION + BLACK TOP-HAT)
# ==============================================================================
def restore_sheet_music(degraded_gray, se_size=25):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (se_size, se_size))
    background = cv2.morphologyEx(degraded_gray, cv2.MORPH_CLOSE, kernel)
    norm_img = cv2.divide(degraded_gray, background, scale=255)
    tophat = cv2.morphologyEx(norm_img, cv2.MORPH_BLACKHAT, kernel)
    inverted_tophat = cv2.subtract(255, tophat)
    enhanced = cv2.addWeighted(norm_img, 0.7, inverted_tophat, 0.3, 0)
    return background, norm_img, enhanced

# ==============================================================================
# 3. METODE BINARISASI KOMPARATIF
# ==============================================================================
def binarize_methods(degraded_gray, enhanced_gray, window_size=31, k_sauvola=0.2):
    results = {}

    _, otsu_raw = cv2.threshold(degraded_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results["1_Otsu_Raw"] = otsu_raw

    _, otsu_restored = cv2.threshold(enhanced_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results["2_Restored_Otsu"] = otsu_restored

    adapt_gauss = cv2.adaptiveThreshold(
        enhanced_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, window_size, 12
    )
    results["3_Restored_AdaptGauss"] = adapt_gauss

    thresh_s = threshold_sauvola(enhanced_gray, window_size=window_size, k=k_sauvola)
    sauvola_bin = (enhanced_gray > thresh_s).astype(np.uint8) * 255
    results["4_Restored_Sauvola"] = sauvola_bin

    return results

# ==============================================================================
# 4. EVALUASI METRIK KUANTITATIF
# ==============================================================================
def compute_metrics(gt_bin, pred_bin):
    p_val = psnr(gt_bin, pred_bin, data_range=255)
    s_val = ssim(gt_bin, pred_bin, data_range=255)

    gt_ink = (gt_bin == 0)
    pred_ink = (pred_bin == 0)

    tp = np.logical_and(gt_ink, pred_ink).sum()
    fp = np.logical_and(~gt_ink, pred_ink).sum()
    fn = np.logical_and(gt_ink, ~pred_ink).sum()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f_measure = 2 * precision * recall / (precision + recall + 1e-8)

    return p_val, s_val, precision * 100, recall * 100, f_measure * 100

# ==============================================================================
# 5. VISUALISASI GRID PERBANDINGAN UNTUK MAKALAH
# ==============================================================================
def save_comparison_grid(images_dict, save_path, suptitle=""):
    n = len(images_dict)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.6 * rows))
    axes = np.array(axes).reshape(-1)

    for idx, (title, img) in enumerate(images_dict.items()):
        axes[idx].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[idx].set_title(title, fontsize=10, fontweight="bold")
        axes[idx].axis("off")

    for idx in range(n, len(axes)):
        axes[idx].axis("off")

    if suptitle:
        plt.suptitle(suptitle, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

# ==============================================================================
# 6. EKSPERIMEN UTAMA
# ==============================================================================
def run_all_experiments(
    clean_dir="dataset_clean",
    real_dir="dataset_real",
    output_dir="hasil_makalah1",
    default_se=25,
    max_width=1200
):
    t0 = time.time()
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "visual_sintetis"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "visual_nyata"), exist_ok=True)

    clean_files = sorted(
        [f for f in glob.glob(os.path.join(clean_dir, "*")) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    )

    if not clean_files:
        print(f"[PERINGATAN] Folder '{clean_dir}' kosong atau tidak ditemukan.")
        return

    print(f"Memproses {len(clean_files)} citra partitur sintetis (lebar distandarisasi maks {max_width} px)...")
    records = []
    degradation_modes = ["shadow", "faded", "bleed", "combined"]
    cached_clean = []

    for idx, fpath in enumerate(clean_files):
        fname = os.path.basename(fpath)
        base = os.path.splitext(fname)[0]
        clean = load_and_resize_gray(fpath, max_width=max_width)
        _, gt_bin = cv2.threshold(clean, 127, 255, cv2.THRESH_BINARY)
        cached_clean.append((idx, fname, clean, gt_bin))

        for deg_mode in degradation_modes:
            degraded = synthesize_degradation(clean, mode=deg_mode, seed=42 + idx)
            bg, norm_img, enhanced = restore_sheet_music(degraded, se_size=default_se)
            bin_outputs = binarize_methods(degraded, enhanced)

            for method_name, pred_bin in bin_outputs.items():
                p_val, s_val, prec, rec, f1 = compute_metrics(gt_bin, pred_bin)
                records.append({
                    "File": fname,
                    "Degradasi": deg_mode,
                    "Metode": method_name,
                    "PSNR (dB)": p_val,
                    "SSIM": s_val,
                    "Precision (%)": prec,
                    "Recall (%)": rec,
                    "F-Measure (%)": f1
                })

            if deg_mode == "combined" and idx < 3:
                grid_dict = {
                    "(a) Citra Terdegradasi": degraded,
                    "(b) Estimasi Latar Belakang": bg,
                    "(c) Hasil Top-Hat Enhancement": enhanced,
                    "(d) Otsu Tanpa Restorasi": bin_outputs["1_Otsu_Raw"],
                    "(e) Restored + Adapt. Gaussian": bin_outputs["3_Restored_AdaptGauss"],
                    "(f) Restored + Sauvola": bin_outputs["4_Restored_Sauvola"],
                }
                save_comparison_grid(
                    grid_dict,
                    os.path.join(output_dir, "visual_sintetis", f"{base}_grid_combined.png"),
                    suptitle=f"Perbandingan Tahapan Restorasi & Binarisasi ({fname})"
                )

        print(f"  [{idx+1}/{len(clean_files)}] Selesai: {fname} ({time.time()-t0:.1f} dtk)")

    df = pd.DataFrame(records)
    summary = (
        df.groupby(["Degradasi", "Metode"])[["PSNR (dB)", "SSIM", "Precision (%)", "Recall (%)", "F-Measure (%)"]]
        .mean()
        .round({"PSNR (dB)": 2, "SSIM": 4, "Precision (%)": 2, "Recall (%)": 2, "F-Measure (%)": 2})
    )
    df.to_csv(os.path.join(output_dir, "hasil_detail_per_file.csv"), index=False)
    summary.to_csv(os.path.join(output_dir, "ringkasan_tabel_ieee.csv"))

    print("\n=== RINGKASAN TABEL I (UNTUK BAB IV.A) ===")
    print(summary)

    # Analisis sensitivitas ukuran Structuring Element (SE)
    print("\nMenjalankan analisis sensitivitas ukuran Structuring Element (SE)...")
    se_sizes = [9, 15, 21, 25, 33, 41]
    sens_records = []

    for d in se_sizes:
        f1_list, psnr_list = [], []
        for idx, fname, clean, gt_bin in cached_clean:
            degraded = synthesize_degradation(clean, mode="combined", seed=42 + idx)
            _, _, enhanced = restore_sheet_music(degraded, se_size=d)
            thresh_s = threshold_sauvola(enhanced, window_size=31, k=0.2)
            pred_bin = (enhanced > thresh_s).astype(np.uint8) * 255
            p_val, _, _, _, f1 = compute_metrics(gt_bin, pred_bin)
            f1_list.append(f1)
            psnr_list.append(p_val)

        sens_records.append({
            "SE_Diameter": d,
            "Mean_F_Measure (%)": round(float(np.mean(f1_list)), 2),
            "Mean_PSNR (dB)": round(float(np.mean(psnr_list)), 2)
        })
        print(f"  SE d={d} selesai ({time.time()-t0:.1f} dtk)")

    df_sens = pd.DataFrame(sens_records)
    df_sens.to_csv(os.path.join(output_dir, "hasil_sensitivitas_se.csv"), index=False)
    print("\n=== HASIL SENSITIVITAS DIAMETER SE (UNTUK BAB IV.B) ===")
    print(df_sens.to_string(index=False))

    fig, ax1 = plt.subplots(figsize=(6.5, 3.8))
    ax1.set_xlabel("Diameter Structuring Element (piksel)", fontsize=10)
    ax1.set_ylabel("Rata-rata F-Measure (%)", color="tab:blue", fontsize=10)
    l1 = ax1.plot(
        df_sens["SE_Diameter"], df_sens["Mean_F_Measure (%)"],
        marker="o", color="tab:blue", linewidth=2, label="F-Measure (%)"
    )
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_xticks(se_sizes)
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Rata-rata PSNR (dB)", color="tab:red", fontsize=10)
    l2 = ax2.plot(
        df_sens["SE_Diameter"], df_sens["Mean_PSNR (dB)"],
        marker="s", linestyle="--", color="tab:red", linewidth=2, label="PSNR (dB)"
    )
    ax2.tick_params(axis="y", labelcolor="tab:red")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="lower right", fontsize=9)
    plt.title("Pengaruh Diameter Structuring Element terhadap F-Measure dan PSNR", fontsize=10.5)
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig3_sensitivitas_se.png"), dpi=300)
    plt.close()

    # Uji kualitatif foto partitur nyata
    real_files = sorted(
        [f for f in glob.glob(os.path.join(real_dir, "*")) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    )
    if real_files:
        print(f"\nMemproses {len(real_files)} foto partitur fisik nyata...")
        for fpath in real_files:
            fname = os.path.basename(fpath)
            base = os.path.splitext(fname)[0]
            real_gray = load_and_resize_gray(fpath, max_width=max_width)
            bg, _, enhanced = restore_sheet_music(real_gray, se_size=default_se)
            bin_outputs = binarize_methods(real_gray, enhanced)

            grid_real = {
                "(a) Foto Partitur Asli": real_gray,
                "(b) Estimasi Latar Belakang": bg,
                "(c) Top-Hat Enhancement": enhanced,
                "(d) Otsu Tanpa Restorasi": bin_outputs["1_Otsu_Raw"],
                "(e) Restored + Adapt. Gaussian": bin_outputs["3_Restored_AdaptGauss"],
                "(f) Restored + Sauvola": bin_outputs["4_Restored_Sauvola"],
            }
            save_comparison_grid(
                grid_real,
                os.path.join(output_dir, "visual_nyata", f"{base}_grid_real.png"),
                suptitle=f"Uji Kualitatif Citra Partitur Fisik ({fname})"
            )

    print(f"\nSelesai dalam {time.time()-t0:.1f} detik! Hasil tersimpan di '{output_dir}/'.")

if __name__ == "__main__":
    run_all_experiments(
        clean_dir="dataset_clean",
        real_dir="dataset_real",
        output_dir="hasil_makalah1",
        default_se=25,
        max_width=1200
    )