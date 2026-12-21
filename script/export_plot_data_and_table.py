"""
export_plot_data.py

只做两件事:
  1) 保存每个数据集的径向能量曲线 (r, clear, hazy, delta=hazy-clear) 到 txt
  2) 生成 k / r0 表 (k_r0_table.txt)

输出:
  plot_data/curves/<dataset>_curve.txt   # 四列: r, clear, hazy, delta
  plot_data/curves/all_curves.txt        # 五列: dataset, r, clear, hazy, delta
  plot_data/k_r0_table.txt               # 文本表: Dataset, Type, k, r0
"""
import os
import numpy as np
import cv2
import torch
from torch_dct import dct_2d
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from tqdm import tqdm

# ===================== 配置 =====================
NUM_BINS = 100
R_AXIS = np.linspace(0, 1, NUM_BINS)
VALID_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

OUT_DIR = 'plot_data'
CURVE_DIR = os.path.join(OUT_DIR, 'curves')
os.makedirs(CURVE_DIR, exist_ok=True)

ROOT = r'E:\PythonProject\DehazeLab\data'

DATASETS = {
    'RSHD-thick':          (os.path.join(ROOT, 'RSHD', 'thick', 'train', 'GT'),
                            os.path.join(ROOT, 'RSHD', 'thick', 'train', 'hazy'), 'Syn'),
    'SateHaze1K-thin':     (os.path.join(ROOT, 'Haze1k_thin', 'train', 'GT'),
                            os.path.join(ROOT, 'Haze1k_thin', 'train', 'hazy'), 'Syn'),
    'SateHaze1K-moderate': (os.path.join(ROOT, 'Haze1k_moderate', 'train', 'GT'),
                            os.path.join(ROOT, 'Haze1k_moderate', 'train', 'hazy'), 'Syn'),
    'SateHaze1K-thick':    (os.path.join(ROOT, 'Haze1k_thick', 'train', 'GT'),
                            os.path.join(ROOT, 'Haze1k_thick', 'train', 'hazy'), 'Syn'),
    'RRSHID-thin':         (os.path.join(ROOT, 'RRSHID', 'thin', 'train', 'GT'),
                            os.path.join(ROOT, 'RRSHID', 'thin', 'train', 'hazy'), 'Real'),
    'RRSHID-moderate':     (os.path.join(ROOT, 'RRSHID', 'moderate', 'train', 'GT'),
                            os.path.join(ROOT, 'RRSHID', 'moderate', 'train', 'hazy'), 'Real'),
    'RRSHID-thick':        (os.path.join(ROOT, 'RRSHID', 'thick', 'train', 'GT'),
                            os.path.join(ROOT, 'RRSHID', 'thick', 'train', 'hazy'), 'Real'),
    'CUHK-CR2':            (os.path.join(ROOT, 'CUHK_CR2', 'train', 'GT'),
                            os.path.join(ROOT, 'CUHK_CR2', 'train', 'hazy'), 'Real'),
}


# ===================== 谱统计 =====================
def load_image(path, resize_to=256):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (resize_to, resize_to))
    return img.astype(np.float32) / 255.0


def compute_radial_energy(img, num_bins):
    img_gray = np.mean(img, axis=2)
    tensor = torch.from_numpy(img_gray).unsqueeze(0).unsqueeze(0)
    dct = dct_2d(tensor, norm='ortho')[0, 0].numpy()

    energy = np.abs(dct) ** 2
    energy[0, 0] = 0.0  # 去掉 DC
    energy = np.log(energy + 1e-8)

    H, W = energy.shape
    yy, xx = np.mgrid[0:H, 0:W]
    radius = np.sqrt(yy ** 2 + xx ** 2)
    radius = radius / radius.max()

    bin_indices = np.clip((radius * (num_bins - 1)).astype(int), 0, num_bins - 1)
    flat_idx = bin_indices.ravel()
    radial_energy = np.bincount(flat_idx, weights=energy.ravel(), minlength=num_bins)
    counts = np.bincount(flat_idx, minlength=num_bins)

    radial_energy = radial_energy[:num_bins] / (counts[:num_bins] + 1e-8)
    radial_energy /= (radial_energy.sum() + 1e-8)
    return radial_energy


def process_folder(folder, num_bins):
    curves = []
    files = [f for f in os.listdir(folder) if f.lower().endswith(VALID_EXT)]
    for f in tqdm(files, desc=os.path.basename(folder), leave=False):
        img = load_image(os.path.join(folder, f))
        if img is not None:
            curves.append(compute_radial_energy(img, num_bins))
    return np.array(curves)


def analyze_pair(gt_folder, hazy_folder, num_bins):
    clear_curves = process_folder(gt_folder, num_bins)
    hazy_curves = process_folder(hazy_folder, num_bins)
    if len(clear_curves) == 0 or len(hazy_curves) == 0:
        return None

    # 保持和你画图脚本一致的平滑处理
    clear_mean = gaussian_filter1d(clear_curves.mean(axis=0), sigma=2)
    hazy_mean = gaussian_filter1d(hazy_curves.mean(axis=0), sigma=2)
    delta = hazy_mean - clear_mean

    return {
        'clear': clear_mean,
        'hazy': hazy_mean,
        'delta': delta,
        'n': int(min(len(clear_curves), len(hazy_curves)))
    }


# ===================== 拟合 =====================
def fit_k_r0(delta):
    A_scale = float(np.max(np.abs(delta)) + 1e-8)
    delta_n = delta / A_scale
    popt, _ = curve_fit(
        lambda r, k, r0: np.tanh(k * (r0 - r)),
        R_AXIS, delta_n,
        p0=[3.0, 0.5],
        bounds=([0.1, 0.02], [50.0, 0.8]),
        maxfev=30000,
    )
    return float(popt[0]), float(popt[1])


# ===================== 主流程 =====================
def main():
    results = {}

    for name, (gt, hazy, typ) in DATASETS.items():
        if not (os.path.exists(gt) and os.path.exists(hazy)):
            print(f"[skip] {name}")
            continue
        print(f"\n=== {name} ({typ}) ===")
        res = analyze_pair(gt, hazy, NUM_BINS)
        if res is None:
            continue
        try:
            k, r0 = fit_k_r0(res['delta'])
        except RuntimeError:
            k, r0 = float('nan'), float('nan')

        results[name] = {'type': typ, **res, 'k': k, 'r0': r0}

        # 1) 保存单数据集曲线 (四列: r, clear, hazy, delta)
        safe = name.replace('/', '_').replace(' ', '_')
        with open(os.path.join(CURVE_DIR, f'{safe}_curve.txt'), 'w') as f:
            f.write(f"# dataset: {name}, type: {typ}, n={res['n']}\n")
            f.write("# r, clear, hazy, delta(hazy-clear)\n")
            for i in range(NUM_BINS):
                f.write(f"{R_AXIS[i]:.6f}, {res['clear'][i]:+.8f}, {res['hazy'][i]:+.8f}, {res['delta'][i]:+.8f}\n")
        print(f"    k={k:.3f}, r0={r0:.3f}, n={res['n']}")

    # 2) 汇总曲线 (五列: dataset, r, clear, hazy, delta)
    with open(os.path.join(CURVE_DIR, 'all_curves.txt'), 'w') as f:
        f.write("# dataset, r, clear, hazy, delta(hazy-clear)\n")
        for name, r in results.items():
            for i in range(NUM_BINS):
                f.write(f"{name}, {R_AXIS[i]:.6f}, {r['clear'][i]:+.8f}, {r['hazy'][i]:+.8f}, {r['delta'][i]:+.8f}\n")

    # 3) 参数表 txt
    with open(os.path.join(OUT_DIR, 'k_r0_table.txt'), 'w') as f:
        f.write("{:<24}{:<8}{:>8}{:>10}\n".format("Dataset", "Type", "k", "r0"))
        f.write("-" * 50 + "\n")
        for name, r in results.items():
            f.write("{:<24}{:<8}{:>8.3f}{:>10.3f}\n".format(
                name, r['type'], r['k'], r['r0']))

    print(f"\n[OK] 曲线数据 -> {CURVE_DIR}")
    print(f"[OK] 参数表   -> {OUT_DIR}/k_r0_table.txt")


if __name__ == "__main__":
    main()