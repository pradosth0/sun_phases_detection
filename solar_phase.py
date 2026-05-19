"""
Predict solar cycle phase from SOHO/MDI continuum images.

Pipeline:
  1. fetch  : download one MDI continuum browse image per day (1999-2010)
  2. check  : visualize a grid of downloaded images
  3. feats  : extract sunspot features per image
  4. train  : KFold regression of normalized cycle phase

Run stages in order, e.g.:
    python solar_phase.py fetch --step 14 --max 400
    python solar_phase.py check
    python solar_phase.py feats
    python solar_phase.py train
or:
    python solar_phase.py all
"""

from __future__ import annotations
import argparse
import io
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).parent
CACHE = ROOT / "cache"
IMG_DIR = CACHE / "images"
FIG_DIR = ROOT / "figures"
FEAT_CSV = CACHE / "features.csv"
IMG_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Solar cycle reference points (SIDC / NOAA)
# Phase is normalized to [0,1] inside the enclosing cycle: 0 = minimum start,
# 1 = next minimum.
# ---------------------------------------------------------------------------
CYCLE_MINIMA = [
    ("23", date(1996, 8, 1)),
    ("24", date(2008, 12, 1)),
    ("25", date(2019, 12, 1)),
    ("26", date(2030, 7, 1)),  # rough projection, only used as right endpoint
]


def cycle_phase(d: date) -> tuple[str, float, int]:
    """Return (cycle_name, phase_0_1, days_since_min) for a given date."""
    for i in range(len(CYCLE_MINIMA) - 1):
        name, start = CYCLE_MINIMA[i]
        _, end = CYCLE_MINIMA[i + 1]
        if start <= d < end:
            total = (end - start).days
            elapsed = (d - start).days
            return name, elapsed / total, elapsed
    raise ValueError(f"date {d} outside known cycles")


# ---------------------------------------------------------------------------
# Image download
# ---------------------------------------------------------------------------
# The SOHO Theater pulls daily browse JPGs from the reprocessed MDI archive:
#   https://soho.nascom.nasa.gov/data/REPROCESSING/Completed/YYYY/mdiigr/YYYYMMDD/
# Filenames:  YYYYMMDD_HHMM_mdiigr_512.jpg   (also _1024.jpg variant)
# We list the day directory, pick one 512-px frame around mid-day.
# ---------------------------------------------------------------------------
BASE = "https://soho.nascom.nasa.gov/data"
DAY_DIR = BASE + "/REPROCESSING/Completed/{y}/mdiigr/{y}{m:02d}{d:02d}/"

USER_AGENT = "TIPE-solar-cycle-study/0.1 (educational; contact thomas.prados@gmail.com)"
HEADERS = {"User-Agent": USER_AGENT}

LINK_RE = re.compile(r'href="([^"?][^"]*\.(?:jpg|gif|png))"', re.IGNORECASE)


def _http_get(url: str, timeout: int = 30) -> requests.Response | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        if r.status_code == 200:
            return r
    except requests.RequestException:
        return None
    return None


def list_day_images(d: date) -> list[str]:
    """Return absolute URLs of MDI continuum 512px images for that day, if any."""
    url = DAY_DIR.format(y=d.year, m=d.month, d=d.day)
    r = _http_get(url)
    if not r:
        return []
    files = LINK_RE.findall(r.text)
    files = [f for f in files if "mdiigr_512" in f.lower()]
    # sort so the frame closest to 12:00 comes first
    def hhmm(f: str) -> int:
        m = re.search(r"_(\d{4})_mdiigr", f)
        return int(m.group(1)) if m else 9999
    files.sort(key=lambda f: abs(hhmm(f) - 1200))
    return [url + f for f in files]


def assess_quality(arr: np.ndarray) -> tuple[bool, str]:
    """
    Reject MDI frames that are cut / partially black / missing data.
    Heuristics:
      - too many pure-black pixels (large dropout band)
      - the bright disk is not roughly circular (truncated by a cut)
      - the disk is too small relative to the frame
      - the disk is too close to an edge (frame is cropped)
    Returns (ok, reason).
    """
    H, W = arr.shape
    # 1. dropout: fraction of near-zero pixels in the full frame.
    #    MDI sun-on-black background has ~50-60% black; a corrupt frame
    #    bumps this much higher. Use a generous threshold.
    black_frac = float((arr < 5).mean())
    if black_frac > 0.78:
        return False, f"black_frac={black_frac:.2f}"

    # 2. circularity of the bright region (the disk)
    sm = filters.gaussian(arr, sigma=2.0, preserve_range=True)
    try:
        thr = filters.threshold_otsu(sm)
    except ValueError:
        return False, "otsu_failed"
    bw = sm > thr
    bw = morphology.remove_small_objects(bw, min_size=500)
    if not bw.any():
        return False, "no_disk"
    lab = measure.label(bw)
    props = sorted(measure.regionprops(lab), key=lambda p: p.area, reverse=True)
    p = props[0]
    # solidity = area / convex_area; a clean disk is ~0.99, a half-cut disk drops fast
    if p.solidity < 0.93:
        return False, f"solidity={p.solidity:.2f}"
    # extent = area / bbox_area; for a full circle ~ pi/4 ≈ 0.785
    if not (0.70 < p.extent < 0.83):
        return False, f"extent={p.extent:.2f}"
    # disk must be a reasonable size
    r_est = np.sqrt(p.area / np.pi)
    if r_est < 0.20 * min(H, W) or r_est > 0.55 * min(H, W):
        return False, f"radius={r_est:.0f}"
    # disk centre too close to an edge → frame cropped
    cy, cx = p.centroid
    margin = min(cy, cx, H - cy, W - cx)
    if margin < 0.8 * r_est:
        return False, f"edge_margin={margin:.0f}"
    return True, "ok"


def download_one_per_day(start: date, end: date, step_days: int = 14,
                         max_images: int = 400) -> pd.DataFrame:
    """Download at most one image per sampled day. Returns a manifest DataFrame."""
    rows = []
    cur = start
    pbar = tqdm(total=max_images, desc="download")
    rejected = 0
    while cur <= end and len(rows) < max_images:
        local = IMG_DIR / f"{cur.isoformat()}.jpg"
        # Re-validate any cached file: if it was downloaded before the quality
        # gate existed, drop it so we retry from the archive.
        if local.exists() and local.stat().st_size > 1000:
            try:
                arr = np.array(Image.open(local).convert("L"))
                ok, _ = assess_quality(arr)
            except Exception:
                ok = False
            if ok:
                rows.append({"date": cur.isoformat(), "path": str(local), "ok": True})
                pbar.update(1)
                cur += timedelta(days=step_days)
                continue
            else:
                local.unlink(missing_ok=True)

        urls = list_day_images(cur)
        saved = False
        # try every available frame for that day until one passes quality
        for u in urls:
            r = _http_get(u, timeout=45)
            if r is None or len(r.content) < 5000:
                continue
            try:
                im = Image.open(io.BytesIO(r.content)).convert("L")
                im.thumbnail((512, 512))
                arr = np.array(im)
            except Exception:
                continue
            ok, reason = assess_quality(arr)
            if not ok:
                rejected += 1
                continue
            im.save(local, format="JPEG", quality=85)
            rows.append({"date": cur.isoformat(), "path": str(local), "ok": True})
            saved = True
            pbar.update(1)
            break
        if not saved:
            rows.append({"date": cur.isoformat(), "path": "", "ok": False})
        cur += timedelta(days=step_days)
        time.sleep(0.3)  # be polite to SOHO
    pbar.close()
    if rejected:
        print(f"  rejected {rejected} frames for quality (cut / black band / off-centre)")

    df = pd.DataFrame(rows)
    df.to_csv(CACHE / "manifest.csv", index=False)
    ok = df["ok"].sum() if len(df) else 0
    print(f"  downloaded {ok}/{len(df)} days")
    return df


# ---------------------------------------------------------------------------
# Visual sanity check
# ---------------------------------------------------------------------------
def check_grid(n: int = 16) -> None:
    import matplotlib.pyplot as plt
    df = pd.read_csv(CACHE / "manifest.csv")
    df = df[df["ok"]].reset_index(drop=True)
    if df.empty:
        print("no images yet — run `fetch` first"); return
    sample = df.sample(min(n, len(df)), random_state=0).sort_values("date")
    cols = 4
    rows = (len(sample) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.6))
    for ax, (_, row) in zip(np.array(axes).ravel(), sample.iterrows()):
        try:
            im = np.array(Image.open(row["path"]).convert("L"))
            ax.imshow(im, cmap="gray")
        except Exception as e:
            ax.text(0.5, 0.5, f"err\n{e}", ha="center")
        ax.set_title(row["date"], fontsize=8)
        ax.axis("off")
    for ax in np.array(axes).ravel()[len(sample):]:
        ax.axis("off")
    fig.tight_layout()
    out = FIG_DIR / "samples.png"
    fig.savefig(out, dpi=110)
    print(f"  wrote {out}")


# ---------------------------------------------------------------------------
# Image analysis  →  sunspot features
#
# Approach (light enough for a laptop):
#  1. Find the solar disk: Otsu on smoothed image, take the largest component,
#     fit a bounding circle (centroid + radius from area).
#  2. Inside the disk, compute the median brightness as the local "quiet sun".
#  3. Sunspots = pixels significantly darker than the quiet sun (threshold by
#     local std).  Morphological cleanup, then label connected components.
#  4. For each spot record area, eccentricity, mean intensity. Aggregate.
#
# This mirrors the standard approach in the literature (e.g. Curto et al.,
# Zharkov et al.) but stays purely on intensity images — no magnetograms.
# ---------------------------------------------------------------------------
from skimage import filters, measure, morphology
from skimage.draw import disk as sk_disk


@dataclass
class DiskFit:
    cy: float
    cx: float
    r: float
    mask: np.ndarray


def fit_disk(img: np.ndarray) -> DiskFit | None:
    sm = filters.gaussian(img, sigma=2.0, preserve_range=True)
    try:
        thr = filters.threshold_otsu(sm)
    except ValueError:
        return None
    bw = sm > thr
    bw = morphology.remove_small_objects(bw, min_size=500)
    if not bw.any():
        return None
    lab = measure.label(bw)
    props = measure.regionprops(lab)
    props.sort(key=lambda p: p.area, reverse=True)
    p = props[0]
    cy, cx = p.centroid
    r = np.sqrt(p.area / np.pi)
    H, W = img.shape
    mask = np.zeros_like(img, dtype=bool)
    rr, cc = sk_disk((cy, cx), r * 0.97, shape=img.shape)
    mask[rr, cc] = True
    return DiskFit(cy=cy, cx=cx, r=r, mask=mask)


def extract_features(img: np.ndarray) -> dict:
    """Return a feature dict for a single grayscale image."""
    img = img.astype(np.float32)
    fit = fit_disk(img)
    if fit is None or fit.r < 30:
        return {"disk_ok": 0}
    inside = img[fit.mask]
    qsun = float(np.median(inside))
    sd = float(np.std(inside))
    if sd < 1e-3:
        return {"disk_ok": 0}

    # Sunspot detection: darker than quiet sun by k*std
    k = 2.5
    spot_mask = (img < (qsun - k * sd)) & fit.mask
    spot_mask = morphology.remove_small_objects(spot_mask, min_size=4)
    spot_mask = morphology.binary_closing(spot_mask, morphology.disk(1))

    lab = measure.label(spot_mask)
    props = measure.regionprops(lab, intensity_image=img)

    # filter out limb-darkening artefacts: keep spots inside 0.92 R
    keep = []
    for p in props:
        dy = p.centroid[0] - fit.cy
        dx = p.centroid[1] - fit.cx
        rho = np.sqrt(dy * dy + dx * dx) / fit.r
        if rho < 0.92 and p.area >= 4:
            keep.append((p, rho))

    n_spots = len(keep)
    if n_spots == 0:
        return {
            "disk_ok": 1, "n_spots": 0, "total_area_frac": 0.0,
            "mean_area": 0.0, "max_area": 0.0,
            "mean_ecc": 0.0, "mean_depth": 0.0,
            "n_large": 0, "lat_spread": 0.0, "qsun": qsun,
        }

    areas = np.array([p.area for p, _ in keep], dtype=float)
    eccs = np.array([p.eccentricity for p, _ in keep])
    depths = np.array([(qsun - p.mean_intensity) / qsun for p, _ in keep])
    # latitude proxy = signed normalized y-offset from disk centre
    lats = np.array([(p.centroid[0] - fit.cy) / fit.r for p, _ in keep])

    disk_area = np.pi * fit.r ** 2
    return {
        "disk_ok": 1,
        "n_spots": int(n_spots),
        "total_area_frac": float(areas.sum() / disk_area),
        "mean_area": float(areas.mean()),
        "max_area": float(areas.max()),
        "mean_ecc": float(eccs.mean()),
        "mean_depth": float(depths.mean()),
        "n_large": int((areas > 50).sum()),
        "lat_spread": float(lats.std()),
        "qsun": qsun,
    }


def build_features() -> pd.DataFrame:
    df = pd.read_csv(CACHE / "manifest.csv")
    df = df[df["ok"]].reset_index(drop=True)
    out = []
    n_qc_reject = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc="features"):
        try:
            im = np.array(Image.open(row["path"]).convert("L"))
        except Exception:
            continue
        ok, reason = assess_quality(im)
        if not ok:
            n_qc_reject += 1
            continue
        feats = extract_features(im)
        d = date.fromisoformat(row["date"])
        cyc, ph, days = cycle_phase(d)
        feats["date"] = row["date"]
        feats["cycle"] = cyc
        feats["phase"] = ph
        feats["days_since_min"] = days
        out.append(feats)
    F = pd.DataFrame(out).fillna(0)
    F.to_csv(FEAT_CSV, index=False)
    print(f"  wrote {FEAT_CSV} ({len(F)} rows, {n_qc_reject} skipped on quality)")
    return F


def viz_features_demo(n: int = 6) -> None:
    """Show the disk fit + detected spots on a handful of images."""
    import matplotlib.pyplot as plt
    df = pd.read_csv(CACHE / "manifest.csv")
    df = df[df["ok"]].sample(min(n, len(df)), random_state=1)
    fig, axes = plt.subplots(2, n, figsize=(n * 2.4, 5))
    for j, (_, row) in enumerate(df.iterrows()):
        im = np.array(Image.open(row["path"]).convert("L")).astype(np.float32)
        fit = fit_disk(im)
        axes[0, j].imshow(im, cmap="gray"); axes[0, j].set_title(row["date"], fontsize=8); axes[0, j].axis("off")
        if fit is None:
            axes[1, j].axis("off"); continue
        inside = im[fit.mask]
        qsun = np.median(inside); sd = np.std(inside)
        spot_mask = (im < (qsun - 2.5 * sd)) & fit.mask
        spot_mask = morphology.remove_small_objects(spot_mask, min_size=4)
        overlay = np.stack([im, im, im], axis=-1) / 255.0
        overlay[spot_mask] = [1.0, 0.2, 0.2]
        axes[1, j].imshow(overlay); axes[1, j].axis("off")
    fig.tight_layout()
    out = FIG_DIR / "feature_demo.png"
    fig.savefig(out, dpi=110)
    print(f"  wrote {out}")


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def train_models() -> None:
    import matplotlib.pyplot as plt
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.preprocessing import StandardScaler

    F = pd.read_csv(FEAT_CSV)
    F = F[F["disk_ok"] == 1].reset_index(drop=True)
    feat_cols = ["n_spots", "total_area_frac", "mean_area", "max_area",
                 "mean_ecc", "mean_depth", "n_large", "lat_spread"]
    X = F[feat_cols].values.astype(float)
    y = F["phase"].values.astype(float)
    print(f"  training on {len(F)} rows, {X.shape[1]} features")

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge(α=1)": Ridge(alpha=1.0),
        "RandomForest(100)": RandomForestRegressor(n_estimators=100, random_state=0,
                                                   n_jobs=-1, max_depth=None),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    results = {}
    preds_for_plot = {}
    for name, base in models.items():
        maes, r2s, day_errs = [], [], []
        all_pred = np.zeros_like(y)
        for tr, te in kf.split(X):
            sc = StandardScaler().fit(X[tr])
            Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            m = base.__class__(**base.get_params())
            m.fit(Xtr, y[tr])
            p = m.predict(Xte)
            all_pred[te] = p
            maes.append(mean_absolute_error(y[te], p))
            r2s.append(r2_score(y[te], p))
            # day error: phase * cycle length (~11y = 4015d)
            day_errs.append(np.mean(np.abs(y[te] - p)) * 4015)
        results[name] = {
            "MAE_phase":   float(np.mean(maes)),
            "MAE_phase_sd":float(np.std(maes)),
            "R2":          float(np.mean(r2s)),
            "R2_sd":       float(np.std(r2s)),
            "MAE_days":    float(np.mean(day_errs)),
        }
        preds_for_plot[name] = all_pred

    print("\n  5-fold CV results")
    print("  " + "-" * 70)
    print(f"  {'model':<22} {'MAE(phase)':>12} {'R²':>10} {'≈ MAE(days)':>14}")
    for name, r in results.items():
        print(f"  {name:<22} {r['MAE_phase']:.3f}±{r['MAE_phase_sd']:.3f} "
              f"{r['R2']:>8.3f} {r['MAE_days']:>12.0f}")

    # plots: true vs predicted, and feature importance for the RF
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 4))
    for ax, (name, pred) in zip(axes, preds_for_plot.items()):
        ax.scatter(y, pred, s=10, alpha=0.6)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlabel("true phase"); ax.set_ylabel("predicted")
        ax.set_title(f"{name}\nMAE={results[name]['MAE_phase']:.3f}")
        ax.set_xlim(0, 1); ax.set_ylim(-0.1, 1.1)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pred_vs_true.png", dpi=110)
    print(f"  wrote {FIG_DIR / 'pred_vs_true.png'}")

    # phase trajectory over time
    F2 = F.copy(); F2["pred"] = preds_for_plot["RandomForest(100)"]
    F2["date"] = pd.to_datetime(F2["date"])
    F2 = F2.sort_values("date")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(F2["date"], F2["phase"], label="true phase", lw=1)
    ax.plot(F2["date"], F2["pred"], label="RF predicted", lw=1, alpha=0.8)
    ax.set_ylabel("normalized cycle phase"); ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "trajectory.png", dpi=110)
    print(f"  wrote {FIG_DIR / 'trajectory.png'}")

    # RF feature importances
    rf = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1).fit(
        StandardScaler().fit_transform(X), y)
    imp = pd.Series(rf.feature_importances_, index=feat_cols).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    imp.plot.barh(ax=ax); ax.set_title("RF feature importance")
    fig.tight_layout(); fig.savefig(FIG_DIR / "feat_importance.png", dpi=110)
    print(f"  wrote {FIG_DIR / 'feat_importance.png'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fetch", "check", "feats", "train", "all"])
    p.add_argument("--start", default="1999-01-01")
    p.add_argument("--end",   default="2010-12-31")
    p.add_argument("--step",  type=int, default=14, help="sampling step in days")
    p.add_argument("--max",   type=int, default=400, help="max images to download")
    args = p.parse_args()

    if args.stage in ("fetch", "all"):
        print("→ fetch")
        download_one_per_day(date.fromisoformat(args.start),
                             date.fromisoformat(args.end),
                             step_days=args.step, max_images=args.max)
    if args.stage in ("check", "all"):
        print("→ check (visual)")
        check_grid()
    if args.stage in ("feats", "all"):
        print("→ features")
        build_features()
        viz_features_demo()
    if args.stage in ("train", "all"):
        print("→ train")
        train_models()


if __name__ == "__main__":
    main()
