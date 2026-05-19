"""
Rotation-aggregated solar cycle phase prediction.

Same idea as solar_phase.py (v1) but:
  - bin images into Carrington rotations (~27.27 days)
  - aggregate per-image features over each rotation (mean / std / slope)
  - add latitude-based features (Spörer's law) to attack the rising-vs-falling
    confusion seen in v1
  - compare two targets:
        phase        : 0=cycle min  →  1=next min   (same as v1)
        dist_to_max  : 0=cycle max  →  1=adjacent min (symmetric about max)

Stages:
    python solar_phase_rot.py fetch    # step=7, reuses v1 cache
    python solar_phase_rot.py feats    # per-image features (incl. latitudes)
    python solar_phase_rot.py agg      # rotation-level aggregation
    python solar_phase_rot.py train    # CV for both targets
    python solar_phase_rot.py all
"""
from __future__ import annotations
import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image

# reuse v1 building blocks
from solar_phase import (
    CACHE, FIG_DIR, IMG_DIR, CYCLE_MINIMA, cycle_phase,
    download_one_per_day, assess_quality, fit_disk,
)
from skimage import filters, measure, morphology

PER_IMG_CSV = CACHE / "features_per_image.csv"
PER_ROT_CSV = CACHE / "features_per_rotation.csv"
PER_WIN_CSV = CACHE / "features_per_window.csv"

# Carrington synodic period
CR_DAYS = 27.2753
ROT_ANCHOR = date(1996, 8, 1)  # arbitrary, aligns with cycle 23 start

# Approximate cycle maxima (SIDC smoothed sunspot peaks)
CYCLE_MAXIMA = {
    "23": date(2001, 11, 1),
    "24": date(2014, 4, 1),
    "25": date(2024, 10, 1),
}


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
def dist_to_max(d: date) -> float:
    """Normalized distance to the cycle's maximum.
       0 at the max, 1 at the further-away minimum of the enclosing cycle."""
    cyc, _, _ = cycle_phase(d)
    dmax = CYCLE_MAXIMA[cyc]
    minima = dict(CYCLE_MINIMA)
    idx = [i for i, (n, _) in enumerate(CYCLE_MINIMA) if n == cyc][0]
    start = CYCLE_MINIMA[idx][1]
    end = CYCLE_MINIMA[idx + 1][1]
    half = max((dmax - start).days, (end - dmax).days)
    return abs((d - dmax).days) / half


def carrington_bin(d: date) -> int:
    return int((d - ROT_ANCHOR).days // CR_DAYS)


# ---------------------------------------------------------------------------
# Per-image feature extraction (extends v1 with latitude stats)
# ---------------------------------------------------------------------------
PER_IMG_FEATS = [
    "n_spots", "total_area_frac", "mean_area", "max_area",
    "mean_ecc", "mean_depth", "n_large", "lat_spread",
    "mean_abs_lat", "signed_mean_lat", "ns_asymmetry",
]


def extract_features_lat(img: np.ndarray) -> dict:
    """Like solar_phase.extract_features but also returns latitude-based stats."""
    img = img.astype(np.float32)
    fit = fit_disk(img)
    if fit is None or fit.r < 30:
        return {"disk_ok": 0}
    inside = img[fit.mask]
    qsun = float(np.median(inside))
    sd = float(np.std(inside))
    if sd < 1e-3:
        return {"disk_ok": 0}

    spot_mask = (img < (qsun - 2.5 * sd)) & fit.mask
    spot_mask = morphology.remove_small_objects(spot_mask, min_size=4)
    spot_mask = morphology.binary_closing(spot_mask, morphology.disk(1))
    lab = measure.label(spot_mask)
    props = measure.regionprops(lab, intensity_image=img)

    keep = []
    for p in props:
        dy = p.centroid[0] - fit.cy
        dx = p.centroid[1] - fit.cx
        rho = np.sqrt(dy * dy + dx * dx) / fit.r
        if rho < 0.92 and p.area >= 4:
            keep.append((p, rho, dy, dx))

    base = {"disk_ok": 1, "qsun": qsun}
    if not keep:
        return {**base, **{k: 0.0 for k in PER_IMG_FEATS}}

    areas = np.array([p.area for p, *_ in keep], float)
    eccs = np.array([p.eccentricity for p, *_ in keep])
    depths = np.array([(qsun - p.intensity_mean) / qsun for p, *_ in keep])

    # Latitude proxy. Ignoring the B0 angle (~ ±7°) gives error well below the
    # spread of sunspot latitudes — fine for "high lat vs low lat" stats.
    # y_norm = (centroid_y - disk_centre_y) / disk_radius ∈ [-1, 1]
    # heliographic_lat ≈ asin(y_norm) (in radians); convert to degrees.
    y_norm = np.array([dy / fit.r for _, _, dy, _ in keep])
    y_norm = np.clip(y_norm, -1.0, 1.0)
    # NB: image y grows downward; flip sign so "north" is positive.
    lats_deg = -np.degrees(np.arcsin(y_norm))

    n_north = int((lats_deg > 0).sum())
    n_south = int((lats_deg < 0).sum())
    ns_asym = (n_north - n_south) / max(n_north + n_south, 1)

    disk_area = np.pi * fit.r ** 2
    return {
        **base,
        "n_spots":         int(len(keep)),
        "total_area_frac": float(areas.sum() / disk_area),
        "mean_area":       float(areas.mean()),
        "max_area":        float(areas.max()),
        "mean_ecc":        float(eccs.mean()),
        "mean_depth":      float(depths.mean()),
        "n_large":         int((areas > 50).sum()),
        "lat_spread":      float(y_norm.std()),
        "mean_abs_lat":    float(np.mean(np.abs(lats_deg))),
        "signed_mean_lat": float(lats_deg.mean()),
        "ns_asymmetry":    float(ns_asym),
    }


def build_per_image() -> pd.DataFrame:
    df = pd.read_csv(CACHE / "manifest.csv")
    df = df[df["ok"]].reset_index(drop=True)
    out = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="per-image"):
        try:
            im = np.array(Image.open(row["path"]).convert("L"))
        except Exception:
            continue
        ok, _ = assess_quality(im)
        if not ok:
            continue
        feats = extract_features_lat(im)
        if feats.get("disk_ok", 0) != 1:
            continue
        d = date.fromisoformat(row["date"])
        cyc, ph, days = cycle_phase(d)
        feats.update({
            "date": row["date"], "cycle": cyc,
            "phase": ph, "dist_to_max": dist_to_max(d),
            "days_since_min": days, "rot": carrington_bin(d),
        })
        out.append(feats)
    F = pd.DataFrame(out).fillna(0)
    F.to_csv(PER_IMG_CSV, index=False)
    print(f"  wrote {PER_IMG_CSV} ({len(F)} rows)")
    return F


# ---------------------------------------------------------------------------
# Per-rotation aggregation
# ---------------------------------------------------------------------------
def _slope(y: np.ndarray, x: np.ndarray) -> float:
    """Least-squares slope of y vs x. 0 if degenerate."""
    if len(y) < 2 or np.allclose(x.std(), 0):
        return 0.0
    return float(np.polyfit(x, y, 1)[0])


def aggregate_rotations(min_per_rot: int = 2) -> pd.DataFrame:
    F = pd.read_csv(PER_IMG_CSV)
    F["date"] = pd.to_datetime(F["date"])
    rows = []
    for rot, g in F.groupby("rot"):
        if len(g) < min_per_rot:
            continue
        g = g.sort_values("date")
        # day position within the rotation (0..~27)
        x = (g["date"] - g["date"].min()).dt.days.to_numpy().astype(float)
        rec = {
            "rot": int(rot),
            "n_imgs": len(g),
            "date_mid": g["date"].iloc[len(g) // 2].date().isoformat(),
            "phase": float(g["phase"].mean()),
            "dist_to_max": float(g["dist_to_max"].mean()),
            "cycle": g["cycle"].iloc[0],
        }
        for col in PER_IMG_FEATS:
            y = g[col].to_numpy().astype(float)
            rec[f"{col}_mean"] = float(y.mean())
            rec[f"{col}_std"] = float(y.std())
            rec[f"{col}_slope"] = _slope(y, x)
        rows.append(rec)
    R = pd.DataFrame(rows).sort_values("rot").reset_index(drop=True)
    R.to_csv(PER_ROT_CSV, index=False)
    print(f"  wrote {PER_ROT_CSV} ({len(R)} rotations, "
          f"mean {R['n_imgs'].mean():.1f} images/rotation)")
    return R


def aggregate_windows(window: int = 3) -> pd.DataFrame:
    """Roll a multi-rotation window across the per-rotation table.
    For each window we compute mean and slope of every rotation-level feature,
    so the slope is now over ~3 rotations (~80 days) rather than ~27 days."""
    R = pd.read_csv(PER_ROT_CSV).sort_values("rot").reset_index(drop=True)
    rot_cols = [c for c in R.columns
                if c.endswith("_mean") or c.endswith("_std") or c.endswith("_slope")]
    rows = []
    for i in range(len(R) - window + 1):
        w = R.iloc[i:i + window]
        # window must be contiguous Carrington rotations
        if (w["rot"].diff().dropna() != 1).any():
            continue
        x = w["rot"].to_numpy(float)
        mid = window // 2
        rec = {
            "rot_center":  int(w["rot"].iloc[mid]),
            "date_mid":    w["date_mid"].iloc[mid],
            "n_rots":      int(window),
            "phase":       float(w["phase"].iloc[mid]),
            "dist_to_max": float(w["dist_to_max"].iloc[mid]),
            "cycle":       w["cycle"].iloc[mid],
        }
        for c in rot_cols:
            y = w[c].to_numpy(float)
            rec[f"w_{c}_mean"]  = float(y.mean())
            rec[f"w_{c}_slope"] = _slope(y, x)
        rows.append(rec)
    W = pd.DataFrame(rows)
    W.to_csv(PER_WIN_CSV, index=False)
    print(f"  wrote {PER_WIN_CSV} ({len(W)} windows of {window} rotations, "
          f"≈ {window * CR_DAYS:.0f}-day span)")
    return W


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(target: str, source: str = "rot") -> dict:
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.preprocessing import StandardScaler

    csv_path = PER_ROT_CSV if source == "rot" else PER_WIN_CSV
    R = pd.read_csv(csv_path)
    if source == "rot":
        feat_cols = [c for c in R.columns
                     if c.endswith("_mean") or c.endswith("_std") or c.endswith("_slope")]
    else:
        feat_cols = [c for c in R.columns if c.startswith("w_")]
    X = R[feat_cols].to_numpy(dtype=float)
    y = R[target].to_numpy(dtype=float)

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge(α=1)": Ridge(alpha=1.0),
        "RandomForest(200)": RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1),
    }
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    results = {}
    preds_all = {}
    for name, base in models.items():
        maes, r2s, day_errs = [], [], []
        pred = np.zeros_like(y)
        for tr, te in kf.split(X):
            sc = StandardScaler().fit(X[tr])
            m = base.__class__(**base.get_params())
            m.fit(sc.transform(X[tr]), y[tr])
            p = m.predict(sc.transform(X[te]))
            pred[te] = p
            maes.append(mean_absolute_error(y[te], p))
            r2s.append(r2_score(y[te], p))
            day_errs.append(np.mean(np.abs(y[te] - p)) * 4015)
        results[name] = {
            "MAE": float(np.mean(maes)),
            "MAE_sd": float(np.std(maes)),
            "R2": float(np.mean(r2s)),
            "MAE_days": float(np.mean(day_errs)),
            "pred": pred,
        }
    return {"target": target, "source": source, "y": y, "feat_cols": feat_cols,
            "results": results,
            "dates": pd.to_datetime(R["date_mid"]).to_numpy()}


def print_table(blocks: list[dict]) -> None:
    for blk in blocks:
        label = "rotations" if blk.get("source", "rot") == "rot" else "windows"
        print(f"\n  source = {blk.get('source','rot')}   target = {blk['target']}   "
              f"(n_{label} = {len(blk['y'])})")
        print("  " + "-" * 70)
        print(f"  {'model':<22} {'MAE':>10} {'R²':>10} {'≈ MAE(days)':>14}")
        for name, r in blk["results"].items():
            print(f"  {name:<22} {r['MAE']:.3f}±{r['MAE_sd']:.3f} "
                  f"{r['R2']:>8.3f} {r['MAE_days']:>12.0f}")


def plot_results(blocks: list[dict], tag: str = "rot") -> None:
    import matplotlib.pyplot as plt
    # pred vs true, one row per target, one column per model
    nrows, ncols = len(blocks), 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    if nrows == 1: axes = axes[None, :]
    for i, blk in enumerate(blocks):
        for j, (name, r) in enumerate(blk["results"].items()):
            ax = axes[i, j]
            ax.scatter(blk["y"], r["pred"], s=12, alpha=0.6)
            ax.plot([0, 1], [0, 1], "k--", lw=0.8)
            ax.set_xlim(0, 1); ax.set_ylim(-0.1, 1.1)
            ax.set_xlabel(f"true {blk['target']}")
            ax.set_ylabel("predicted")
            ax.set_title(f"{name}\nR²={r['R2']:.2f}  MAE={r['MAE']:.3f}")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{tag}_pred_vs_true.png", dpi=110)
    print(f"  wrote {FIG_DIR / (tag + '_pred_vs_true.png')}")

    # trajectory (RF) for both targets
    fig, axes = plt.subplots(len(blocks), 1, figsize=(10, 3.2 * len(blocks)))
    if len(blocks) == 1: axes = [axes]
    for ax, blk in zip(axes, blocks):
        rf = blk["results"]["RandomForest(200)"]
        order = np.argsort(blk["dates"])
        ax.plot(blk["dates"][order], blk["y"][order], lw=1, label=f"true {blk['target']}")
        ax.plot(blk["dates"][order], rf["pred"][order], lw=1, alpha=0.8, label="RF pred")
        ax.set_ylabel(blk["target"]); ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{tag}_trajectory.png", dpi=110)
    print(f"  wrote {FIG_DIR / (tag + '_trajectory.png')}")

    # feature importance for RF on each target
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    fig, axes = plt.subplots(1, len(blocks), figsize=(7 * len(blocks), 6))
    if len(blocks) == 1: axes = [axes]
    for ax, blk in zip(axes, blocks):
        src_csv = PER_ROT_CSV if blk.get("source", "rot") == "rot" else PER_WIN_CSV
        R = pd.read_csv(src_csv)
        X = R[blk["feat_cols"]].to_numpy(dtype=float)
        y = R[blk["target"]].to_numpy(dtype=float)
        rf = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
        rf.fit(StandardScaler().fit_transform(X), y)
        imp = pd.Series(rf.feature_importances_, index=blk["feat_cols"]).sort_values()
        imp.tail(15).plot.barh(ax=ax)
        ax.set_title(f"top RF features  (target = {blk['target']})")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{tag}_feat_importance.png", dpi=110)
    print(f"  wrote {FIG_DIR / (tag + '_feat_importance.png')}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fetch", "feats", "agg", "windows", "train", "all"])
    p.add_argument("--start", default="1999-01-01")
    p.add_argument("--end",   default="2010-12-31")
    p.add_argument("--step",  type=int, default=7, help="sampling step in days (~4/rot)")
    p.add_argument("--max",   type=int, default=700)
    p.add_argument("--min-per-rot", type=int, default=2,
                   help="drop rotations with fewer than this many usable images")
    p.add_argument("--window", type=int, default=3,
                   help="rolling window size (in rotations) for cross-rotation features")
    p.add_argument("--source", choices=["rot", "win", "both"], default="both",
                   help="train on per-rotation, per-window, or both")
    args = p.parse_args()

    if args.stage in ("fetch", "all"):
        print("→ fetch (reuses v1 image cache when dates overlap)")
        download_one_per_day(date.fromisoformat(args.start),
                             date.fromisoformat(args.end),
                             step_days=args.step, max_images=args.max)
    if args.stage in ("feats", "all"):
        print("→ per-image features (with latitudes)")
        build_per_image()
    if args.stage in ("agg", "all"):
        print("→ aggregate by Carrington rotation")
        aggregate_rotations(min_per_rot=args.min_per_rot)
    if args.stage in ("windows", "all"):
        print(f"→ rolling {args.window}-rotation windows")
        aggregate_windows(window=args.window)
    if args.stage in ("train", "all"):
        sources = ["rot", "win"] if args.source == "both" else [args.source]
        all_blocks = []
        for src in sources:
            print(f"\n→ train source={src}: phase  AND  dist_to_max")
            blocks = [train("phase", src), train("dist_to_max", src)]
            print_table(blocks)
            plot_results(blocks, tag=src)
            all_blocks.extend(blocks)


if __name__ == "__main__":
    main()
