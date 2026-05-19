# Solar cycle phase from SOHO/MDI sunspot images

A small TIPE project that downloads images of the Sun from the SOHO satellite
archive, detects sunspots with classical computer vision, and trains a
regression model to predict where the Sun is in its 11-year activity cycle —
to day precision.

The project went through three iterations. The README walks through them.

---

## 1. What the latest version does

The current pipeline lives in [solar_phase_rot.py](solar_phase_rot.py). At a
high level:

1. **Download.** Pull one image of the Sun per ~7 days from the public SOHO
   MDI continuum archive (`REPROCESSING/Completed/<year>/mdiigr/<yyyymmdd>/`),
   1999 → 2010 (covers solar cycle 23 from start to finish + the beginning of
   cycle 24). Each image is the standard SOHO browse JPEG showing the full
   solar disk on a black background.

2. **Quality filter.** Some MDI frames are partially corrupted — a black band
   across the image, or the disk cropped at one edge. A purely-CV check
   (`assess_quality`) measures the dropout fraction, the circularity (`extent`
   and `solidity`) of the bright region, and the distance of the disk centre
   from the image edges. Frames that fail are silently re-tried from a
   different hour of the same day.

3. **Detect sunspots in each image.** Inside the bright disk, find pixels
   noticeably darker than the median "quiet Sun" (`qsun − 2.5σ`), clean up the
   resulting mask with morphology, and label connected components.

4. **Per-image features (11 numbers per image).**
   - `n_spots`, `total_area_frac`, `mean_area`, `max_area`, `n_large` —
     activity-level counts/sizes
   - `mean_ecc`, `mean_depth` — spot shape and darkness
   - `lat_spread` — std of spot latitudes (in disk-radius units)
   - **`mean_abs_lat`, `signed_mean_lat`, `ns_asymmetry`** — new latitude
     features added to capture Spörer's law (spots are at high latitudes early
     in a cycle, drift toward the equator by the end) and north/south
     asymmetry.

5. **Aggregate per Carrington rotation (~27.27 days).** For each rotation,
   compute the **mean, std and linear slope vs. day-in-rotation** of every
   per-image feature. Drop rotations that have fewer than 2 usable images.

6. **Rolling 3-rotation window (~82 days).** Slide a 3-rotation window across
   the table. For each window compute, for every rotation-level feature, the
   mean and the linear slope vs. rotation index. This is where the model
   first gets a multi-month "derivative" signal — the thing that breaks the
   rising/falling-limb ambiguity (see §4).

7. **Train two regression targets, with 5-fold cross-validation:**
   - `phase`: 0 at solar minimum → 1 at next minimum (the original task — day
     precision lives in `phase * cycle_length`)
   - `dist_to_max`: 0 at solar maximum → 1 at the further-away minimum
     (collapses rising/falling symmetry on purpose — used as a diagnostic)

   Three models: `LinearRegression`, `Ridge(α=1)`, `RandomForest(200)`.
   Standard-scaled features, fixed random seed.

### Running it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# one-shot end-to-end:
.venv/bin/python solar_phase_rot.py all --step 7 --window 3
```

Or stage-by-stage:

```bash
.venv/bin/python solar_phase_rot.py fetch    --step 7 --max 700
.venv/bin/python solar_phase_rot.py feats    # per-image features
.venv/bin/python solar_phase_rot.py agg      # per-rotation aggregation
.venv/bin/python solar_phase_rot.py windows  --window 3
.venv/bin/python solar_phase_rot.py train    --source both
```

Cached data ends up in `cache/`, figures in `figures/`. The script is
resumable — re-running `fetch` reuses already-downloaded images and only
re-downloads frames that fail the quality gate.

---

## 2. Thought process: how we got here

### v0 — single image, predict the day

The first version ([solar_phase_v1.py](solar_phase_v1.py)) was deliberately
simple:

- Download one image every 14 days, 1999–2010 (~300 images).
- Extract 8 sunspot features per image.
- Predict the normalized cycle phase (0–1) directly from that single image
  with Linear / Ridge / RandomForest, 5-fold CV.

The reasoning was: a single MDI frame already encodes "how active is the Sun
right now" through the number, size and darkness of its sunspots. If that
maps reliably to the cycle phase, a simple regressor should find the map.

It mostly didn't. R² peaked at 0.16 (RandomForest), MAE ≈ 774 days. Looking
at the predicted-vs-true scatter made the failure mode obvious: the model
predicts roughly the same value for the *rising* limb and the *falling* limb
of the cycle — they look identical from a single intensity image. A frame
from 2000 (rising toward max) and one from 2003 (falling from max) can have
very similar spot counts/sizes.

### v1 — image-quality gate

While inspecting the cached images we noticed that some frames are
corrupted (cropped disk, black bands, off-centre). These confuse the disk fit
and produce a giant fake "sunspot". v1 added `assess_quality()` to reject
those frames at download time and at feature-extraction time. After cleanup,
v0's RandomForest R² rose from 0.09 to 0.16 — small but free improvement.

### v2 — rotation aggregation + Spörer features

The remaining error was almost entirely the rising/falling ambiguity, plus
short-term noise: a single image only sees the spots that happen to be facing
Earth that day, and a rotation later the Sun has shown a different face.

So [solar_phase_rot.py](solar_phase_rot.py):

- Sample every 7 days, so each Carrington rotation contains ~4 images.
- Aggregate them per rotation (mean / std / slope of each feature) — this
  averages out the "which spots happened to be on the Earth-facing side"
  noise.
- Add three new features at the per-image level — `mean_abs_lat`,
  `signed_mean_lat`, `ns_asymmetry` — chosen because they're the textbook
  things that *should* differ between rising and falling limbs (Spörer's law
  and hemispheric asymmetry).
- Run two regression targets in parallel: the original `phase` and a
  diagnostic `dist_to_max`. If the latter scores far better, the
  rising/falling ambiguity is confirmed to be the dominant error.

That gave a clear answer (see §3) and a clean confirmation of the hypothesis,
but `phase` was still mediocre: a single rotation is only 27 days, so the
slope features over one rotation are basically noise.

### v3 — rolling 3-rotation window

The final piece is the multi-rotation rolling window. On top of the
per-rotation table, slide a window of 3 consecutive rotations (~82 days) and
compute the **mean** and **slope** of every rotation-level feature across the
window. Now the slope features are computed over ~80 days instead of ~27,
which is enough for the rising/falling trend to actually show through the
noise.

---

## 3. Raw results

All numbers below are RandomForest under 5-fold CV (the linear models are
shown in the table for context). `MAE(days)` is `MAE(target) × 4015`, where
4015 ≈ length of solar cycle 23 in days.

### v0 / v1 — single image, target = phase

| model              | MAE(phase) | R²    | ≈ MAE(days) |
|--------------------|-----------:|------:|------------:|
| LinearRegression   | 0.209      | 0.114 | 838 |
| Ridge(α=1)         | 0.209      | 0.115 | 838 |
| RandomForest(100)  | **0.193**  | **0.162** | **774** |

### v2 — per-rotation aggregation, ≈4 images/rotation, 160 rotations

`phase`

| model              | MAE   | R²    | ≈ MAE(days) |
|--------------------|------:|------:|------------:|
| LinearRegression   | 0.218 | −0.017 | 875 |
| Ridge(α=1)         | 0.212 |  0.022 | 853 |
| RandomForest(200)  | **0.173** | **0.204** | **693** |

`dist_to_max` (diagnostic target — collapses rising/falling)

| model              | MAE   | R²    | ≈ MAE(days) |
|--------------------|------:|------:|------------:|
| LinearRegression   | 0.129 | 0.667 | 520 |
| Ridge(α=1)         | 0.127 | 0.674 | 512 |
| RandomForest(200)  | **0.097** | **0.811** | **391** |

### v3 — 3-rotation rolling window (~82 days), 158 windows

`phase`

| model              | MAE   | R²    | ≈ MAE(days) |
|--------------------|------:|------:|------------:|
| LinearRegression   | 0.235 | −0.194 | 942 |
| Ridge(α=1)         | 0.205 |  0.062 | 822 |
| RandomForest(200)  | **0.113** | **0.603** | **455** |

`dist_to_max`

| model              | MAE   | R²    | ≈ MAE(days) |
|--------------------|------:|------:|------------:|
| LinearRegression   | 0.090 | 0.830 | 363 |
| Ridge(α=1)         | 0.087 | 0.832 | 351 |
| RandomForest(200)  | **0.067** | **0.906** | **268** |

### Side-by-side, RandomForest only

| variant                      | phase R² | phase MAE(days) | dist_to_max R² | dist_to_max MAE(days) |
|------------------------------|---------:|----------------:|---------------:|----------------------:|
| v0/v1 single image           | 0.16     | 774             | —              | —                     |
| v2 per-rotation (4 img/rot)  | 0.20     | 693             | 0.81           | 391                   |
| **v3 3-rotation window**     | **0.60** | **455**         | **0.91**       | **268**               |

---

## 4. Analysis of the latest model

Three things stand out.

### 4.1 The rising/falling ambiguity *was* the dominant error in v0/v1.

In v2 the same set of inputs scored R² = 0.20 on `phase` but R² = 0.81 on
`dist_to_max`. The two targets are identical in everything *except* whether
they distinguish "before max" from "after max". So nearly all the v0/v1 error
was the model genuinely not knowing which side of the maximum it was on.

### 4.2 The rolling window almost triples `phase` R² (0.20 → 0.60).

What the window adds is a multi-month derivative. With 4 images per rotation
and 3 rotations, the model sees ~12 datapoints spread across ~82 days and can
compute "is activity rising or falling across this window". The fact that R²
jumps from 0.20 to 0.60 just from adding cross-rotation slope features — with
no new physics in the per-image stage — is consistent with the hypothesis that
*temporal trend* is the missing signal.

The linear models tell the same story in reverse: on `phase`, Linear /
Ridge barely beat the mean predictor in both v2 and v3, while on
`dist_to_max` they reach R² ≈ 0.83. `dist_to_max` is essentially "how active
is the Sun" which is mostly linearly available from `n_spots` and friends.
`phase` is fundamentally a nonlinear function of those same features plus a
derivative — exactly the situation where a RandomForest pulls ahead.

### 4.3 What features the RF actually used

Looking at [figures/win_feat_importance.png](figures/win_feat_importance.png):

- **For `dist_to_max`**: a single feature dominates, `n_large_mean_mean`
  (≈0.78 of total importance) — the average count of *large* sunspots across
  the window. Distance to maximum really is "how many big spots is the Sun
  growing right now".

- **For `phase`**: importance is much more spread out and the top features
  are different. `ns_asymmetry_mean_mean` is on top (≈0.32), followed by
  `mean_depth_mean_mean` (≈0.19), then a mix of `max_area_std_mean`,
  `n_large_mean_mean`, `mean_abs_lat_mean_mean`, and several slope features.
  The new Spörer-law feature (`mean_abs_lat`) does contribute, but the
  surprise is how much weight the N/S asymmetry feature gets — it appears to
  carry real signal about which side of the maximum we're on.

In other words, once we've handed the model some way to break the
rising/falling symmetry, it doesn't lean only on Spörer's law — it
opportunistically uses any feature that happens to differ between the limbs.

### 4.4 Honest limitations

- **R² = 0.60 on `phase`** translates to MAE ≈ 455 days. That's not great in
  absolute terms — about 12% of a cycle length. The trajectory plot
  ([figures/win_trajectory.png](figures/win_trajectory.png)) shows the model
  tracks the broad shape of cycle 23 but consistently smooths it.
- We have ~158 windows of training data covering essentially one full cycle
  (cycle 23) plus the start of cycle 24. 5-fold CV is reasonable but does
  *not* test extrapolation to unseen cycles — the splits randomly mix
  rotations from the same cycle, so the RF can interpolate within the cycle
  it has seen.
- The latitude proxy ignores the B0 angle (the tilt of the Sun's rotation
  axis relative to Earth). That introduces a ±7° seasonal error in latitudes
  which probably dilutes the Spörer-law signal somewhat.
- Quiet-Sun periods (near minima) produce essentially zero spots → most
  features collapse to zero and the model has very little to work with. The
  CV MAE is dominated by these regions.

---

## 5. Recommended next steps

In rough order of how much I'd expect each to move the needle, and how much
work it is.

1. **Bigger window.** Try `--window 5` (≈4-month span). The slope signal
   for `phase` grows roughly linearly with window length until the window
   approaches the cycle's curvature scale. Expected: `phase` R² climbs
   another ~0.1, with very little extra compute.

2. **Cycle-wise cross-validation.** Replace the random 5-fold KFold with a
   GroupKFold where rotations from the same cycle stay together. This is
   the honest test: can the model predict cycle 24 having only seen
   cycle 23? If R² collapses, the current 0.60 was largely
   within-cycle interpolation, and we know what to work on. If it stays
   reasonable, that's a much stronger result than the current number.

3. **Correct the B0 angle.** Each MDI image's FITS header (or an annual
   ephemeris table) gives the solar tilt for that date. Subtracting it
   before computing latitudes turns the noisy `mean_abs_lat` into a much
   cleaner Spörer-law feature. Cheap if you're willing to add `astropy` or
   hard-code a table.

4. **Cycle-23 reference series as a feature.** The model currently rediscovers
   the activity curve from scratch. Letting it see the smoothed sunspot
   number for the previous N rotations (or even just a running mean of
   `n_spots`) would give it an explicit "where are we in the activity
   envelope" feature. Conceptually a small change, big lift expected on
   `phase`.

5. **More cycles.** SOHO/MDI ended in 2011, but SDO/HMI continuum images
   cover 2010 → today and are very similar. Extending the dataset through
   cycle 24 (2008–2019) and cycle 25 (2019–now) gives the model multiple
   cycles to learn from, which is what unlocks true generalization.
   Requires re-doing the loader (HMI archive lives elsewhere) and probably
   a small calibration step because MDI and HMI have different intensity
   scales — but it's the single biggest data improvement available.

6. **A tiny CNN on downsampled disks.** Once everything above is done, a
   small CNN (input 128×128, a few conv layers) trained on the same
   target would tell us whether the hand-crafted feature pipeline is
   leaving signal on the table. With this much data (and especially after
   point 5) it could plausibly outperform the RF; with the current
   dataset size it would likely overfit.

Worth noting: Spörer's law in the feature-importance plot turned out to be
*real but not dominant* — the N/S asymmetry of spot locations is doing more
work than expected. Whether that's a stable physical signal or an artefact of
cycle 23 specifically is the kind of question step (2) would answer.
