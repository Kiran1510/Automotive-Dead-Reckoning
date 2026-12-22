# Automotive Dead Reckoning

[![CI](https://github.com/Kiran1510/Automotive-Dead-Reckoning/actions/workflows/ci.yml/badge.svg)](https://github.com/Kiran1510/Automotive-Dead-Reckoning/actions/workflows/ci.yml)

2-D position estimation for a vehicle using a VectorNav VN-100 IMU (40 Hz) and a BU-353N GPS (1 Hz). Originally a Northeastern University EECE 5554 lab; the pipeline has since been rewritten end-to-end with a bag→CSV converter, principled bias estimation from stationary recordings, a Kalman filter that uses GPS course as a yaw observation, and CI that runs the chain from bag conversion to trajectory on every push and re-checks the headline number on the full drive.

A 41-minute Boston drive ends with the dead-reckoned trajectory within **39.1 m mean / 75.3 m max** of GPS ground truth (Kalman heading, the default). Both the forward speed and the Kalman heading are GPS-aided, so this measures the aided pipeline, not free inertial navigation. The legacy `fused` heading (complementary filter: low-passed magnetometer + high-passed gyro) gives 108.2 m mean on the same drive. Without GPS the position drifts quickly, almost entirely through the accelerometer-only speed: in simulated outages the median error is 27.9 m after 30 s and 216.2 m after 120 s ([GPS outages](#gps-outages-what-the-imu-does-on-its-own)).

![Dead-reckoned trajectory (blue) vs GPS UTM ground truth (red) on the 41-minute Boston drive](build/driving_data/trajectory_imu_vs_gps.png)

🗺️ **[See it on a real map: interactive Google My Maps view of this drive](https://www.google.com/maps/d/u/0/viewer?mid=1FudtXW8NFN7n-mvAs4K1Nh8OhTILkUw)**

---

## Quickstart

If you already have the four `.mcap` bags in `data/` and Python 3.10+, **five commands gets you the final plot**:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
for d in data/*/; do .venv/bin/python scripts/bag_to_csv.py "$d"; done
.venv/bin/python scripts/calibration.py
.venv/bin/python scripts/yaw.py driving_data && \
  .venv/bin/python scripts/velocity.py driving_data && \
  .venv/bin/python scripts/trajectory.py driving_data
```

Then open `build/driving_data/trajectory_imu_vs_gps.png`. Done.

No bags? The results table can be reproduced from the CSVs committed in `driving_data/`; see [Without the bags](#without-the-bags-reproduce-the-results-table).

---

## Prerequisites

- **Python 3.10 or newer**. Tested on 3.10, 3.12, 3.13 and 3.14 with the current releases of the packages in `requirements.txt` (every script runs with no warnings and gives identical results); 3.10 is past its end of life, so prefer 3.12 or newer
- ~230 MB of disk space for the venv (measured with Python 3.13 on macOS), ~70 MB for the raw bags (largest is `driving_data` at 64 MB), ~80 MB for the generated CSVs and plots (a full `driving_data` run writes 78 MiB, 70 MiB of it CSV; the other three recordings are much shorter)
- **A working `python3 -m venv`** (some Linux distros ship without it — install `python3-venv` if `venv` fails)
- **No ROS install required** — the bag converter uses [`rosbags`](https://pypi.org/project/rosbags/), which reads `.mcap` directly and registers the custom message types embedded in the bag itself

You will need the four data bags (see *Getting the data* below) to run the whole pipeline, including calibration. They are not in the repo; the driving results can be reproduced without them from committed CSVs.

---

## Setup (one-time)

```bash
# 1. Clone the repo
git clone https://github.com/Kiran1510/Automotive-Dead-Reckoning.git
cd Automotive-Dead-Reckoning

# 2. Create a virtual environment (using the in-repo .venv keeps it isolated)
python3 -m venv .venv

# 3. Install dependencies (numpy, pandas, scipy, matplotlib, rosbags; folium, utm, staticmap for the map overlay)
.venv/bin/pip install -r requirements.txt

# 4. Verify the install works
.venv/bin/python -c "import rosbags, numpy, pandas, scipy, matplotlib; print('OK')"
```

The `.venv/` directory is gitignored — it lives only on your machine.

---

## Getting the data

The four ROS2 `.mcap` bags are **not in the repo** (they're large and binary; `data/` is gitignored). Place them under `data/`, one subdirectory per recording, each containing the `.mcap` plus the standard ROS2 `metadata.yaml`:

```
data/
├── circle_data/
│   ├── circle_data_0.mcap
│   └── metadata.yaml
├── driving_data/
│   ├── driving_data_0.mcap
│   └── metadata.yaml
├── engine_on/
│   ├── engine_on_0.mcap
│   └── metadata.yaml
└── idle_car/
    ├── idle_car_0.mcap
    └── metadata.yaml
```

Each recording captures different conditions; the pipeline needs all four:

| Bag | Duration | Vehicle state | Used for |
|---|---|---|---|
| `circle_data` | ~65 s | Driving in tight circles, engine on | Hard/soft-iron magnetometer calibration via ellipse fit |
| `idle_car` | ~17 s | Parked, engine off | Gyro & accelerometer bias (noise floor) |
| `engine_on` | ~37 s | Parked, engine running | Same as idle_car, but with engine vibration. Used to characterize engine-induced magnetic offset and to inform Kalman noise tuning |
| `driving_data` | ~41 min | Full Boston driving run | The main analysis target. Produces the final trajectory plot |

If your file names differ, you can either rename to match the table above or point the scripts at custom directories: the analysis scripts accept `--build <dir>`, and `bag_to_csv.py` takes an explicit bag path plus `--out <dir>`. `calibration.py` expects the four dataset directory names above.

If you only want to see the pipeline run without obtaining the full bags, **CI does this on every push** against a 5-second fixture bag committed at `tests/fixtures/driving_tiny/` — see the workflow log at the badge link above.

### Without the bags: reproduce the results table

The bags are not in the repo, but the original lab's CSV export of the drive is: `driving_data/driving_data_0_imu.csv` (gyro, accelerometer, magnetometer), `driving_data/imu_heading_data.csv` (the VN-100 quaternion for the same samples) and `driving_data/driving_data_0_gps.csv`. `scripts/legacy_csv_to_build.py` rebuilds `build/driving_data/{imu,gps}.csv` from them in the converter's schema, after which the analysis stages run on the full 41-minute drive:

```bash
.venv/bin/python scripts/legacy_csv_to_build.py
.venv/bin/python scripts/yaw.py driving_data
.venv/bin/python scripts/velocity.py driving_data
for s in fused quat gps rts kalman; do   # kalman last: its plot and trajectory.csv are the ones kept
  .venv/bin/python scripts/trajectory.py driving_data --yaw-source "$s"
done
```

The numbers in the [yaw source table](#yaw-source-comparison-the-most-interesting-result) come from these commands. `calibration.py` cannot be re-run this way: it needs the `circle_data`, `idle_car` and `engine_on` bags, which are not committed, so the analysis stages read the committed `config/calibration.json` (its output on the original bags).

---

## The pipeline at a glance

```
data/<dataset>/*.mcap                              raw ROS2 bag (drop new datasets here)
        │
        ▼   scripts/bag_to_csv.py
build/<dataset>/{imu.csv, gps.csv}                 flat CSVs (quaternion preserved)
        │
        ▼   scripts/calibration.py
config/calibration.json                            hard/soft iron, biases, mount tilt, noise floors
        │
        ▼   scripts/yaw.py <dataset>
build/<dataset>/yaw.csv  +  five yaw plots
        │
        ▼   scripts/velocity.py <dataset>
build/<dataset>/velocity.csv  +  3-panel plot  +  GPS-distance comparison
        │
        ▼   scripts/dead_reckon.py <dataset>
build/<dataset>/dead_reckoning_comparison.png      ωẊ vs lateral-acc consistency check
        │
        ▼   scripts/trajectory.py <dataset>
build/<dataset>/trajectory_imu_vs_gps.png          final 2D dead-reckoned path vs GPS
```

Each stage emits artifacts to `build/<dataset>/` (calibration writes `config/calibration.json`), and every stage after the converter prints a `new-vs-old` numeric comparison so any refactor is held to a "match or exceed" standard. Generated CSV and JSON files in `build/` are gitignored; the PNG plots and the map exports (HTML/KML) are checked in so they're browsable on GitHub.

---

## Running the pipeline

### Full run (driving_data, default settings)

```bash
# 1. Convert every bag in data/ to CSV (idempotent; safe to re-run)
for d in data/*/; do .venv/bin/python scripts/bag_to_csv.py "$d"; done

# 2. Produce calibration constants from circle_data + idle_car + engine_on
.venv/bin/python scripts/calibration.py

# 3. Heading estimation (writes build/driving_data/yaw.csv + 5 plots)
.venv/bin/python scripts/yaw.py driving_data

# 4. Forward velocity (writes velocity.csv + 3-panel plot + comparative GPS study)
.venv/bin/python scripts/velocity.py driving_data

# 5. Rigid-body consistency check (writes dead_reckoning_comparison.png)
.venv/bin/python scripts/dead_reckon.py driving_data

# 6. Final 2-D trajectory vs GPS truth (writes trajectory.csv + trajectory plot)
.venv/bin/python scripts/trajectory.py driving_data
```

To re-run for a different dataset (say `engine_on`), repeat steps 3–6 with that name. The calibration is dataset-agnostic — you only need to run step 2 once.

### Useful optional flags

| Stage | Flag | Effect |
|---|---|---|
| `velocity.py` | `--gps-method utm` (default) | Pythagorean on UTM easting/northing |
| `velocity.py` | `--gps-method haversine` | Great-circle distance from lat/lon |
| `velocity.py` | `--gps-method pythagorean` | Equirectangular flat-Earth on lat/lon |
| `trajectory.py` | `--yaw-source kalman` (default) | Kalman with mag + GPS observations |
| `trajectory.py` | `--yaw-source fused` | Legacy LPF(mag) + HPF(gyro) |
| `trajectory.py` | `--yaw-source quat` | VN-100 onboard quaternion |
| `trajectory.py` | `--yaw-source gps` | Complementary GPS-course + gyro |
| `trajectory.py` | `--yaw-source rts` | Kalman + RTS backward smoother |

All three GPS methods are computed *every run* regardless of `--gps-method`; the flag only picks which one feeds the complementary velocity filter. The comparison CSV (`gps_distance_methods.csv`) is always written.

### Verifying a tuning change

After modifying any Kalman noise parameters or filter logic, run the verification tool:

```bash
.venv/bin/python scripts/verify_filter.py idle_car
.venv/bin/python scripts/verify_filter.py engine_on
```

On stationary bags, true yaw is constant, so each filter's output std measures its residual uncertainty. Smaller is better. Use this to confirm a change didn't regress, *before* checking the much-slower trajectory accuracy on `driving_data`.

---

## Scripts reference

Every script except `inspect_bag.py` (which takes only an optional bag path) supports `--help`. Quick summary:

| Script | One-line purpose | Reads | Writes |
|---|---|---|---|
| `scripts/bag_to_csv.py <bag_dir>` | Convert a single `.mcap` bag to flat CSVs | `data/<bag>/*.mcap` | `build/<bag>/{imu,gps}.csv` |
| `scripts/legacy_csv_to_build.py` | Rebuild the driving_data inputs from the committed legacy CSVs (no bags needed) | `driving_data/{driving_data_0_imu,imu_heading_data,driving_data_0_gps}.csv` | `build/driving_data/{imu,gps}.csv` |
| `scripts/inspect_bag.py <bag_dir>` | Dump the schema of `/imu` and `/gps` messages (debug aid for unfamiliar bags) | `data/<bag>/*.mcap` | stdout |
| `scripts/slice_bag.py <src> <duration_s> <dst>` | Trim a bag down to its leading N seconds (used to make the CI fixture) | source bag | new bag |
| `scripts/calibration.py` | Magnetometer hard/soft iron + gyro/accel bias + tilt analysis + noise floors | `build/{circle_data, idle_car, engine_on, driving_data}/imu.csv` | `config/calibration.json` + `build/circle_data/magnetometer_calibration.png` |
| `scripts/yaw.py <dataset>` | All seven heading streams (mag, gyro, complementary, quat, GPS-course, Kalman, RTS) | `build/<dataset>/{imu,gps}.csv` + `config/calibration.json` | `build/<dataset>/yaw.csv` + 5 PNGs |
| `scripts/velocity.py <dataset>` | Fused forward velocity from GPS + IMU | `build/<dataset>/{imu,gps}.csv` + calibration JSON | `velocity.csv` + 2 PNGs + GPS-method comparison CSV |
| `scripts/dead_reckon.py <dataset>` | ω·V vs ÿ_obs rigid-body sanity check | `build/<dataset>/{imu,velocity}.csv` + calibration JSON | `dead_reckoning_comparison.png` |
| `scripts/trajectory.py <dataset>` | 2-D path integration in UTM frame with alignment to GPS | `build/<dataset>/{yaw,velocity,gps}.csv` | `trajectory.csv` + `trajectory_imu_vs_gps.png` |
| `scripts/gps_outage.py <dataset>` | Simulated GPS outages: unaided speed / heading drift vs outage length | `build/<dataset>/{imu,gps,yaw,velocity}.csv` + calibration JSON | `gps_outage.png` + `gps_outage.csv` |
| `scripts/verify_filter.py <dataset>` | Diagnostic: compares all yaw streams' std on a dataset; flags inconsistencies | `build/<dataset>/{yaw,gps}.csv` (re-runs `yaw.py` first unless `--skip-rerun`) | stdout |
| `scripts/map_trajectory.py <dataset>` | Overlay GPS + IMU dead-reckoned trajectories on real-world map tiles | `build/<dataset>/{gps,trajectory}.csv` | `trajectory_on_map.{html,kml,png}` |

---

## Output interpretation

### `build/driving_data/trajectory_imu_vs_gps.png`

![Trajectory IMU vs GPS](build/driving_data/trajectory_imu_vs_gps.png)

The headline plot. Blue is the dead-reckoned path computed from the fused forward speed (`vel_fused`: GPS speed below 0.1 Hz plus integrated IMU acceleration above it) and the chosen yaw source; red is the GPS UTM ground truth. They should track each other closely; divergence reveals heading drift.

With the default `--yaw-source kalman`, expect **39.1 m mean / 75.3 m max / 46.4 m final** error over the 41-minute drive.

### `build/driving_data/trajectory_on_map.png`

![Trajectory overlaid on OpenStreetMap (Boston)](build/driving_data/trajectory_on_map.png)

Same two trajectories overlaid on real-world map tiles via `scripts/map_trajectory.py`.
Red is the GPS ground truth (Mission Hill / Fenway / Northeastern area for this drive),
blue is the IMU dead-reckoning. The drift becomes interpretable in geographic context —
e.g. when blue cuts through buildings while red follows a street.

**🗺️ [Explore this drive interactively on Google My Maps](https://www.google.com/maps/d/u/0/viewer?mid=1FudtXW8NFN7n-mvAs4K1Nh8OhTILkUw)** — pan, zoom, switch between street / satellite / terrain layers.

The script also writes:
- `trajectory_on_map.html` — interactive Folium map (open in any browser, pan/zoom/click)
- `trajectory_on_map.kml` — load into Google Earth, Google My Maps, or phone GPS apps (this is the file imported into the Google My Maps link above)

### `build/driving_data/yaw_all_sources.png`

![All five yaw sources compared](build/driving_data/yaw_all_sources.png)

Overlay of all five yaw streams. The Kalman/RTS streams (blue and red) track each other tightly and follow GPS course. `yaw_fused` (green) follows the same turns but sits below them, because the magnetometer measures heading from magnetic north through the sensor mount rather than from GPS course (`yaw.py` estimates this offset as 74.8° on this drive). `yaw_quat` (purple) is the VN-100's own answer.

### `build/circle_data/magnetometer_calibration.png`

![Magnetometer calibration](build/circle_data/magnetometer_calibration.png)

Red scatter is the raw magnetometer field while driving in circles (offset, elliptical). Blue scatter is the same data after applying the computed hard- and soft-iron correction; it should overlap the green target circle. A small residual `radius std` (printed by `calibration.py`) means a good fit.

### `build/driving_data/velocity_three_panel.png`

![Velocity fusion](build/driving_data/velocity_three_panel.png)

Top: raw IMU-integrated speed (drifts because acc_x bias residuals integrate over the run) vs GPS speed. Middle: same IMU speed after a high-pass filter at 0.10 Hz — drift removed, short-term structure preserved. Bottom: the complementary fused speed (green) — GPS at low frequency + IMU at high frequency — closely tracks GPS while keeping IMU's sample-rate responsiveness.

### `build/driving_data/dead_reckoning_comparison.png`

![Dead-reckoning consistency check](build/driving_data/dead_reckoning_comparison.png)

ω·V (predicted lateral accel from yaw rate × forward speed) plotted against the measured lateral accel (−acc_y, because the IMU faces the rear of the car). Curves should overlap in shape; a constant offset reveals a residual acc_y bias that the filters didn't fully remove.

### `build/driving_data/gps_distance_methods.png`

![GPS distance method comparison](build/driving_data/gps_distance_methods.png)

Three GPS-derived speed traces overlaid (Haversine, Pythagorean lat/lon, Pythagorean UTM). The lower panel shows pairwise deltas — typically below 0.025 m/s, well under the GPS speed noise. The takeaway is "the choice between these three doesn't matter for accuracy at car-segment scale; pick the one that matches your coordinate frame."

### `build/driving_data/yaw_complementary_filter.png` and `yaw_four_panel.png`

Two complementary views of the legacy `yaw_fused` filter. The two-panel version shows LPF(mag) and HPF(gyro) separately and then their sum (the fused yaw). The four-panel adds the VN-100 onboard quaternion yaw as an independent reference. The magnetometer, fused and quaternion yaw all turn in the same direction as the gyro; their absolute values are referenced to magnetic north, not to GPS course.

---

## Yaw source comparison (the most interesting result)

The complementary filter (`yaw_fused`) measures heading from magnetic north through the sensor mount, so it differs from GPS course by a roughly constant offset (74.8° on this drive, estimated by `yaw.py`) that also varies along the drive; the trajectory alignment has to absorb the offset. The Kalman and RTS streams use GPS course as an observation (with the magnetometer shifted by that offset), so their trajectories need almost no alignment rotation (−1.14° and −1.80°). Anchoring yaw to GPS course makes a measurable difference in trajectory accuracy:

| `--yaw-source` | mean (m) | max (m) | final (m) | Notes |
|---|---|---|---|---|
| **`kalman`** (default) | **39.1** | **75.3** | 46.4 | Forward Kalman with magnetometer + GPS course |
| `fused` | 108.2 | 240.6 | 240.4 | Legacy complementary filter (LPF mag + HPF gyro) |
| `quat` | 556.3 | 1289.0 | 1279.0 | VN-100 onboard sensor fusion |
| `gps` | 191.8 | 358.6 | **31.4** | GPS course / gyro complementary |
| `rts` | 44.1 | 84.2 | 41.7 | Kalman + RTS backward smoother |

`gps` follows GPS course closely while moving, but its alignment rotation comes out at −9.4° (the Kalman and RTS streams need under 2°), and that dominates its error. The drive is a loop whose GPS track ends 12.9 m from where it starts, so the final-error column says little on its own.

The RTS smoother is provably optimal under linear-Gaussian assumptions and *does* outperform the forward Kalman on stationary data (verified with `verify_filter.py idle_car`: yaw_rts std 0.010° vs yaw_kalman 0.10°). On this drive its trajectory error is a little higher than the forward Kalman's (44.1 vs 39.1 m mean); `kalman` remains the default `--yaw-source`.

Don't read much into the `kalman`/`rts` ordering. The alignment rotation is estimated from the first 30 s of motion only, and the error over the whole drive is sensitive to it: rotating the aligned `kalman` path by a further −1° / +1° gives 51.6 / 33.8 m mean error, and the same ±1° moves `rts` to 59.7 / 31.8 m (`trajectory.py` prints this for every run).

---

## GPS outages: what the IMU does on its own

The table above measures the GPS-aided pipeline. `scripts/gps_outage.py` simulates GPS outages to measure the unaided drift. At 94 starts where the car is moving (GPS speed > 3 m/s, from 120 s into the drive, at least 10 s apart), GPS is dropped for up to 120 s:

- **speed** comes only from the accelerometer: the GPS speed over the last fix interval before the outage, then integrated bias-corrected forward acceleration;
- **heading** comes only from a forward pass of the Kalman filter with GPS course removed after the outage start (gyro + magnetometer), with the magnetometer offset estimated from the fixes before the outage.

Position error at the end of the outage against the GPS fix at that time, median / 95th percentile over the 94 outages (m):

| speed + heading | 10 s | 30 s | 60 s | 120 s |
|---|---|---|---|---|
| IMU + IMU (a real outage) | 6.4 / 21.3 | 27.9 / 103.1 | 80.1 / 262.8 | 216.2 / 538.8 |
| IMU + GPS-aided | 6.3 / 21.2 | 27.2 / 100.0 | 81.3 / 261.2 | 212.6 / 540.2 |
| GPS-aided + IMU | 2.2 / 5.4 | 4.2 / 13.7 | 8.1 / 21.0 | 18.5 / 48.6 |
| GPS-aided + GPS-aided (reference) | 1.9 / 4.2 | 3.1 / 7.1 | 4.6 / 10.7 | 7.4 / 15.5 |

![Dead-reckoning error growth after a simulated GPS outage](build/driving_data/gps_outage.png)

The accelerometer-only speed dominates the drift: putting GPS heading back changes almost nothing, while GPS speed with the IMU-only heading stays at 18.5 m median after 120 s (7.4 m with both aided). For scale, a constant forward-acceleration error of 0.03 m/s², which is gravity through 0.18° of pitch or road grade, integrates to ½·0.03·120² = 216 m in 120 s.

Caveats: the windows overlap and all come from one drive, so the percentiles are not independent trials; the Kalman noise settings were chosen partly by looking at this drive's whole-trajectory error; the GPS-aided variants use the pipeline's own speed and heading, which are not causal (zero-phase filtering, whole-drive magnetometer offset); and GPS itself has metre-level error. The script takes about 2 minutes.

---

## Continuous integration

`.github/workflows/ci.yml` runs the pipeline from bag conversion through trajectory on every push and pull request against a committed 5-second fixture bag (`tests/fixtures/driving_tiny/`). It does not run `calibration.py`, `verify_filter.py`, `map_trajectory.py` or `gps_outage.py` (which needs more than the fixture's 5 s). It:

1. Sets up Python 3.12 and installs `requirements.txt`
2. Converts the fixture bag
3. Runs yaw, velocity (both UTM and Haversine variants), dead_reckon, trajectory
4. Asserts every expected output exists with non-zero size
5. Validates the canonical column schemas on `imu.csv` and `gps.csv`

Total runtime ~30 s. The fixture calibration JSON at `tests/fixtures/calibration.json` is pinned so the analysis stages have something deterministic to read against.

A second job, `full-drive`, checks the headline number. It rebuilds the full 41-minute drive from the committed CSVs with `scripts/legacy_csv_to_build.py`, runs yaw, velocity and trajectory (`--yaw-source kalman`) with the committed `config/calibration.json`, and fails if the mean error differs from the value in the README's headline and yaw-source table by more than 0.05 m. These steps take about 15 s on a laptop, plus dependency installation.

---

## Repository structure

```
├── data/                              # raw .mcap bags (gitignored; you put bags here)
│   ├── circle_data/
│   ├── driving_data/
│   ├── engine_on/
│   └── idle_car/
├── build/                             # generated outputs (CSV/JSON gitignored)
│   ├── circle_data/                   # magnetometer_calibration.png + CSVs
│   └── driving_data/                  # yaw / velocity / dead_reckon / trajectory plots + CSVs
├── config/
│   └── calibration.json               # produced by scripts/calibration.py — committed
├── scripts/
│   ├── bag_to_csv.py                  # .mcap → imu.csv + gps.csv
│   ├── legacy_csv_to_build.py         # committed legacy CSVs → imu.csv + gps.csv (no bags)
│   ├── inspect_bag.py                 # dump bag schema
│   ├── slice_bag.py                   # cut leading N seconds of a bag
│   ├── calibration.py                 # produce config/calibration.json
│   ├── yaw.py                         # seven heading streams
│   ├── velocity.py                    # GPS + IMU fused velocity
│   ├── dead_reckon.py                 # ωẊ vs ÿ_obs consistency check
│   ├── trajectory.py                  # final 2-D path + alignment to GPS
│   ├── gps_outage.py                  # simulated GPS outages: unaided drift
│   ├── verify_filter.py               # stationary-data filter regression check
│   └── map_trajectory.py              # GPS + IMU trajectories on map tiles
├── tests/fixtures/                    # CI fixture bag + pinned calibration snapshot
├── .github/workflows/ci.yml           # CI definition
├── circle_data/, driving_data/        # original lab scripts and CSVs, kept for reference
├── report/lab5_report.tex            # LaTeX source of Lab5 Report.pdf (figures come from build/)
├── requirements.txt
├── Lab5 Report.pdf
└── README.md
```

The legacy `circle_data/` and `driving_data/` top-level directories contain the original lab CSVs/scripts; they're kept for reference but are not part of the new pipeline. The same fixes as in `scripts/` (magnetometer yaw sign, accelerometer sign, trajectory alignment, one clock for IMU and GPS) have been applied to the legacy scripts, so they no longer reproduce the original November 2025 report (in the repository history). The revised `Lab5 Report.pdf` describes `scripts/`, not these. Everything new is under `scripts/` and `data/` / `build/`.

---

## Troubleshooting

### `python3 -m venv` complains it can't find `venv` module

On Debian/Ubuntu run `sudo apt-get install python3-venv` (or `python3.12-venv` for a specific version). On macOS with Homebrew Python this works out of the box.

### `ModuleNotFoundError: No module named 'rosbags'`

Activate the venv first, or call its Python explicitly:
```bash
.venv/bin/python scripts/bag_to_csv.py data/driving_data
```
(All examples in this README use the absolute `.venv/bin/python` path so this can't happen.)

### `error: .../data/driving_data does not look like a ROS2 bag (no metadata.yaml)`

The script is looking for the standard ROS2 bag layout. Check that each dataset directory contains both the `.mcap` file *and* `metadata.yaml`. If you only have the `.mcap`, regenerate the metadata with `ros2 bag reindex` (requires a ROS 2 install; checked with Jazzy):

```bash
ros2 bag reindex data/driving_data -s mcap   # writes data/driving_data/metadata.yaml
```

The reindexer only picks up files named `<directory>_<N>.mcap` (here `driving_data_0.mcap`); otherwise it reports "No storage files found for reindexing". Redirecting `ros2 bag info` into `metadata.yaml` does not work: it prints a human-readable summary, not the metadata file.

### Pipeline emits a sensible value at every stage but the final trajectory plot is wildly off

Check that you ran `scripts/calibration.py` first — it writes `config/calibration.json`, which `yaw.py`, `velocity.py`, and `dead_reckon.py` all read (`trajectory.py` uses their outputs). The committed `config/calibration.json` corresponds to the original recordings; if you swap in new bags, recalibrate.

### `bag_to_csv.py` fails with a typestore error

Make sure your `rosbags` version is recent (≥ 0.10): `.venv/bin/pip install -U rosbags`. The converter uses `AnyReader`, which auto-registers the custom message types embedded in the bag — older versions didn't support that.

---

## Methods (summary)

- **Magnetometer calibration**: Fitzgibbon-Pilu-Fisher direct ellipse fit on the `circle_data` recording, giving 2-D hard-iron offset + soft-iron matrix. Quality metric (radius-std after correction) is 5.5% tighter than the old approach (min/max-midpoint hard iron, then a centered ellipse fit for soft iron).
- **Gyro / accelerometer bias**: mean of stationary `idle_car` readings (replaces the old whole-drive mean for the gyro and the old "first 10 s of driving" for the accelerometer — a window we verified was *not* actually stationary on this dataset).
- **Mount-tilt analysis**: cross-checks the gravity vector across three windows (idle_car, engine_on, and the first 10 s of driving, which is not fully stationary). Pitch is stable across recordings → fixed 3-D printed mount; roll spreads with parking-spot camber.
- **Heading fusion**: defaults to a Kalman filter with state `[yaw, gyro_bias]`, magnetometer measurement at every IMU sample (shifted by its constant offset to GPS course, estimated over the drive), GPS course as an additional observation when speed > 3 m/s. All yaw streams use the gyro's CW-positive sign; the magnetometer yaw is `atan2(-my, mx)` in the VN-100's own x-forward, y-right, z-down frame. The sensor is mounted facing the rear of the car, which adds a constant 180° to the magnetometer heading; the offset to GPS course absorbs it.
- **Velocity fusion**: complementary filter, LPF GPS at 0.10 Hz + HPF IMU at 0.10 Hz. Forward acceleration is −acc_x, because the VN-100's x axis points to the rear of the car (`velocity.py` prints a correlation that checks this sign). UTM-based GPS distance by default for consistency with the trajectory frame; Haversine and Pythagorean lat/lon available as alternatives via flag.
- **Trajectory alignment**: IMU and GPS share one clock, zeroed at the first IMU sample. The dead-reckoned path starts at the first GPS fix and is rotated so its direction over the first 30 s of motion matches the GPS path's direction over the same window (both sampled at the GPS fix times, both from a distance-weighted centroid). This is more robust than the original 2-point GPS estimate at low speed, and than comparing against a single initial yaw sample when the car turns while pulling away.

`Lab5 Report.pdf` is the lab report, revised in December 2026 to describe this pipeline, its results and the GPS-outage experiment; it replaces the original November 2025 submission, which is in the repository history. Rebuild it from `report/lab5_report.tex` with [Tectonic](https://tectonic-typesetting.github.io/):

```bash
cd report && tectonic lab5_report.tex && mv lab5_report.pdf "../Lab5 Report.pdf"
```

---

## Author

**Kiran Sairam Bethi Balagangadaran**
MS Robotics, Northeastern University

## License

MIT. See `LICENSE`.

## Acknowledgments

- Dr Kris Dorsey
- Northeastern University EECE 5554 Course Staff
- ROS2 community
- Open-source sensor driver contributors
- Parts of this repository were written and revised with AI coding tools.
