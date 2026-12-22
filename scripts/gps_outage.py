"""GPS-outage experiment: how fast does dead reckoning drift once GPS drops out?

The main pipeline is GPS-aided throughout: the forward speed blends GPS speed in
below 0.1 Hz and the Kalman heading takes GPS course as a measurement. This
script removes GPS for a window and measures what the IMU alone does.

For each outage start (a GPS fix where the car is moving, every START_SPACING_S
seconds from WARMUP_S on), up to the start everything is GPS-aided; from there on:

  speed    starts from the GPS speed over the last fix interval before the outage
           (the average speed, i.e. the speed at that interval's midpoint
           if the acceleration is constant),
           carried to the outage start and on through the outage by integrating
           the bias-corrected forward acceleration -acc_x (the IMU faces the rear
           of the car); negative speed is clamped to zero. No GPS data from inside
           the window is used (the pipeline's vel_fused would: it is zero-phase)
  heading  a forward pass of yaw.py's Kalman filter with every GPS-course
           measurement after the outage start removed (gyro + magnetometer);
           the magnetometer-to-GPS-course offset is estimated from the fixes
           before the outage start only
  position starts at the GPS fix at the outage start and integrates speed along
           heading; its error is measured against the GPS fix that arrives L
           seconds later (so the error at the start is zero by construction)

Four variants separate the two sources of drift:

  imu_both      IMU speed + IMU heading (a real outage)
  imu_speed     IMU speed + GPS-aided heading (yaw_kalman from yaw.csv)
  imu_heading   GPS-aided speed (vel_fused from velocity.csv) + IMU heading
  aided         GPS-aided speed + GPS-aided heading (reference: integration
                error of the aided streams alone)

Not strictly causal: yaw.py's Kalman noise settings were chosen partly by looking
at this drive's whole-trajectory error (the idle_car biases and the magnetometer
calibration come from separate recordings). The aided streams in three of the
variants are the pipeline's, which are zero-phase (speed) or use the whole-drive
magnetometer offset (heading); they stand for "GPS available".
Windows overlap (every START_SPACING_S s, up to 120 s long) and all come from one
drive, so the percentiles are not from independent trials.

Inputs:  build/<dataset>/{imu,gps,yaw,velocity}.csv + config/calibration.json
Outputs: build/<dataset>/gps_outage.csv   per-outage end errors
         build/<dataset>/gps_outage.png   error growth vs outage length
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import integrate

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yaw import calibrate_mag, yaw_from_mag, gps_course_yaw_convention, yaw_kalman_rts  # noqa: E402
from velocity import gps_speed_pythagorean_utm  # noqa: E402

BUILD_DIR = Path("build")
CALIBRATION_JSON = Path("config") / "calibration.json"

OUTAGE_LENGTHS_S = (10, 30, 60, 120)
WARMUP_S = 120.0          # first outage start; leaves fixes to estimate the magnetometer offset
START_SPACING_S = 10.0    # minimum spacing between outage starts
MIN_START_SPEED_M_S = 3.0  # "moving": GPS speed at the start fix (also where GPS course is valid)

VARIANTS = {
    "imu_both": "IMU speed + IMU heading",
    "imu_speed": "IMU speed + GPS-aided heading",
    "imu_heading": "GPS-aided speed + IMU heading",
    "aided": "GPS-aided speed + heading (reference)",
}
COLORS = {"imu_both": "#257de0", "imu_speed": "#f47230", "imu_heading": "#00b894", "aided": "#f2a600"}
LINESTYLES = {"imu_both": "-", "imu_speed": "--", "imu_heading": "-", "aided": ":"}  # imu_speed overlaps imu_both


def circular_mean(x):
    return float(np.angle(np.mean(np.exp(1j * x))))


def integrate_path(t, speed, heading):
    """Integrate speed along heading (CW-positive yaw, as in trajectory.py) from (0, 0)."""
    xe = integrate.cumulative_trapezoid(speed * np.cos(heading), t, initial=0.0)
    xn = integrate.cumulative_trapezoid(-speed * np.sin(heading), t, initial=0.0)
    return xe, xn


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset")
    parser.add_argument("--build", type=Path, default=BUILD_DIR)
    parser.add_argument("--calibration", type=Path, default=CALIBRATION_JSON)
    args = parser.parse_args()

    out_dir = args.build / args.dataset
    imu = pd.read_csv(out_dir / "imu.csv")
    gps = pd.read_csv(out_dir / "gps.csv")
    yaw_df = pd.read_csv(out_dir / "yaw.csv")
    vel_df = pd.read_csv(out_dir / "velocity.csv")
    with open(args.calibration) as f:
        cal = json.load(f)

    # One clock, zeroed at the first IMU sample (as in the pipeline).
    t0 = imu["t"].iloc[0]
    t = imu["t"].to_numpy() - t0
    t_gps = gps["t"].to_numpy() - t0
    ue = gps["utm_easting"].to_numpy()
    un = gps["utm_northing"].to_numpy()
    acc_x = imu["acc_x"].to_numpy()
    gz = imu["gyro_z"].to_numpy()

    acc_x_bias = float(cal["accelerometer"]["at_rest_m_s2"][0])
    gyro_bias_z = float(cal["gyroscope"]["bias_rad_s"][2])
    yaw_mag = yaw_from_mag(calibrate_mag(imu["mag_x"].to_numpy(), imu["mag_y"].to_numpy(),
                                         np.array(cal["magnetometer"]["hard_iron_offset_tesla_xy"]),
                                         np.array(cal["magnetometer"]["soft_iron_matrix_2d"])))
    gps_course = gps_course_yaw_convention(ue, un, t_gps, min_speed_m_s=MIN_START_SPEED_M_S)
    v_gps = gps_speed_pythagorean_utm(ue, un, t_gps)
    # Integrated forward acceleration; only its differences are used (IMU speed changes).
    dv_imu = integrate.cumulative_trapezoid(-(acc_x - acc_x_bias), t, initial=0)

    # GPS-aided streams from the pipeline, for the variants that keep GPS.
    vel_aided = vel_df["vel_fused"].to_numpy()
    yaw_aided = yaw_df["yaw_kalman"].to_numpy()

    # Outage starts: moving fixes from WARMUP_S on, at least START_SPACING_S apart,
    # with room for the longest outage.
    max_len = max(OUTAGE_LENGTHS_S)
    starts, last = [], -np.inf
    for k in range(1, len(t_gps) - max_len):
        if t_gps[k] >= WARMUP_S and v_gps[k] > MIN_START_SPEED_M_S and t_gps[k] - last >= START_SPACING_S:
            starts.append(k)
            last = t_gps[k]
    if not starts:
        raise SystemExit(f"error: no outage starts in '{args.dataset}' (needs a moving GPS fix at least "
                         f"{WARMUP_S:.0f} s in, with {max_len} s of data after it)")

    lead = np.arange(1, max_len + 1)  # fixes after the start, i.e. outage length in s at 1 Hz
    speed_start = np.zeros(len(starts))
    growth = {name: np.zeros((len(starts), max_len)) for name in VARIANTS}
    rows = []
    for row, k in enumerate(starts):
        t_s = t_gps[k]
        t_end = t_gps[k + max_len]
        # IMU samples from the outage start to the end of the longest outage.
        i0 = int(np.searchsorted(t, t_s, side="left"))
        i1 = int(np.searchsorted(t, t_end, side="right"))
        seg_t = np.concatenate([[t_s], t[i0:i1 + 1]])

        # Unaided heading: forward Kalman over the drive up to the end of the window,
        # with GPS course removed after the start and the offset from earlier fixes only.
        course = gps_course.copy()
        course[t_gps > t_s] = np.nan
        before = np.isfinite(course)
        offset = circular_mean(course[before] - np.interp(t_gps[before], t, yaw_mag))
        yaw_kf, _, _ = yaw_kalman_rts(t[:i1 + 1], gz[:i1 + 1], gyro_bias_z,
                                      yaw_mag[:i1 + 1] + offset, t_gps, course)
        heading_imu = np.interp(seg_t, t[:i1 + 1], yaw_kf)

        # Unaided speed: GPS speed over the last fix interval, which is the speed at the
        # interval's midpoint, plus the IMU's speed change since that midpoint.
        t_mid = 0.5 * (t_gps[k - 1] + t_gps[k])
        speed_imu = np.maximum(v_gps[k] + np.interp(seg_t, t, dv_imu) - np.interp(t_mid, t, dv_imu), 0.0)
        speed_start[row] = speed_imu[0]

        speed_aided = np.interp(seg_t, t, vel_aided)
        heading_aided = np.interp(seg_t, t, yaw_aided)
        combos = {
            "imu_both": (speed_imu, heading_imu),
            "imu_speed": (speed_imu, heading_aided),
            "imu_heading": (speed_aided, heading_imu),
            "aided": (speed_aided, heading_aided),
        }
        t_fix = t_gps[k + lead]
        truth_e = ue[k + lead] - ue[k]
        truth_n = un[k + lead] - un[k]
        for name, (speed, heading) in combos.items():
            xe, xn = integrate_path(seg_t, speed, heading)
            err = np.hypot(np.interp(t_fix, seg_t, xe) - truth_e, np.interp(t_fix, seg_t, xn) - truth_n)
            growth[name][row] = err
        rows.append({"t_start_s": t_s, "gps_speed_at_start_m_s": v_gps[k], "mag_offset_deg": np.degrees(offset),
                     **{f"{name}_err_{L}s_m": growth[name][row, L - 1]
                        for name in VARIANTS for L in OUTAGE_LENGTHS_S}})

    pd.DataFrame(rows).to_csv(out_dir / "gps_outage.csv", index=False)

    width = 78
    print("=" * width)
    print(f"GPS-OUTAGE experiment on '{args.dataset}'")
    print("=" * width)
    print(f"  {len(starts)} outage starts: GPS speed > {MIN_START_SPEED_M_S:.0f} m/s, from t = {WARMUP_S:.0f} s, "
          f"at least {START_SPACING_S:.0f} s apart")
    offsets = np.array([r["mag_offset_deg"] for r in rows])
    print(f"  pre-outage magnetometer offset: {offsets.min():+.1f} to {offsets.max():+.1f} deg "
          f"(median {np.median(offsets):+.1f})")
    print(f"  IMU starting speed - vel_fused at the start: median |diff| "
          f"{np.median(np.abs(speed_start - np.interp(t_gps[starts], t, vel_aided))):.2f} m/s")
    print()
    print("  position error at outage end (m), median / 95th percentile over the starts:")
    header = "".join(f"{f'{L} s':>16}" for L in OUTAGE_LENGTHS_S)
    print(f"    {'variant':<40}{header}")
    for name, label in VARIANTS.items():
        cells = "".join(f"{np.median(growth[name][:, L - 1]):>8.1f} /{np.percentile(growth[name][:, L - 1], 95):>6.1f}"
                        for L in OUTAGE_LENGTHS_S)
        print(f"    {label:<40}{cells}")
    print()
    print(f"  per-outage errors: {out_dir}/gps_outage.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, (stat, func) in zip(axes, (("median", np.median),
                                       ("95th percentile", lambda a, axis: np.percentile(a, 95, axis=axis)))):
        for name, label in VARIANTS.items():
            curve = func(growth[name], axis=0)
            ax.plot(lead, curve, color=COLORS[name], linestyle=LINESTYLES[name], linewidth=2, label=label)
            marks = np.array(OUTAGE_LENGTHS_S)
            ax.plot(marks, curve[marks - 1], "o", color=COLORS[name], markersize=8,
                    markeredgecolor="white", markeredgewidth=2)
        ax.set_title(f"{stat} over {len(starts)} outages")
        ax.set_xlabel("time since GPS was lost (s)")
        ax.set_ylabel("position error vs GPS (m)")
        ax.set_xticks([0, *OUTAGE_LENGTHS_S])
        ax.set_xlim(0, max_len + 2)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle(f"{args.dataset}: dead-reckoning error after a simulated GPS outage")
    plt.tight_layout()
    fig.savefig(out_dir / "gps_outage.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  plot:              {out_dir}/gps_outage.png")


if __name__ == "__main__":
    main()
