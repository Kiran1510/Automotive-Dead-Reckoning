"""2D dead-reckoning trajectory in the NE (easting/northing) frame.

Projects the fused forward velocity onto the heading picked by --yaw-source,
integrates to get (xe, xn), and aligns the IMU trajectory to the GPS UTM
trajectory by matching the initial heading.

Inputs:
  build/<dataset>/yaw.csv       — yaw_<source> (heading; --yaw-source picks the column)
  build/<dataset>/velocity.csv  — vel_fused (forward speed)
  build/<dataset>/gps.csv       — utm_easting, utm_northing (ground truth)

Outputs:
  build/<dataset>/trajectory.csv             — t, xe, xn (aligned dead-reckoned offsets in m
                                               from the first GPS fix; t as in imu.csv)
  build/<dataset>/trajectory_imu_vs_gps.png  — overlay of dead-reckoned vs GPS

The initial-heading alignment compares the GPS and dead-reckoned path directions
over the same FIRST_HEADING_SECONDS leading window of motion (vs the old 2-point
GPS estimate against the initial yaw sample); this is more robust to GPS noise at
low speed and to the car turning while it pulls away. Both sensors share one clock,
zeroed at the first IMU sample; the dead-reckoned path is shifted to pass through
the first GPS fix at that fix's time and is sampled at the GPS fix times for the
comparison.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import integrate

BUILD_DIR = Path("build")
FIRST_HEADING_SECONDS = 30.0  # window over which to estimate GPS heading for alignment
MIN_MOVED_M = 1.0             # ignore samples within this distance (m) of the window's start point


def estimate_initial_gps_heading(utm_e: np.ndarray, utm_n: np.ndarray, t: np.ndarray,
                                 window_s: float, min_dist: float) -> tuple[float, str]:
    """Estimate the initial path heading over the leading window of motion.

    Heading of the distance-weighted centroid of the samples more than min_dist metres
    from the window's start point.

    Falls back to the original 2-point estimate if fewer than 3 samples qualify.
    Returns (heading_rad, method_name).
    """
    mask = (t - t[0]) <= window_s
    e = utm_e[mask] - utm_e[0]
    n = utm_n[mask] - utm_n[0]
    # Reject samples too close to origin (car not yet moving)
    dist = np.sqrt(e ** 2 + n ** 2)
    moving = dist > min_dist
    if moving.sum() >= 3:
        # Line through origin: minimize sum( (n - tan(theta) * e)^2 ) -- use atan2 of mean direction.
        # More robust: weight by distance, take direction of weighted centroid.
        we = float(np.sum(e[moving] * dist[moving]))
        wn = float(np.sum(n[moving] * dist[moving]))
        return float(np.arctan2(wn, we)), f"weighted-centroid over {window_s:.0f}s ({moving.sum()} samples)"
    # Fallback: original 2-point estimate.
    return float(np.arctan2(utm_n[1] - utm_n[0], utm_e[1] - utm_e[0])), "2-point (legacy fallback)"


def rotate2d(x: np.ndarray, y: np.ndarray, theta: float) -> tuple[np.ndarray, np.ndarray]:
    c, s = np.cos(theta), np.sin(theta)
    return x * c - y * s, x * s + y * c


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset")
    parser.add_argument("--build", type=Path, default=BUILD_DIR)
    parser.add_argument("--yaw-source",
                        choices=["fused", "quat", "gps", "kalman", "rts"], default="kalman",
                        help="Heading source from build/<dataset>/yaw.csv: "
                             "'kalman' (default) = forward Kalman filter (mag + GPS), "
                             "mean err 39.1 m on driving_data; "
                             "'fused' = legacy complementary mag/gyro (mean err 108.2 m); "
                             "'quat' = VN-100 onboard quaternion; "
                             "'gps' = complementary GPS-course/gyro; "
                             "'rts' = Kalman + RTS backward smoother (mean err 44.1 m)")
    args = parser.parse_args()

    out_dir = args.build / args.dataset
    yaw = pd.read_csv(out_dir / "yaw.csv")
    vel = pd.read_csv(out_dir / "velocity.csv")
    gps = pd.read_csv(out_dir / "gps.csv")

    # One clock for both sensors, zeroed at the first IMU sample (as in yaw.py and
    # velocity.py). The first GPS fix arrives a fraction of a second after it.
    t0 = vel["t"].iloc[0]
    t_imu = vel["t"].to_numpy() - t0
    vel_fused = vel["vel_fused"].to_numpy()
    utm_e = gps["utm_easting"].to_numpy()
    utm_n = gps["utm_northing"].to_numpy()
    t_gps = gps["t"].to_numpy() - t0

    # Pick heading source from yaw.csv.
    # All sources, including the VN-100's raw onboard yaw_quat, are stored in the
    # same CW-positive convention as yaw_fused, so none needs a sign flip.
    if args.yaw_source == "fused":
        yaw_heading = yaw["yaw_fused"].to_numpy()
    elif args.yaw_source == "quat":
        yaw_heading = yaw["yaw_quat"].to_numpy()
    elif args.yaw_source == "gps":
        yaw_heading = yaw["yaw_gps"].to_numpy()
    elif args.yaw_source == "kalman":
        yaw_heading = yaw["yaw_kalman"].to_numpy()
    elif args.yaw_source == "rts":
        yaw_heading = yaw["yaw_rts"].to_numpy()

    # Project fused velocity onto easting/northing.
    # The yaw signal increases with CW heading change (opposite of math convention),
    # so the north component uses -sin(yaw) instead of +sin(yaw). The old NE_mapping.py
    # used +sin(yaw) which produced a vertically-reflected trajectory; its 2-point
    # initial alignment partially cancelled the reflection by coincidence, making the
    # bug look like alignment noise rather than a sign error.
    ve = vel_fused * np.cos(yaw_heading)
    vn = -vel_fused * np.sin(yaw_heading)
    xe = integrate.cumulative_trapezoid(ve, t_imu, initial=0.0)
    xn = integrate.cumulative_trapezoid(vn, t_imu, initial=0.0)
    # Shared spatial origin: the position at the first GPS fix. The car is already moving
    # then, so shift the dead-reckoned path to pass through (0, 0) at that same time.
    xe = xe - np.interp(t_gps[0], t_imu, xe)
    xn = xn - np.interp(t_gps[0], t_imu, xn)

    # GPS ground truth, zeroed at the first fix.
    gps_e = utm_e - utm_e[0]
    gps_n = utm_n - utm_n[0]

    # -- Alignment: NEW compares the GPS and dead-reckoned path directions over the same
    # leading window of motion; OLD uses the original 2-point GPS estimate against the
    # initial yaw sample. A single yaw sample at t=0 is the parked heading, which can differ
    # a lot from the direction travelled over the window, so NEW measures both paths alike.
    gps_heading_new, method = estimate_initial_gps_heading(utm_e, utm_n, t_gps,
                                                            FIRST_HEADING_SECONDS, MIN_MOVED_M)
    # The dead-reckoned path is sampled at the GPS fix times, so both directions come
    # from the same estimator applied to the same instants.
    imu_heading_new, _ = estimate_initial_gps_heading(np.interp(t_gps, t_imu, xe),
                                                      np.interp(t_gps, t_imu, xn), t_gps,
                                                      FIRST_HEADING_SECONDS, MIN_MOVED_M)
    gps_heading_old = float(np.arctan2(utm_n[1] - utm_n[0], utm_e[1] - utm_e[0]))
    # The GPS headings are math-convention angles (CCW from east), while the dead-reckoned
    # path starts in direction -yaw[0] (see the projection above), so the OLD rotation that
    # takes the path's initial direction onto the GPS heading is gps_heading + yaw[0].
    imu_heading_initial = float(yaw_heading[0])
    rot_new = gps_heading_new - imu_heading_new
    rot_old = gps_heading_old + imu_heading_initial

    xe_new, xn_new = rotate2d(xe, xn, rot_new)
    xe_old, xn_old = rotate2d(xe, xn, rot_old)

    # Interpolate the dead-reckoned trajectory onto GPS times so we can compute pointwise error.
    xe_at_gps = np.interp(t_gps, t_imu, xe_new)
    xn_at_gps = np.interp(t_gps, t_imu, xn_new)
    err_m = np.sqrt((xe_at_gps - gps_e) ** 2 + (xn_at_gps - gps_n) ** 2)

    xe_at_gps_old = np.interp(t_gps, t_imu, xe_old)
    xn_at_gps_old = np.interp(t_gps, t_imu, xn_old)
    err_m_old = np.sqrt((xe_at_gps_old - gps_e) ** 2 + (xn_at_gps_old - gps_n) ** 2)

    width = 78
    print("=" * width)
    print(f"TRAJECTORY stage on '{args.dataset}'")
    print("=" * width)
    print(f"  IMU samples: {len(t_imu)}, GPS samples: {len(t_gps)}")
    print()
    print("  initial-heading alignment:")
    print(f"    NEW ({method}): {np.degrees(gps_heading_new):+.2f}°")
    print(f"    dead-reckoned path heading, same window:      {np.degrees(imu_heading_new):+.2f}°")
    print(f"    OLD (2-point estimate):                       {np.degrees(gps_heading_old):+.2f}°")
    print(f"    IMU initial yaw_{args.yaw_source + ':':<30}{np.degrees(imu_heading_initial):+.2f}°")
    print(f"    rotation applied (NEW): {np.degrees(rot_new):+.2f}°  (OLD: {np.degrees(rot_old):+.2f}°)")
    print()
    print("  dead-reckoned position error vs GPS UTM ground truth:")
    print(f"    {'method':<22} {'mean (m)':>10} {'median (m)':>12} {'max (m)':>10} {'final (m)':>11}")
    for name, err in (("NEW alignment", err_m), ("OLD (2-point) alignment", err_m_old)):
        print(f"    {name:<22} {err.mean():10.2f} {np.median(err):12.2f} {err.max():10.2f} {err[-1]:11.2f}")
    print()
    # The alignment rotation is estimated from the first FIRST_HEADING_SECONDS only, so
    # show how much the error depends on it: rotate the NEW path by a further +-1 degree.
    print("  sensitivity: NEW alignment rotated by a further")
    for d_deg in (-1.0, 1.0):
        xe_d, xn_d = rotate2d(xe_at_gps, xn_at_gps, np.radians(d_deg))
        err_d = np.sqrt((xe_d - gps_e) ** 2 + (xn_d - gps_n) ** 2)
        print(f"    {d_deg:+.0f}°: mean {err_d.mean():.2f} m, max {err_d.max():.2f} m")
    print()

    traj_df = pd.DataFrame({
        "t": vel["t"],
        "xe": xe_new,
        "xn": xn_new,
    })
    traj_df.to_csv(out_dir / "trajectory.csv", index=False)
    print(f"  trajectory: {out_dir}/trajectory.csv")

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.plot(xe_new, xn_new, "b-", linewidth=2, label="IMU dead-reckoned (new alignment)")
    ax.plot(gps_e, gps_n, "r-", linewidth=2, label="GPS UTM (ground truth)")
    ax.scatter([0], [0], color="black", s=60, zorder=5, label="start")
    ax.set_xlabel("easting (m)")
    ax.set_ylabel("northing (m)")
    ax.set_title(f"{args.dataset}: estimated trajectory vs GPS  "
                 f"(mean err {err_m.mean():.1f} m, max {err_m.max():.0f} m)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    plt.tight_layout()
    fig.savefig(out_dir / "trajectory_imu_vs_gps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  plot:       {out_dir}/trajectory_imu_vs_gps.png")


if __name__ == "__main__":
    main()
