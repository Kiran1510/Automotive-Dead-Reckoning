"""Rebuild build/driving_data/{imu,gps}.csv from the committed legacy CSVs (no bags needed).

The .mcap bags are not in the repository, but the original lab exported the
driving_data recording to CSV, and those files are committed under driving_data/:

  driving_data_0_imu.csv   gyro, accelerometer, magnetometer and the raw VNYMR
                           string for every IMU sample (no quaternion columns)
  imu_heading_data.csv     the VN-100 onboard quaternion for the same samples
                           (same timestamps, same order)
  driving_data_0_gps.csv   GPS fixes, already in the converter's gps.csv schema

This script joins the first two into imu.csv with the column layout that
scripts/bag_to_csv.py writes, and copies the GPS file to gps.csv, so yaw.py,
velocity.py, dead_reckon.py and trajectory.py run on the full drive.

Usage:
    python scripts/legacy_csv_to_build.py [--src driving_data] [--build build]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BUILD_DIR = Path("build")
LEGACY_DIR = Path("driving_data")
DATASET = "driving_data"

# Same column order as scripts/bag_to_csv.py's imu.csv.
IMU_COLUMNS = ["t", "frame_id", "quat_x", "quat_y", "quat_z", "quat_w",
               "gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z",
               "mag_x", "mag_y", "mag_z", "raw_vnymr"]
QUAT_COLUMNS = ["quat_x", "quat_y", "quat_z", "quat_w"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, default=LEGACY_DIR,
                        help="Directory holding the legacy driving_data CSVs (default: driving_data)")
    parser.add_argument("--build", type=Path, default=BUILD_DIR,
                        help="Build directory; writes <build>/driving_data/{imu,gps}.csv")
    args = parser.parse_args()

    imu = pd.read_csv(args.src / "driving_data_0_imu.csv")
    quat = pd.read_csv(args.src / "imu_heading_data.csv")
    if len(imu) != len(quat) or not np.array_equal(imu["t"].to_numpy(), quat["time"].to_numpy()):
        raise SystemExit("error: driving_data_0_imu.csv and imu_heading_data.csv "
                         "do not have the same timestamps")
    for col in QUAT_COLUMNS:
        imu[col] = quat[col].to_numpy()
    gps = pd.read_csv(args.src / "driving_data_0_gps.csv")

    out_dir = args.build / DATASET
    out_dir.mkdir(parents=True, exist_ok=True)
    imu[IMU_COLUMNS].to_csv(out_dir / "imu.csv", index=False)
    gps.to_csv(out_dir / "gps.csv", index=False)

    for name, df in (("imu.csv", imu), ("gps.csv", gps)):
        duration = df["t"].iloc[-1] - df["t"].iloc[0]
        print(f"  {name}:  {len(df):>6} rows, {duration:7.1f} s -> {out_dir / name}")


if __name__ == "__main__":
    main()
