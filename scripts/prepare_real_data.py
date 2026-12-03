"""CLI Script to Download & Prepare Real Landsat 8/9 LST and Sentinel-2 NDVI Data.

Usage:
    py scripts/prepare_real_data.py
    py scripts/prepare_real_data.py --start-date 2025-02-01 --end-date 2025-04-30 --max-cloud 10
    py scripts/prepare_real_data.py --local-only
"""

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path when invoked from any directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.real_data import prepare_real_satellite_data
from modules.data_loader import REAL_LST_PATH, REAL_NDVI_PATH


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download & process real Landsat 8/9 LST and Sentinel-2 NDVI rasters for HSR Layout."
    )
    parser.add_argument("--start-date", default="2025-02-01", help="STAC start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", default="2025-04-30", help="STAC end date (YYYY-MM-DD)")
    parser.add_argument("--max-cloud", type=float, default=10.0, help="Max scene cloud cover %%")
    parser.add_argument("--resolution", type=float, default=10.0, help="Output UTM grid size in metres")
    parser.add_argument("--local-only", action="store_true", help="Use local GeoTIFFs from data/raw/")
    args = parser.parse_args()

    meta = prepare_real_satellite_data(
        start_date=args.start_date,
        end_date=args.end_date,
        max_cloud=args.max_cloud,
        resolution_m=args.resolution,
        local_only=args.local_only,
    )

    print("=== REAL SATELLITE DATA SUMMARY ===")
    print(f"Source Mode      : {meta['source_mode']}")
    print(f"Working CRS      : {meta['crs']} ({meta['resolution_m']} m grid, shape={meta['shape']})")
    print(
        f"Landsat Scene    : {meta['landsat']['scene_id']} | "
        f"Date: {meta['landsat']['date']} | Cloud: {meta['landsat']['cloud_cover_pct']}%"
    )
    print(
        f"Sentinel-2 Scene : {meta['sentinel2']['scene_id']} | "
        f"Date: {meta['sentinel2']['date']} | Cloud: {meta['sentinel2']['cloud_cover_pct']}%"
    )
    print(
        f"LST (Celsius)    : min={meta['lst_stats_c']['min']} | "
        f"mean={meta['lst_stats_c']['mean']} | max={meta['lst_stats_c']['max']}"
    )
    print(
        f"NDVI             : min={meta['ndvi_stats']['min']} | "
        f"mean={meta['ndvi_stats']['mean']} | max={meta['ndvi_stats']['max']}"
    )
    print(f"LST vs NDVI r    : {meta['lst_ndvi_pearson_r']}")
    print(f"Saved LST        : {REAL_LST_PATH}")
    print(f"Saved NDVI       : {REAL_NDVI_PATH}")


if __name__ == "__main__":
    main()
