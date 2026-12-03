"""Real Satellite Data Acquisition & Processing Pipeline (Landsat 8/9 & Sentinel-2).

Uses Microsoft Planetary Computer STAC API (pystac-client + planetary-computer) to fetch
dry-season, low-cloud (<10%) Landsat C2 L2 (ST_B10 / lwir11, QA_PIXEL) and Sentinel-2 L2A
(B04, B08, SCL) imagery over HSR Layout, Bengaluru. Falls back to local GeoTIFF files in
data/raw/ if network access fails.

Outputs aligned EPSG:32643 rasters:
- data/processed/lst_c.tif (Land Surface Temperature in degrees Celsius)
- data/processed/ndvi.tif (Normalized Difference Vegetation Index)
- data/processed/satellite_metadata.json (Scene IDs, dates, cloud cover, stats, correlation)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import calculate_default_transform, reproject, transform_bounds

from modules.data_loader import (
    DEFAULT_BBOX,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REAL_LST_PATH,
    REAL_NDVI_PATH,
    REAL_SATELLITE_META_PATH,
    WORKING_CRS,
)

PLANETARY_COMPUTER_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

# Landsat Collection 2 Level-2 Surface Temperature (Band 10) scale & offset constants
# Reference: USGS Landsat 8-9 Collection 2 Level 2 Science Product Guide
LANDSAT_ST_SCALE = 0.00341802
LANDSAT_ST_OFFSET = 149.0
KELVIN_TO_CELSIUS = 273.15

# Landsat C2 L2 QA_PIXEL bit positions to mask (Fill, Dilated Cloud, Cirrus, Cloud, Cloud Shadow)
# Bit 0: Fill (1)
# Bit 1: Dilated Cloud (2)
# Bit 2: Cirrus (4)
# Bit 3: Cloud (8)
# Bit 4: Cloud Shadow (16)
LANDSAT_QA_MASK_BITS = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)

# Sentinel-2 L2A Scene Classification Layer (SCL) classes to mask:
# 0: No Data, 1: Saturated/Defective, 2: Cast Shadows, 3: Cloud Shadows,
# 8: Cloud Medium Probability, 9: Cloud High Probability, 10: Thin Cirrus
S2_SCL_MASK_CLASSES = (0, 1, 2, 3, 8, 9, 10)


def compute_ndvi_from_s2(
    b04_dn: np.ndarray,
    b08_dn: np.ndarray,
    scl_arr: Optional[np.ndarray] = None,
    reflectance_scale: float = 10000.0,
) -> np.ndarray:
    """Compute NDVI from Sentinel-2 L2A B04 (Red) and B08 (NIR) bands with SCL masking.

    Formula:
        Reflectance = DN / 10000.0
        NDVI = (B08 - B04) / (B08 + B04)

    Parameters
    ----------
    b04_dn : np.ndarray
        Sentinel-2 Red band (B04) raw digital numbers.
    b08_dn : np.ndarray
        Sentinel-2 NIR band (B08) raw digital numbers.
    scl_arr : np.ndarray, optional
        Sentinel-2 Scene Classification Layer (SCL) resampled to the same grid.
    reflectance_scale : float
        Scale divisor for Sentinel-2 L2A reflectance (default 10000.0).

    Returns
    -------
    np.ndarray
        Float32 NDVI array in [-1.0, 1.0] with masked/invalid pixels set to NaN.
    """
    b04 = b04_dn.astype(np.float32)
    b08 = b08_dn.astype(np.float32)

    valid_mask = np.isfinite(b04) & np.isfinite(b08) & (b04 > 0) & (b08 > 0)
    if scl_arr is not None:
        scl_invalid = np.isin(scl_arr, S2_SCL_MASK_CLASSES)
        valid_mask = valid_mask & (~scl_invalid)

    red = b04 / reflectance_scale
    nir = b08 / reflectance_scale
    denom = nir + red

    ndvi = np.full(b04.shape, np.nan, dtype=np.float32)
    safe = valid_mask & (np.abs(denom) > 1e-6)
    ndvi[safe] = (nir[safe] - red[safe]) / denom[safe]
    ndvi[safe] = np.clip(ndvi[safe], -1.0, 1.0)
    return ndvi


def compute_lst_level2(
    st_b10_dn: np.ndarray,
    qa_pixel: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Derive Land Surface Temperature (Celsius) from Landsat Collection 2 Level-2 ST_B10.

    Formulas (USGS Landsat C2 L2):
        T_kelvin  = DN * 0.00341802 + 149.0
        T_celsius = T_kelvin - 273.15

    Invalid fill pixels (DN == 0) and cloud/shadow pixels flagged in QA_PIXEL bits 0-4
    are masked to NaN.

    Parameters
    ----------
    st_b10_dn : np.ndarray
        Landsat C2 L2 Surface Temperature Band 10 (ST_B10 / lwir11) DN array.
    qa_pixel : np.ndarray, optional
        Landsat QA_PIXEL bitmask array on the same grid.

    Returns
    -------
    np.ndarray
        Float32 LST array in degrees Celsius with masked pixels as NaN.
    """
    dn = st_b10_dn.astype(np.float32)
    valid_mask = np.isfinite(dn) & (dn > 0)

    if qa_pixel is not None:
        qa_int = np.where(np.isfinite(qa_pixel), qa_pixel, 0).astype(np.uint16)
        cloud_or_fill = (qa_int & LANDSAT_QA_MASK_BITS) != 0
        valid_mask = valid_mask & (~cloud_or_fill)

    lst_c = np.full(dn.shape, np.nan, dtype=np.float32)
    kelvin = dn[valid_mask] * LANDSAT_ST_SCALE + LANDSAT_ST_OFFSET
    lst_c[valid_mask] = kelvin - KELVIN_TO_CELSIUS
    return lst_c


def compute_lst_manual_chain(
    b10_l1_dn: np.ndarray,
    ndvi: np.ndarray,
    ml: float = 3.3420e-04,
    al: float = 0.10000,
    k1: float = 774.8853,
    k2: float = 1321.0789,
    ndvi_soil: float = 0.2,
    ndvi_veg: float = 0.5,
    lambda_eff_m: float = 10.895e-6,
) -> np.ndarray:
    """Manual radiative transfer LST derivation chain for Landsat 8/9 Band 10 (demonstration).

    Demonstrates the full physics-based single-channel LST retrieval pipeline from Level-1
    Thermal Infrared Digital Numbers (Q_cal) using NDVI-derived surface emissivity:

    Step 1 - Top-of-Atmosphere (TOA) Spectral Radiance (W / (m^2 * sr * um)):
        L_lambda = M_L * Q_cal + A_L
        Default Landsat 8/9 TIRS Band 10 constants: M_L = 3.3420e-04, A_L = 0.1

    Step 2 - At-Sensor Brightness Temperature (Kelvin):
        T_B = K_2 / ln( (K_1 / L_lambda) + 1 )
        Default Landsat 8 TIRS Band 10 constants: K_1 = 774.8853, K_2 = 1321.0789
        (For Landsat 9 TIRS-2 Band 10: K_1 = 799.0284, K_2 = 1329.2405)

    Step 3 - Fractional Vegetation Cover / Proportion of Vegetation (P_v) [Carlson & Ripley]:
        P_v = ((NDVI - NDVI_soil) / (NDVI_veg - NDVI_soil))^2, clipped to [0, 1]
        where NDVI_soil = 0.2 (bare soil/asphalt), NDVI_veg = 0.5 (dense vegetation)

    Step 4 - Land Surface Emissivity (epsilon) [Sobrino et al., 2004]:
        epsilon = 0.004 * P_v + 0.986

    Step 5 - Emissivity-Corrected Land Surface Temperature (Celsius) [Artis & Carnahan]:
        rho = (h * c) / sigma = 1.438e-2 m*K
        LST_K = T_B / (1 + (lambda_eff * T_B / rho) * ln(epsilon))
        LST_C = LST_K - 273.15

    Parameters
    ----------
    b10_l1_dn : np.ndarray
        Landsat Level-1 Band 10 Digital Numbers (Q_cal).
    ndvi : np.ndarray
        NDVI array aligned to the same grid as b10_l1_dn.

    Returns
    -------
    np.ndarray
        Float32 LST array in degrees Celsius.
    """
    rho = 1.438e-2  # Planck constant * speed of light / Boltzmann constant (m * K)
    dn = b10_l1_dn.astype(np.float64)
    ndvi_arr = ndvi.astype(np.float64)

    valid = np.isfinite(dn) & (dn > 0) & np.isfinite(ndvi_arr)
    lst_c = np.full(dn.shape, np.nan, dtype=np.float32)

    if not np.any(valid):
        return lst_c

    # Step 1: DN -> TOA Spectral Radiance
    radiance = ml * dn[valid] + al
    radiance = np.maximum(radiance, 1e-6)

    # Step 2: Radiance -> Brightness Temperature (Kelvin)
    tb_kelvin = k2 / np.log((k1 / radiance) + 1.0)

    # Step 3: NDVI -> Proportion of Vegetation (Pv)
    pv = ((ndvi_arr[valid] - ndvi_soil) / (ndvi_veg - ndvi_soil)) ** 2
    pv = np.clip(pv, 0.0, 1.0)

    # Step 4: Pv -> Land Surface Emissivity (e)
    emissivity = 0.004 * pv + 0.986

    # Step 5: Brightness Temperature + Emissivity -> LST (Celsius)
    lst_kelvin = tb_kelvin / (1.0 + (lambda_eff_m * tb_kelvin / rho) * np.log(emissivity))
    lst_c[valid] = (lst_kelvin - KELVIN_TO_CELSIUS).astype(np.float32)
    return lst_c


def _build_common_utm_grid(
    bbox_wgs84: Dict[str, float],
    resolution_m: float = 10.0,
    dst_crs: str = WORKING_CRS,
) -> Tuple[Any, int, int]:
    """Create a snapped target Affine transform and shape in EPSG:32643 covering bbox_wgs84."""
    west_u, south_u, east_u, north_u = transform_bounds(
        "EPSG:4326",
        dst_crs,
        bbox_wgs84["west"],
        bbox_wgs84["south"],
        bbox_wgs84["east"],
        bbox_wgs84["north"],
    )
    # Snap outer bounds to multiples of resolution_m
    west_s = math.floor(west_u / resolution_m) * resolution_m
    south_s = math.floor(south_u / resolution_m) * resolution_m
    east_s = math.ceil(east_u / resolution_m) * resolution_m
    north_s = math.ceil(north_u / resolution_m) * resolution_m

    cols = int(round((east_s - west_s) / resolution_m))
    rows = int(round((north_s - south_s) / resolution_m))
    transform = from_bounds(west_s, south_s, east_s, north_s, cols, rows)
    return transform, rows, cols


def reproject_array_to_grid(
    src_data: np.ndarray,
    src_transform: Any,
    src_crs: Any,
    dst_transform: Any,
    dst_crs: str,
    dst_shape: Tuple[int, int],
    resampling: Resampling = Resampling.bilinear,
    src_nodata: Optional[float] = np.nan,
    dst_nodata: Optional[float] = np.nan,
) -> np.ndarray:
    """Reproject and resample a 2D array onto a target grid."""
    dst_data = np.full(dst_shape, dst_nodata, dtype=np.float32)
    reproject(
        source=src_data.astype(np.float32),
        destination=dst_data,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        src_nodata=src_nodata,
        dst_nodata=dst_nodata,
        resampling=resampling,
    )
    return dst_data


def _read_bbox_window(
    href_or_path: str | Path,
    bbox_wgs84: Dict[str, float],
    pad_deg: float = 0.005,
) -> Tuple[np.ndarray, Any, Any, Optional[float]]:
    """Read only the AOI window (+ padding) from a remote COG or local GeoTIFF."""
    with rasterio.open(href_or_path) as src:
        left, bottom, right, top = transform_bounds(
            "EPSG:4326",
            src.crs,
            bbox_wgs84["west"] - pad_deg,
            bbox_wgs84["south"] - pad_deg,
            bbox_wgs84["east"] + pad_deg,
            bbox_wgs84["north"] + pad_deg,
        )
        window = rasterio.windows.from_bounds(left, bottom, right, top, transform=src.transform)
        window = window.round_offsets().round_lengths()
        # Clamp window to dataset bounds
        full_win = rasterio.windows.Window(0, 0, src.width, src.height)
        window = window.intersection(full_win)
        arr = src.read(1, window=window)
        win_transform = src.window_transform(window)
        return arr, win_transform, src.crs, src.nodata


def _save_geotiff(
    out_path: Path,
    data: np.ndarray,
    transform: Any,
    crs: str,
    tags: Optional[Dict[str, str]] = None,
) -> None:
    """Write a single-band float32 GeoTIFF with NaN nodata."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = data.shape
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "nodata": np.nan,
        "width": cols,
        "height": rows,
        "count": 1,
        "crs": crs,
        "transform": transform,
        "compress": "lzw",
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data.astype(np.float32), 1)
        if tags:
            dst.update_tags(**tags)


def search_planetary_computer_scenes(
    bbox_wgs84: Dict[str, float],
    start_date: str = "2025-02-01",
    end_date: str = "2025-04-30",
    max_cloud: float = 10.0,
) -> Tuple[Any, Any]:
    """Query Microsoft Planetary Computer STAC for paired Landsat C2 L2 and Sentinel-2 L2A scenes.

    Picks the dry-season pair with lowest combined cloud cover and minimal date separation.
    """
    import planetary_computer
    import pystac_client

    bbox = [bbox_wgs84["west"], bbox_wgs84["south"], bbox_wgs84["east"], bbox_wgs84["north"]]
    catalog = pystac_client.Client.open(
        PLANETARY_COMPUTER_STAC_URL,
        modifier=planetary_computer.sign_inplace,
    )

    ls_items = list(
        catalog.search(
            collections=["landsat-c2-l2"],
            bbox=bbox,
            datetime=f"{start_date}/{end_date}",
            query={
                "eo:cloud_cover": {"lt": max_cloud},
                "platform": {"in": ["landsat-8", "landsat-9"]},
            },
        ).items()
    )
    s2_items = list(
        catalog.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox,
            datetime=f"{start_date}/{end_date}",
            query={"eo:cloud_cover": {"lt": max_cloud}},
        ).items()
    )

    if not ls_items or not s2_items:
        raise RuntimeError(
            f"No matching scenes found in {start_date}..{end_date} with cloud < {max_cloud}% "
            f"(Landsat={len(ls_items)}, Sentinel-2={len(s2_items)})."
        )

    # Select pair minimizing (date_diff_days * 2 + ls_cloud + s2_cloud)
    best_pair = None
    best_score = float("inf")
    for ls in ls_items:
        ls_dt = ls.datetime.date()
        ls_cc = float(ls.properties.get("eo:cloud_cover", 10.0))
        for s2 in s2_items:
            s2_dt = s2.datetime.date()
            s2_cc = float(s2.properties.get("eo:cloud_cover", 10.0))
            day_gap = abs((ls_dt - s2_dt).days)
            score = day_gap * 2.0 + ls_cc + s2_cc
            if score < best_score:
                best_score = score
                best_pair = (ls, s2)

    return best_pair


def _find_local_raw_files(raw_dir: Path) -> Dict[str, Optional[Path]]:
    """Find local fallback Landsat and Sentinel-2 GeoTIFF files in data/raw/."""
    tifs = list(raw_dir.glob("*.tif")) + list(raw_dir.glob("*.tiff")) + list(raw_dir.glob("*.TIF"))

    def _pick(patterns: List[str]) -> Optional[Path]:
        for pat in patterns:
            for p in tifs:
                if pat.lower() in p.name.lower():
                    return p
        return None

    return {
        "ls_st": _pick(["st_b10", "lwir11", "landsat_st"]),
        "ls_qa": _pick(["qa_pixel", "landsat_qa"]),
        "s2_b04": _pick(["b04", "red"]),
        "s2_b08": _pick(["b08", "nir"]),
        "s2_scl": _pick(["scl"]),
    }


def prepare_real_satellite_data(
    bbox: Optional[Dict[str, float]] = None,
    start_date: str = "2025-02-01",
    end_date: str = "2025-04-30",
    max_cloud: float = 10.0,
    resolution_m: float = 10.0,
    local_only: bool = False,
) -> Dict[str, Any]:
    """Download/load Landsat 8/9 LST + Sentinel-2 NDVI, align to EPSG:32643, and save outputs.

    Saves:
    - data/processed/lst_c.tif
    - data/processed/ndvi.tif
    - data/processed/satellite_metadata.json
    """
    if bbox is None:
        bbox = DEFAULT_BBOX

    dst_transform, dst_rows, dst_cols = _build_common_utm_grid(
        bbox, resolution_m=resolution_m, dst_crs=WORKING_CRS
    )
    dst_shape = (dst_rows, dst_cols)

    source_mode = "planetary_computer_stac"
    ls_scene_info: Dict[str, Any] = {}
    s2_scene_info: Dict[str, Any] = {}

    if not local_only:
        try:
            ls_item, s2_item = search_planetary_computer_scenes(
                bbox, start_date=start_date, end_date=end_date, max_cloud=max_cloud
            )
            ls_st_key = "lwir11" if "lwir11" in ls_item.assets else "ST_B10"
            ls_qa_key = "qa_pixel" if "qa_pixel" in ls_item.assets else "QA_PIXEL"

            ls_dn_raw, ls_tf, ls_crs, _ = _read_bbox_window(ls_item.assets[ls_st_key].href, bbox)
            ls_qa_raw, qa_tf, qa_crs, _ = _read_bbox_window(ls_item.assets[ls_qa_key].href, bbox)

            s2_b04_raw, b04_tf, b04_crs, _ = _read_bbox_window(ls_item_href(s2_item, "B04"), bbox)
            s2_b08_raw, b08_tf, b08_crs, _ = _read_bbox_window(ls_item_href(s2_item, "B08"), bbox)
            s2_scl_raw, scl_tf, scl_crs, _ = _read_bbox_window(ls_item_href(s2_item, "SCL"), bbox)

            # Save cropped raw windows into data/raw/ so local reprocessing also works offline
            RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
            _save_geotiff(RAW_DATA_DIR / "landsat_ST_B10_raw.tif", ls_dn_raw, ls_tf, str(ls_crs))
            _save_geotiff(RAW_DATA_DIR / "landsat_QA_PIXEL_raw.tif", ls_qa_raw, qa_tf, str(qa_crs))
            _save_geotiff(RAW_DATA_DIR / "sentinel2_B04_raw.tif", s2_b04_raw, b04_tf, str(b04_crs))
            _save_geotiff(RAW_DATA_DIR / "sentinel2_B08_raw.tif", s2_b08_raw, b08_tf, str(b08_crs))
            _save_geotiff(RAW_DATA_DIR / "sentinel2_SCL_raw.tif", s2_scl_raw, scl_tf, str(scl_crs))

            ls_scene_info = {
                "scene_id": ls_item.id,
                "date": str(ls_item.datetime.date()),
                "platform": ls_item.properties.get("platform", "landsat"),
                "cloud_cover_pct": round(float(ls_item.properties.get("eo:cloud_cover", 0.0)), 2),
            }
            s2_scene_info = {
                "scene_id": s2_item.id,
                "date": str(s2_item.datetime.date()),
                "platform": s2_item.properties.get("platform", "sentinel-2"),
                "cloud_cover_pct": round(float(s2_item.properties.get("eo:cloud_cover", 0.0)), 2),
            }
        except Exception as exc:
            print(f"[Notice] Planetary Computer STAC fetch failed ({exc}). Trying local files in {RAW_DATA_DIR}...")
            local_only = True

    if local_only:
        source_mode = "local_raw_files"
        local_files = _find_local_raw_files(RAW_DATA_DIR)
        if not (local_files["ls_st"] and local_files["s2_b04"] and local_files["s2_b08"]):
            raise FileNotFoundError(
                f"Local fallback failed: required raw files (ST_B10/lwir11, B04, B08) not found in {RAW_DATA_DIR}"
            )
        ls_dn_raw, ls_tf, ls_crs, _ = _read_bbox_window(local_files["ls_st"], bbox)
        if local_files["ls_qa"]:
            ls_qa_raw, qa_tf, qa_crs, _ = _read_bbox_window(local_files["ls_qa"], bbox)
        else:
            ls_qa_raw, qa_tf, qa_crs = None, ls_tf, ls_crs

        s2_b04_raw, b04_tf, b04_crs, _ = _read_bbox_window(local_files["s2_b04"], bbox)
        s2_b08_raw, b08_tf, b08_crs, _ = _read_bbox_window(local_files["s2_b08"], bbox)
        if local_files["s2_scl"]:
            s2_scl_raw, scl_tf, scl_crs, _ = _read_bbox_window(local_files["s2_scl"], bbox)
        else:
            s2_scl_raw, scl_tf, scl_crs = None, b04_tf, b04_crs

        ls_scene_info = {"scene_id": local_files["ls_st"].name, "date": "local", "cloud_cover_pct": None}
        s2_scene_info = {"scene_id": local_files["s2_b04"].name, "date": "local", "cloud_cover_pct": None}

    # Compute LST in native grid (with QA masking) then bilinearly resample to common grid
    # Nearest-neighbor for QA_PIXEL first, or mask in native grid before bilinear resampling
    # Masking in native Landsat grid avoids interpolating across cloud boundaries!
    ls_c_native = compute_lst_level2(ls_dn_raw, ls_qa_raw)
    lst_utm = reproject_array_to_grid(
        ls_c_native,
        ls_tf,
        ls_crs,
        dst_transform,
        WORKING_CRS,
        dst_shape,
        resampling=Resampling.bilinear,
    )

    # Resample Sentinel-2 B04, B08 (bilinear) and SCL (nearest) to common grid, then compute NDVI
    b04_utm = reproject_array_to_grid(
        s2_b04_raw, b04_tf, b04_crs, dst_transform, WORKING_CRS, dst_shape, resampling=Resampling.bilinear
    )
    b08_utm = reproject_array_to_grid(
        s2_b08_raw, b08_tf, b08_crs, dst_transform, WORKING_CRS, dst_shape, resampling=Resampling.bilinear
    )
    scl_utm = (
        reproject_array_to_grid(
            s2_scl_raw, scl_tf, scl_crs, dst_transform, WORKING_CRS, dst_shape, resampling=Resampling.nearest
        )
        if s2_scl_raw is not None
        else None
    )
    ndvi_utm = compute_ndvi_from_s2(b04_utm, b08_utm, scl_utm)

    # Save processed GeoTIFFs
    _save_geotiff(
        REAL_LST_PATH,
        lst_utm,
        dst_transform,
        WORKING_CRS,
        tags={
            "DESCRIPTION": "Real Landsat C2 L2 Land Surface Temperature (Celsius)",
            "SCENE_ID": str(ls_scene_info.get("scene_id", "")),
            "DATE": str(ls_scene_info.get("date", "")),
            "CRS": WORKING_CRS,
        },
    )
    _save_geotiff(
        REAL_NDVI_PATH,
        ndvi_utm,
        dst_transform,
        WORKING_CRS,
        tags={
            "DESCRIPTION": "Real Sentinel-2 L2A NDVI",
            "SCENE_ID": str(s2_scene_info.get("scene_id", "")),
            "DATE": str(s2_scene_info.get("date", "")),
            "CRS": WORKING_CRS,
        },
    )

    # Compute summary statistics and Pearson correlation (LST vs NDVI)
    valid_both = np.isfinite(lst_utm) & np.isfinite(ndvi_utm)
    corr = (
        float(np.corrcoef(lst_utm[valid_both], ndvi_utm[valid_both])[0, 1])
        if np.sum(valid_both) > 10
        else 0.0
    )

    lst_valid = lst_utm[np.isfinite(lst_utm)]
    ndvi_valid = ndvi_utm[np.isfinite(ndvi_utm)]

    metadata = {
        "source_mode": source_mode,
        "crs": WORKING_CRS,
        "resolution_m": resolution_m,
        "shape": list(dst_shape),
        "landsat": ls_scene_info,
        "sentinel2": s2_scene_info,
        "lst_stats_c": {
            "min": round(float(np.min(lst_valid)), 2),
            "mean": round(float(np.mean(lst_valid)), 2),
            "max": round(float(np.max(lst_valid)), 2),
        },
        "ndvi_stats": {
            "min": round(float(np.min(ndvi_valid)), 4),
            "mean": round(float(np.mean(ndvi_valid)), 4),
            "max": round(float(np.max(ndvi_valid)), 4),
        },
        "lst_ndvi_pearson_r": round(corr, 4),
    }

    with open(REAL_SATELLITE_META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def ls_item_href(item: Any, asset_key: str) -> str:
    """Helper to safely extract asset href from STAC item."""
    return item.assets[asset_key].href
