"""Satellite Processing Module for LST and NDVI Raster Data.

Handles GeoTIFF raster I/O via Rasterio, NDVI computation, raster normalization,
demo synthetic data generation, and raster visualization overlays for Folium.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Union
import io
import base64
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject
import matplotlib.cm as cm
import matplotlib.colors as mcolors

from modules.data_loader import (
    DEFAULT_BBOX,
    DEMO_LST_PATH,
    DEMO_NDVI_PATH,
    SAMPLE_DATA_DIR,
    WORKING_CRS,
)


def read_raster(
    file_path: Union[str, Path],
    target_crs: Optional[str] = None,
    auto_scale_lst: bool = True,
) -> Dict[str, Any]:
    """Read a GeoTIFF raster file, auto-convert raw Landsat ST_B10 DNs, and optionally reproject.

    Parameters
    ----------
    file_path : str or Path
        Path to the GeoTIFF file.
    target_crs : str, optional
        If provided (e.g. 'EPSG:32643') and different from source CRS, reproject raster.
    auto_scale_lst : bool
        If True, detects raw Landsat C2 L2 ST_B10 DN values (median > 1000) and converts
        them to degrees Celsius via DN * 0.00341802 + 149.0 - 273.15.

    Returns
    -------
    dict
        Dictionary containing 'data', 'meta', 'bounds', 'crs', 'transform',
        'nodata', 'min', 'max', 'mean', 'is_demo', and 'was_scaled_from_dn'.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Raster file not found: {file_path}")

    was_scaled_from_dn = False

    with rasterio.open(file_path) as src:
        band1 = src.read(1).astype(np.float32)
        nodata = src.nodata
        meta = src.meta.copy()
        bounds = src.bounds
        crs = src.crs
        transform = src.transform

        if nodata is not None:
            band1[band1 == nodata] = np.nan
        band1[~np.isfinite(band1)] = np.nan

        # Detect raw Landsat Collection 2 Level-2 ST_B10 DN values (typically ~35000-50000)
        valid_raw = band1[~np.isnan(band1)]
        if auto_scale_lst and len(valid_raw) > 0 and float(np.nanmedian(valid_raw)) > 1000.0:
            band1[band1 <= 0] = np.nan
            band1 = (band1 * 0.00341802 + 149.0) - 273.15
            was_scaled_from_dn = True

        # Optional reprojection to target working CRS (e.g. EPSG:32643)
        if target_crs is not None and crs is not None and str(crs).upper() != str(target_crs).upper():
            dst_transform, dst_width, dst_height = calculate_default_transform(
                crs, target_crs, src.width, src.height, *bounds
            )
            dst_arr = np.full((dst_height, dst_width), np.nan, dtype=np.float32)
            reproject(
                source=band1,
                destination=dst_arr,
                src_transform=transform,
                src_crs=crs,
                dst_transform=dst_transform,
                dst_crs=target_crs,
                src_nodata=np.nan,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
            band1 = dst_arr
            transform = dst_transform
            crs = rasterio.crs.CRS.from_string(target_crs)
            left, top = transform @ (0, 0)
            right, bottom = transform @ (dst_width, dst_height)
            bounds = rasterio.coords.BoundingBox(left=left, bottom=bottom, right=right, top=top)
            meta.update({"crs": crs, "transform": transform, "width": dst_width, "height": dst_height})

        valid_vals = band1[~np.isnan(band1)]
        min_v = float(np.nanmin(valid_vals)) if len(valid_vals) > 0 else 0.0
        max_v = float(np.nanmax(valid_vals)) if len(valid_vals) > 0 else 1.0
        mean_v = float(np.nanmean(valid_vals)) if len(valid_vals) > 0 else 0.5

    is_demo = (
        "DEMO" in str(file_path).upper()
        or "demo" in file_path.name.lower()
    )

    return {
        "data": band1,
        "meta": meta,
        "bounds": (bounds.left, bounds.bottom, bounds.right, bounds.top),
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "min": min_v,
        "max": max_v,
        "mean": mean_v,
        "is_demo": is_demo,
        "was_scaled_from_dn": was_scaled_from_dn,
    }


def get_wgs84_overlay(raster_info: Dict[str, Any]) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Return (data_wgs84, (west, south, east, north)) suitable for Folium ImageOverlay."""
    data = raster_info["data"]
    crs = raster_info.get("crs")
    transform = raster_info.get("transform")
    bounds = raster_info["bounds"]

    if crs is None or str(crs).upper() == "EPSG:4326":
        return data, bounds

    h, w = data.shape
    dst_crs = "EPSG:4326"
    dst_tf, dst_w, dst_h = calculate_default_transform(crs, dst_crs, w, h, *bounds)
    dst_data = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
    reproject(
        source=data.astype(np.float32),
        destination=dst_data,
        src_transform=transform,
        src_crs=crs,
        dst_transform=dst_tf,
        dst_crs=dst_crs,
        src_nodata=np.nan,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    west, north = dst_tf @ (0, 0)
    east, south = dst_tf @ (dst_w, dst_h)
    return dst_data, (west, south, east, north)


def calculate_ndvi(red_band: np.ndarray, nir_band: np.ndarray) -> np.ndarray:
    """Compute Normalized Difference Vegetation Index (NDVI) from Red and NIR bands.

    NDVI = (NIR - RED) / (NIR + RED + 1e-6)

    Values typically range from -1.0 to +1.0:
    - Dense vegetation: > 0.4
    - Moderate / grass: 0.2 to 0.4
    - Built-up / soil: 0.0 to 0.2
    - Water bodies: < 0.0
    """
    denom = nir_band + red_band
    # Avoid zero division
    with np.errstate(divide='ignore', invalid='ignore'):
        ndvi = np.where(denom > 1e-5, (nir_band - red_band) / denom, 0.0)
    ndvi = np.clip(ndvi, -1.0, 1.0)
    return ndvi.astype(np.float32)


def normalize_raster(data: np.ndarray,
                     min_val: Optional[float] = None,
                     max_val: Optional[float] = None,
                     clip_percentiles: Tuple[float, float] = (1.0, 99.0)) -> np.ndarray:
    """Normalize a 2D raster array between 0.0 and 1.0 using min-max or robust percentiles."""
    valid_data = data[~np.isnan(data)]
    if len(valid_data) == 0:
        return np.zeros_like(data, dtype=np.float32)

    if min_val is None or max_val is None:
        p_low, p_high = clip_percentiles
        min_val = float(np.nanpercentile(valid_data, p_low))
        max_val = float(np.nanpercentile(valid_data, p_high))

    if max_val <= min_val:
        return np.zeros_like(data, dtype=np.float32)

    norm = (data - min_val) / (max_val - min_val)
    norm = np.clip(norm, 0.0, 1.0)
    return norm.astype(np.float32)


def generate_demo_rasters(output_dir: Optional[Path] = None,
                          bbox: Optional[Dict[str, float]] = None) -> Tuple[Path, Path]:
    """Generate realistic illustrative synthetic LST and NDVI GeoTIFFs for HSR Layout.

    IMPORTANT SCIENTIFIC LABELING:
    These rasters are clearly marked as DEMO SYNTHETIC DATA. They reproduce expected
    urban heat island dynamics (paved corridors warmer, lakes and parks cooler,
    vegetation negatively correlated with surface temperature) for offline academic evaluation.

    Parameters
    ----------
    output_dir : Path, optional
        Output directory (defaults to data/sample).
    bbox : dict, optional
        Bounding box dict with 'north', 'south', 'east', 'west'.

    Returns
    -------
    Tuple[Path, Path]
        Paths to (lst_demo_path, ndvi_demo_path)
    """
    if output_dir is None:
        output_dir = SAMPLE_DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    if bbox is None:
        bbox = DEFAULT_BBOX

    west = bbox["west"]
    south = bbox["south"]
    east = bbox["east"]
    north = bbox["north"]

    # Resolution: 200 x 200 cells (~15m cell size in HSR Layout)
    rows, cols = 220, 240
    transform = from_bounds(west, south, east, north, cols, rows)

    # Coordinate grids in [0, 1] relative to bbox
    x_grid = np.linspace(west, east, cols)
    y_grid = np.linspace(north, south, rows)
    xx, yy = np.meshgrid(x_grid, y_grid)

    # Base LST temperature field: average ~33.5°C across HSR Layout
    # Urban heat background: slightly warmer towards northwest/commercial ring road
    lst = 33.0 + 1.8 * ((east - xx) / (east - west)) + 0.8 * np.sin(xx * 300) * np.cos(yy * 300)

    # Base NDVI field: moderate urban residential vegetation (0.28)
    ndvi = 0.28 + 0.05 * np.cos((xx - west) * 200)

    # Add realistic landscape features of HSR Layout:
    # 1. Agara Lake (North-West corner: lat ~12.923, lon ~77.636)
    # Water: cool surface (26-28°C), low/negative NDVI (-0.1 to 0.1)
    dist_agara = np.sqrt(((xx - 77.6360) / 0.007)**2 + ((yy - 12.9230) / 0.006)**2)
    lake_mask = dist_agara < 1.0
    lake_smooth = np.exp(-0.5 * (dist_agara / 0.8)**2)
    lst -= 6.5 * lake_smooth
    ndvi[dist_agara < 0.6] = -0.15
    ndvi += 0.25 * np.exp(-0.5 * ((dist_agara - 0.7) / 0.25)**2)  # Lush green walkway buffer around lake

    # 2. HSR Central Park & Sector 2/3 Parks (lat ~12.913, lon ~77.647 & lat ~12.910, lon ~77.652)
    # Cool islands: high NDVI (0.65 - 0.75), cooler LST (27 - 29°C)
    dist_central_park = np.sqrt(((xx - 77.6475) / 0.004)**2 + ((yy - 12.9130) / 0.0035)**2)
    dist_sec2_park = np.sqrt(((xx - 77.6520) / 0.003)**2 + ((yy - 12.9102) / 0.003)**2)
    dist_sec7_park = np.sqrt(((xx - 77.6430) / 0.003)**2 + ((yy - 12.9260) / 0.003)**2)

    for dist_p in [dist_central_park, dist_sec2_park, dist_sec7_park]:
        park_smooth = np.exp(-0.5 * (dist_p / 0.8)**2)
        lst -= 4.2 * park_smooth
        ndvi += 0.42 * park_smooth

    # 3. Outer Ring Road (North/West boundary) and 27th Main Commercial Corridor
    # High asphalt/concrete: Hot thermal signature (38-42°C), Low NDVI (0.05 - 0.14)
    corr_ring_road = np.exp(-0.5 * ((xx - 77.6330) / 0.0025)**2)  # Ring road strip
    corr_27th_main = np.exp(-0.5 * ((yy - 12.9160) / 0.0020)**2)  # 27th Main arterial
    lst += 4.5 * corr_ring_road + 3.8 * corr_27th_main
    ndvi -= 0.18 * corr_ring_road + 0.14 * corr_27th_main

    # 4. Sector 1 Commercial BDA area (Hot spot)
    dist_bda = np.sqrt(((xx - 77.6515) / 0.0035)**2 + ((yy - 12.9165) / 0.003)**2)
    bda_smooth = np.exp(-0.5 * (dist_bda / 0.7)**2)
    lst += 3.5 * bda_smooth
    ndvi -= 0.15 * bda_smooth

    # Add realistic micro-texture / noise
    np.random.seed(42)
    noise_lst = np.random.normal(0, 0.4, size=(rows, cols))
    noise_ndvi = np.random.normal(0, 0.03, size=(rows, cols))
    lst = np.clip(lst + noise_lst, 24.0, 44.0).astype(np.float32)
    ndvi = np.clip(ndvi + noise_ndvi, -0.25, 0.85).astype(np.float32)

    # Save LST GeoTIFF
    lst_path = output_dir / "lst_demo.tif"
    ndvi_path = output_dir / "ndvi_demo.tif"

    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "nodata": -9999.0,
        "width": cols,
        "height": rows,
        "count": 1,
        "crs": "EPSG:4326",
        "transform": transform,
        "compress": "lzw"
    }

    with rasterio.open(lst_path, "w", **profile) as dst:
        dst.write(lst, 1)
        dst.update_tags(
            DESCRIPTION="DEMO MODE: Synthetic illustrative LST (Celsius) for HSR Layout. NOT real satellite observations.",
            STUDY_AREA="HSR Layout, Bengaluru",
            SENSOR="Synthetic Landsat-8 TIRS Equivalent",
            UNIT="Celsius"
        )

    with rasterio.open(ndvi_path, "w", **profile) as dst:
        dst.write(ndvi, 1)
        dst.update_tags(
            DESCRIPTION="DEMO MODE: Synthetic illustrative NDVI for HSR Layout. NOT real satellite observations.",
            STUDY_AREA="HSR Layout, Bengaluru",
            SENSOR="Synthetic Sentinel-2 MSI Equivalent",
            UNIT="Index [-1, 1]"
        )

    return lst_path, ndvi_path


def raster_to_png_data_url(data: np.ndarray,
                           colormap_name: str = "turbo",
                           vmin: Optional[float] = None,
                           vmax: Optional[float] = None,
                           alpha: float = 0.65) -> str:
    """Render a 2D numpy raster array to a base64-encoded PNG data URL for Folium ImageOverlay.

    Parameters
    ----------
    data : 2D np.ndarray
        Raster values (can contain NaNs).
    colormap_name : str
        Matplotlib colormap name (e.g. 'YlOrRd', 'turbo', 'viridis', 'YlGn').
    vmin, vmax : float, optional
        Value range for color mapping.
    alpha : float
        Overall transparency [0, 1].

    Returns
    -------
    str
        Data URL: "data:image/png;base64,..."
    """
    valid = data[~np.isnan(data)]
    if len(valid) == 0:
        return ""

    if vmin is None:
        vmin = float(np.nanpercentile(valid, 2))
    if vmax is None:
        vmax = float(np.nanpercentile(valid, 98))

    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    try:
        import matplotlib
        cmap = matplotlib.colormaps[colormap_name]
    except Exception:
        import matplotlib.pyplot as plt
        cmap = plt.get_cmap(colormap_name)

    # RGBA array (values 0.0 to 1.0)
    rgba = cmap(norm(data))

    # Apply alpha to valid pixels, transparent to NaNs
    mask_nan = np.isnan(data)
    rgba[..., 3] = np.where(mask_nan, 0.0, alpha)

    # Convert to uint8 (0-255)
    rgba_uint8 = (rgba * 255).astype(np.uint8)

    # Write to PNG bytes buffer using PIL
    from PIL import Image
    img = Image.fromarray(rgba_uint8, mode="RGBA")
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64_str}"
