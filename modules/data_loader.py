"""Data Loader and Configuration Module for Heat-Aware Pedestrian Routing.

Manages study area parameters, landmark presets, directory paths, and data verification.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, List

# Base directories (relative to project root, platform-independent)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Ensure directories exist
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Study Area: HSR Layout, Bengaluru, Karnataka, India
# EPSG: 4326 (WGS84 Lat/Lon) and EPSG: 32643 (UTM Zone 43N)
STUDY_AREA_NAME = "HSR Layout, Bengaluru, Karnataka, India"
WORKING_CRS = "EPSG:32643"

DEFAULT_BBOX = {
    "north": 12.9280,
    "south": 12.9020,
    "east": 77.6620,
    "west": 77.6300
}

MAP_CENTER = (12.9150, 77.6460)
DEFAULT_ZOOM = 15

# Landmark presets in HSR Layout for convenient student / faculty demonstrations
LANDMARK_PRESETS: Dict[str, Tuple[float, float]] = {
    "Sector 4 - Agara Lake Walkway (Cool/Water)": (12.9230, 77.6360),
    "Sector 1 - BDA Complex (Commercial/Warm)": (12.9165, 77.6515),
    "Sector 2 - Swabhiman Park (Vegetated/Cool)": (12.91099, 77.64051),
    "Sector 3 - HSR Club / Residential (Moderate)": (12.9090, 77.6430),
    "Sector 5 - BMTC Depot / 5th Main (Paved/Warm)": (12.9150, 77.6380),
    "Sector 6 - Outer Ring Road Junction (Commercial/High Heat)": (12.9170, 77.6320),
    "Sector 7 - Teachers Colony (Shaded Residential)": (12.9260, 77.6430),
    "Sector 1 - Hemavati Park (Dense Green Space)": (12.91630, 77.64814)
}

# Standard demo file paths
DEMO_LST_PATH = SAMPLE_DATA_DIR / "lst_demo.tif"
DEMO_NDVI_PATH = SAMPLE_DATA_DIR / "ndvi_demo.tif"
SAMPLE_GRAPH_PATH = SAMPLE_DATA_DIR / "hsr_pedestrian_sample.graphml"

# Processed real data paths
REAL_LST_PATH = PROCESSED_DATA_DIR / "lst_c.tif"
REAL_NDVI_PATH = PROCESSED_DATA_DIR / "ndvi.tif"
REAL_SATELLITE_META_PATH = PROCESSED_DATA_DIR / "satellite_metadata.json"
REAL_GRAPH_PATH = PROCESSED_DATA_DIR / "hsr_walk.graphml"
REAL_PARKS_PATH = PROCESSED_DATA_DIR / "hsr_parks.geojson"
REAL_WATER_PATH = PROCESSED_DATA_DIR / "hsr_water.geojson"
EDGES_GPKG_PATH = PROCESSED_DATA_DIR / "edges_heat.gpkg"

# Benchmark and analysis output paths
BENCHMARK_CSV_PATH = OUTPUTS_DIR / "benchmark.csv"
BENCHMARK_SUMMARY_PATH = OUTPUTS_DIR / "benchmark_summary.json"
SENSITIVITY_PNG_PATH = OUTPUTS_DIR / "sensitivity.png"


def get_bounding_box(custom_bbox: Dict[str, float] = None) -> Dict[str, float]:
    """Return validated bounding box dictionary."""
    if custom_bbox:
        north = float(custom_bbox.get("north", DEFAULT_BBOX["north"]))
        south = float(custom_bbox.get("south", DEFAULT_BBOX["south"]))
        east = float(custom_bbox.get("east", DEFAULT_BBOX["east"]))
        west = float(custom_bbox.get("west", DEFAULT_BBOX["west"]))
        if north <= south or east <= west:
            raise ValueError("Invalid bounding box: north must be > south and east must be > west.")
        return {"north": north, "south": south, "east": east, "west": west}
    return DEFAULT_BBOX.copy()


def list_sample_landmarks() -> List[str]:
    """Return list of landmark preset names."""
    return list(LANDMARK_PRESETS.keys())


def get_landmark_coords(name: str) -> Tuple[float, float]:
    """Get (lat, lon) coordinates for a landmark preset."""
    if name not in LANDMARK_PRESETS:
        raise KeyError(f"Landmark '{name}' not found. Choose from {list(LANDMARK_PRESETS.keys())}")
    return LANDMARK_PRESETS[name]


def check_demo_files_exist() -> Dict[str, bool]:
    """Check existence of pre-generated demo data files."""
    return {
        "lst_demo": DEMO_LST_PATH.exists(),
        "ndvi_demo": DEMO_NDVI_PATH.exists(),
        "sample_graph": SAMPLE_GRAPH_PATH.exists()
    }
