"""Export scored HSR Layout pedestrian edges to GeoPackage for QGIS."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.data_loader import (
    DEFAULT_BBOX,
    DEMO_LST_PATH,
    DEMO_NDVI_PATH,
    EDGES_GPKG_PATH,
    REAL_LST_PATH,
    REAL_NDVI_PATH,
    WORKING_CRS,
)
from modules.heat_scoring import calculate_heat_scores, export_edges_geopackage
from modules.road_network import get_pedestrian_network
from modules.satellite_processing import read_raster


def main() -> None:
    G = get_pedestrian_network(DEFAULT_BBOX, use_cache=True)
    lst_path = REAL_LST_PATH if REAL_LST_PATH.exists() else DEMO_LST_PATH
    ndvi_path = REAL_NDVI_PATH if REAL_NDVI_PATH.exists() else DEMO_NDVI_PATH
    lst_info = read_raster(lst_path, target_crs=WORKING_CRS)
    ndvi_info = read_raster(ndvi_path, target_crs=WORKING_CRS)

    G = calculate_heat_scores(G, lst_info, ndvi_info, lambda_weight=2.0, w_lst=0.7, w_ndvi=0.3)
    out = export_edges_geopackage(G, EDGES_GPKG_PATH)
    print(f"Exported {len(G.edges)} scored edges to {out}")


if __name__ == "__main__":
    main()
