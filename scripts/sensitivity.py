"""Heat Score Weight Sensitivity Analysis & Spatial Map Generation.

Evaluates 3 thermal weighting schemes for:
    HeatScore = w1 * LST_norm + w2 * (1 - NDVI_norm)
Settings tested (at lambda = 2.0 across 40 OD pairs + key landmark corridor):
    1. (w1=0.9, w2=0.1) - LST-Dominant
    2. (w1=0.7, w2=0.3) - Balanced Default
    3. (w1=0.5, w2=0.5) - Vegetation-Heavy

Saves:
- outputs/sensitivity.png
- outputs/sensitivity_summary.json
- outputs/maps_lst_ndvi_heat.png (spatial maps of LST, NDVI, and Road Heat Score)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.data_loader import (
    DEFAULT_BBOX,
    DEMO_LST_PATH,
    DEMO_NDVI_PATH,
    OUTPUTS_DIR,
    REAL_LST_PATH,
    REAL_NDVI_PATH,
    SENSITIVITY_PNG_PATH,
    WORKING_CRS,
)
from modules.heat_scoring import calculate_heat_scores
from modules.road_network import get_pedestrian_network
from modules.routing import astar_routing, dijkstra_routing
from modules.satellite_processing import read_raster
from scripts.benchmark import sample_od_pairs

WEIGHT_SETTINGS: List[Tuple[str, float, float]] = [
    ("LST-Dominant (0.9 / 0.1)", 0.9, 0.1),
    ("Default Balanced (0.7 / 0.3)", 0.7, 0.3),
    ("Vegetation-Heavy (0.5 / 0.5)", 0.5, 0.5),
]


def _edge_set(path: List[int]) -> set:
    return set(zip(path[:-1], path[1:]))


def run_sensitivity_analysis(lambda_val: float = 2.0, num_pairs: int = 40) -> Dict:
    """Run weight sensitivity analysis across 3 (w1, w2) settings and save plots."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    G = get_pedestrian_network(DEFAULT_BBOX, use_cache=True)
    lst_path = REAL_LST_PATH if REAL_LST_PATH.exists() else DEMO_LST_PATH
    ndvi_path = REAL_NDVI_PATH if REAL_NDVI_PATH.exists() else DEMO_NDVI_PATH
    lst_info = read_raster(lst_path, target_crs=WORKING_CRS)
    ndvi_info = read_raster(ndvi_path, target_crs=WORKING_CRS)

    od_pairs = sample_od_pairs(G, num_pairs=num_pairs, min_dist_m=1000.0, max_dist_m=2500.0, seed=42)

    # Shortest baselines
    shortest_paths = {}
    for idx, (u, v, _) in enumerate(od_pairs):
        shortest_paths[idx] = dijkstra_routing(G, u, v, weight="length")

    # Compute default (0.7, 0.3) paths first for Jaccard route-similarity comparison
    G = calculate_heat_scores(G, lst_info, ndvi_info, lambda_weight=lambda_val, w_lst=0.7, w_ndvi=0.3)
    default_edge_sets = {}
    for idx, (u, v, _) in enumerate(od_pairs):
        res = astar_routing(G, u, v, weight="heat_cost")
        default_edge_sets[idx] = _edge_set(res["path"])

    # Also generate the 3-panel spatial heatmap overview on the default graph
    _plot_spatial_heatmaps(G, lst_info, ndvi_info)

    summary_rows = []
    for label, w1, w2 in WEIGHT_SETTINGS:
        G = calculate_heat_scores(G, lst_info, ndvi_info, lambda_weight=lambda_val, w_lst=w1, w_ndvi=w2)
        detours = []
        exp_reds = []
        avg_heats = []
        exposures = []
        jaccards = []

        for idx, (u, v, _) in enumerate(od_pairs):
            s_res = dijkstra_routing(G, u, v, weight="length")
            h_res = astar_routing(G, u, v, weight="heat_cost")
            s_dist = s_res["total_distance"]
            h_dist = h_res["total_distance"]
            s_exp = s_res["route_heat_exposure"]
            h_exp = h_res["route_heat_exposure"]

            detour = (h_dist - s_dist) / s_dist * 100.0 if s_dist > 0 else 0.0
            exp_red = (s_exp - h_exp) / s_exp * 100.0 if s_exp > 0 else 0.0

            e_cur = _edge_set(h_res["path"])
            e_def = default_edge_sets[idx]
            union = len(e_cur | e_def)
            jaccard = (len(e_cur & e_def) / union * 100.0) if union > 0 else 100.0

            detours.append(detour)
            exp_reds.append(exp_red)
            avg_heats.append(h_res["avg_heat_score"])
            exposures.append(h_exp)
            jaccards.append(jaccard)

        summary_rows.append(
            {
                "setting": label,
                "w1_lst": w1,
                "w2_ndvi": w2,
                "mean_detour_pct": round(float(np.mean(detours)), 2),
                "mean_exposure_reduction_pct": round(float(np.mean(exp_reds)), 2),
                "mean_avg_heat_score": round(float(np.mean(avg_heats)), 4),
                "mean_route_exposure": round(float(np.mean(exposures)), 1),
                "route_overlap_vs_default_pct": round(float(np.mean(jaccards)), 1),
            }
        )

    df_sens = pd.DataFrame(summary_rows)
    _plot_sensitivity_chart(df_sens, lambda_val=lambda_val)

    out_summary = {"lambda": lambda_val, "num_pairs": num_pairs, "results": summary_rows}
    with open(OUTPUTS_DIR / "sensitivity_summary.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    return out_summary


def _plot_sensitivity_chart(df_sens: pd.DataFrame, lambda_val: float) -> None:
    """Save grouped bar sensitivity comparison chart to outputs/sensitivity.png."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    labels = ["0.9 / 0.1\n(LST-Dom)", "0.7 / 0.3\n(Default)", "0.5 / 0.5\n(Veg-Heavy)"]
    colors = ["#e76f51", "#2a9d8f", "#264653"]

    axes[0].bar(labels, df_sens["mean_detour_pct"], color=colors)
    axes[0].set_title("Mean Distance Detour (%)")
    axes[0].set_ylabel("Detour vs Shortest (%)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(labels, df_sens["mean_exposure_reduction_pct"], color=colors)
    axes[1].set_title("Mean Heat Exposure Reduction (%)")
    axes[1].set_ylabel("Exposure Reduction (%)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    axes[2].bar(labels, df_sens["route_overlap_vs_default_pct"], color=colors)
    axes[2].set_title("Edge Overlap vs Default (0.7/0.3)")
    axes[2].set_ylabel("Jaccard Similarity (%)")
    axes[2].set_ylim(0, 108)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(f"Heat Score Weight Sensitivity Analysis (λ = {lambda_val:g}, n = 40 OD Pairs)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(SENSITIVITY_PNG_PATH, dpi=180)
    plt.close(fig)


def _plot_spatial_heatmaps(G, lst_info: Dict, ndvi_info: Dict) -> None:
    """Generate 3-panel spatial figure: LST (°C), NDVI, and OSM Network Edge Heat Score."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    # 1. LST Raster
    lst_data = lst_info["data"]
    west, south, east, north = lst_info["bounds"]
    im0 = axes[0].imshow(
        lst_data,
        cmap="turbo",
        extent=[west, east, south, north],
        vmin=np.nanpercentile(lst_data, 2),
        vmax=np.nanpercentile(lst_data, 98),
    )
    axes[0].set_title("Landsat-9 LST (°C) — EPSG:32643")
    axes[0].set_xlabel("UTM Easting (m)")
    axes[0].set_ylabel("UTM Northing (m)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="°C")

    # 2. NDVI Raster
    ndvi_data = ndvi_info["data"]
    im1 = axes[1].imshow(
        ndvi_data,
        cmap="YlGn",
        extent=ndvi_info["bounds"][0:1] + ndvi_info["bounds"][2:3] + ndvi_info["bounds"][1:2] + ndvi_info["bounds"][3:4],
        vmin=-0.1,
        vmax=0.7,
    )
    axes[1].set_title("Sentinel-2 NDVI — EPSG:32643")
    axes[1].set_xlabel("UTM Easting (m)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="NDVI")

    # 3. Road Network Edge Heat Score
    segments = []
    scores = []
    for _, _, data in G.edges(data=True):
        geom = data.get("geometry")
        if geom is not None:
            segments.append(list(geom.coords))
            scores.append(float(data.get("heat_score", 0.5)))

    lc = LineCollection(segments, array=np.array(scores), cmap="YlOrRd", linewidths=1.1)
    lc.set_clim(0.0, 1.0)
    axes[2].add_collection(lc)
    axes[2].set_xlim(west, east)
    axes[2].set_ylim(south, north)
    axes[2].set_aspect("equal")
    axes[2].set_title("OSM Edge Heat Score (0.7 LST + 0.3 [1-NDVI])")
    axes[2].set_xlabel("UTM Easting (m)")
    plt.colorbar(lc, ax=axes[2], fraction=0.046, pad=0.04, label="HeatScore [0-1]")

    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "maps_lst_ndvi_heat.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    res = run_sensitivity_analysis(lambda_val=2.0, num_pairs=40)
    print("=== HEAT SCORE WEIGHT SENSITIVITY ANALYSIS ===")
    print(pd.DataFrame(res["results"]).to_string(index=False))
