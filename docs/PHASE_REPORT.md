# Phase Report: Heat-Aware Pedestrian Route Optimization (HSR Layout, Bengaluru)

## 1. Phase-by-Phase Engineering Summary & Observed Numbers

### Task 1: Real Satellite Data Pipeline (`modules/real_data.py`, `scripts/prepare_real_data.py`)
- **What was done:** Implemented Planetary Computer STAC acquisition (`pystac-client`, `planetary-computer`) with `data/raw/` local fallback, Sentinel-2 `SCL` cloud/shadow masking, Landsat Level-2 `ST_B10` scaling + `QA_PIXEL` masking, a documented manual radiative transfer chain (`radiance -> brightness temperature -> Pv -> emissivity -> LST`), common `EPSG:32643` 10 m grid alignment, and auto-DN detection + reprojection in `read_raster()` and `app.py`.
- **Formulas & Parameters:**
  - $\text{NDVI} = (\text{B08} - \text{B04}) / (\text{B08} + \text{B04})$ on `DN / 10000`, masking `SCL` $\in \{0,1,2,3,8,9,10\}$.
  - $\text{LST}_C = (\text{DN} \times 0.00341802 + 149.0) - 273.15$, masking `DN == 0` and `QA_PIXEL` bits 0–4.
- **Actual Numbers Obtained:**
  - Landsat 9: `LC09_L2SP_144051_20250422_02_T1` (2025-04-22, `1.33%` cloud) $\rightarrow$ LST `min = 30.20 °C`, `mean = 38.29 °C`, `max = 44.14 °C`.
  - Sentinel-2C: `S2C_MSIL2A_20250422T050711_R019_T43PGQ_20250422T102513` (2025-04-22, `0.40%` cloud) $\rightarrow$ NDVI `min = -0.2403`, `mean = 0.2069`, `max = 0.7005`.
  - LST vs. NDVI Pearson correlation: $r = -0.3720$.

### Task 2: Real OSM Network & Amenities (`modules/road_network.py`)
- **What was done:** Replaced the default synthetic 12×10 grid with the real OpenStreetMap walkable network via `osmnx.graph_from_bbox(network_type="walk")` projected to `EPSG:32643` (`data/processed/hsr_walk.graphml`), fetched real OSM parks/gardens and water bodies (`hsr_parks.geojson`, `hsr_water.geojson`), and replaced the $O(n)$ degree-space `find_nearest_node` loop with `osmnx.distance.nearest_nodes()` on the projected graph.
- **Actual Numbers Obtained:** `2,368` nodes, `6,446` edges in `EPSG:32643`; `52` OSM park/garden polygons; `26` OSM water polygons.
- **Fallback Note:** `overpass-api.de` timed out during live parks/water queries, so the Overpass mirror `https://maps.mail.ru/osm/tools/overpass/api/interpreter` was used to populate `hsr_parks.geojson` and `hsr_water.geojson`, while keeping the synthetic grid strictly as a labelled offline fallback.

### Task 3: A\* Heuristic Admissibility Fix (`modules/routing.py`, `tests/test_routing.py`)
- **What was done:** Unified edge lengths and the A\* heuristic onto the exact same `EPSG:32643` Euclidean metric (`data["length"] = max(geom.length, straight_utm)`), applied a `0.999` safety factor in `heuristic_straight_line_utm()`, and removed premature 2-decimal cost rounding in `extract_path_metrics()`.
- **Actual Numbers Obtained:** Across **200 random OD pairs × 5 $\lambda$ values** (`1,000` paired runs), `|cost_dijkstra - cost_astar| < 1e-6` passed 100% of the time (`test_astar_dijkstra_exact_parity_200_random_od_pairs PASSED`).

### Task 4: Multi-Pair Research Benchmark (`scripts/benchmark.py`, `app.py` the offline benchmark (`outputs/benchmark.csv`))
- **What was done:** Benchmarked 120 random OD pairs (1.0–2.5 km apart) across $\lambda \in \{0, 0.5, 1, 2, 5\}$ with 5 `time.perf_counter()` repeats each; generated `outputs/benchmark.csv`, boxplots, trade-off scatter, and exposed the multi-pair benchmark in the offline benchmark (`outputs/benchmark.csv`).
- **Actual Numbers Obtained:**
  - $\lambda = 0.0$: Dijkstra `5.500 ms` (`1497.8` nodes) vs. A\* `2.802 ms` (`467.0` nodes) $\rightarrow$ `2.36x` speedup, `69.92%` pruning.
  - $\lambda = 0.5$: `1.61x` speedup, `54.48%` pruning, `0.35%` detour, `2.98%` exposure reduction.
  - $\lambda = 1.0$: `1.34x` speedup, `45.26%` pruning, `0.56%` detour, `3.44%` exposure reduction.
  - $\lambda = 2.0$: `1.12x` speedup, `34.07%` pruning, `1.31%` detour, `4.38%` exposure reduction.
  - $\lambda = 5.0$: `0.90x` speedup, `19.50%` pruning, `2.32%` detour, `4.87%` exposure reduction.
  - Overall mean speedup: **`1.47x`**, overall node pruning: **`44.6%`**.

### Task 5: Configurable Heat Score & Sensitivity (`modules/heat_scoring.py`, `scripts/sensitivity.py`)
- **What was done:** Replaced the hardcoded multiplicative formula with configurable `HeatScore = w1 * LST_norm + w2 * (1 - NDVI_norm)` (default `0.7 / 0.3`, 2nd–98th percentile normalization), added `route_heat_exposure = sum(length_i * heat_i)`, and generated `outputs/sensitivity.png` and `outputs/maps_lst_ndvi_heat.png`.
- **Actual Numbers Obtained ($\lambda = 2.0$, 40 OD pairs):**
  - `0.9 / 0.1`: `0.94%` detour, `3.70%` exposure reduction, `85.2%` overlap with default.
  - `0.7 / 0.3`: `1.39%` detour, `4.77%` exposure reduction, `100.0%` overlap.
  - `0.5 / 0.5`: `1.75%` detour, `6.26%` exposure reduction, `88.8%` overlap.

### Task 6: QGIS / GRASS Reproducibility (`docs/QGIS_GRASS_STEPS.md`, `scripts/export_qgis_gpkg.py`)
- **What was done:** Exported `data/processed/edges_heat.gpkg` (`6,446` edges with `heat_score`, `ndvi_score`, `raw_lst`, `length`) and wrote exact QGIS click paths, GRASS GIS 8.x commands, `.qgz` layer styling guide, and presentation screenshot checklist.

### Task 7: Cleanup, Documentation & Verification (`README.md`, `verify_pipeline.py`, `.gitignore`)
- **What was done:** Added `data/raw/*` to `.gitignore`, removed any cached artifacts from git tracking, updated `README.md` with Methods, Limitations, and real data citations, and upgraded `verify_pipeline.py` to an end-to-end PASS/FAIL runner.

---

## 2. Viva Questions & Concise Answers

1. **Q: Why did you project the graph and rasters to `EPSG:32643`?**  
   *A:* `EPSG:32643` (UTM Zone 43N) gives coordinates in metres for Bengaluru, allowing exact Euclidean edge lengths and an admissible straight-line heuristic for A\*.
2. **Q: Why did A\* and Dijkstra differ at $\lambda = 0$ before your fix?**  
   *A:* Haversine/WGS84 edge lengths and UTM straight-line distances use different metrics; UTM scale distortion caused $h(u)$ to slightly exceed edge length on rare edges. Using projected lengths + `0.999 * d_UTM` fixed this (`< 1e-6` across 200 pairs).
3. **Q: Why does A\*'s speedup drop from `2.36x` at $\lambda=0$ to `0.90x` at $\lambda=5$?**  
   *A:* Edge costs grow by $(1 + \lambda \cdot \text{HeatScore})$, while $h(n)$ remains pure physical distance, making $h(n)$ a looser lower bound at high $\lambda$ so A\* expands more nodes.
4. **Q: How do you handle clouds in Landsat and Sentinel-2?**  
   *A:* We mask `QA_PIXEL` bits 0–4 on Landsat C2 L2 and `SCL` classes `{0,1,2,3,8,9,10}` on Sentinel-2 L2A before resampling/compositing.
5. **Q: What does the negative Pearson correlation ($r = -0.372$) prove?**  
   *A:* Higher vegetation density (NDVI) corresponds to lower surface temperature (LST) across HSR Layout, validating the urban cooling assumption.
6. **Q: Why use `w1 = 0.7, w2 = 0.3` in the heat score?**  
   *A:* Thermal infrared LST directly measures surface heating (`0.7` primary weight), while `(1 - NDVI)` acts as a `0.3` proxy for vegetative shade and evapotranspiration; sensitivity tests show stable routes (`85–89%` overlap).
7. **Q: Is Land Surface Temperature the same as what a pedestrian feels?**  
   *A:* No—LST is radiometric skin temperature of ground surfaces, not 2 m ambient air temperature or physiological comfort (UTCI/PET).
8. **Q: How is QGIS integrated with Python?**  
   *A:* Python exports `lst_c.tif`, `ndvi.tif`, and `edges_heat.gpkg` in `EPSG:32643`, and `docs/QGIS_GRASS_STEPS.md` documents exact QGIS/GRASS steps to reproduce the raster math and edge sampling visually.

---

## 3. Proposal-to-Implementation Checklist

| Proposal Goal | Implementing File(s) & Function(s) | Status |
| :--- | :--- | :---: |
| 1. Derive LST from Landsat 8/9 & NDVI from Sentinel-2 | `modules/real_data.py` (`compute_lst_level2`, `compute_lst_manual_chain`, `compute_ndvi_from_s2`), `scripts/prepare_real_data.py`, `modules/satellite_processing.py` (`read_raster`) | ✅ Complete |
| 2. Integrate with OSM pedestrian network, parks & water | `modules/road_network.py` (`get_pedestrian_network`, `get_parks_and_water`, `find_nearest_node`), `modules/heat_scoring.py` (`calculate_heat_scores`) | ✅ Complete |
| 3. Build heat-aware routing | `modules/heat_scoring.py`, `modules/routing.py` (`dijkstra_routing`, `astar_routing`, `extract_path_metrics`) | ✅ Complete |
| 4. Compare Dijkstra vs A\* | `modules/routing.py`, `scripts/benchmark.py`, `modules/evaluation.py` (`evaluate_experiment_b`), `tests/test_routing.py` | ✅ Complete |
| 5. Interactive system comparing shortest vs heat-aware routes | `app.py` (3-tab Streamlit UI: Interactive GIS Map, Route Optimization, Results), `modules/visualization.py` (`build_folium_map`, `create_tradeoff_chart`) | ✅ Complete |
| 6. Use QGIS and Python | `modules/heat_scoring.py` (`export_edges_geopackage`), `scripts/export_qgis_gpkg.py`, `docs/QGIS_GRASS_STEPS.md` | ✅ Complete |
