# Heat-Aware Pedestrian Route Optimization Using GIS and Open Geospatial Data

An open-source GIS web application for urban active mobility and thermal resilience in **HSR Layout, Bengaluru, Karnataka, India**. It integrates **Landsat 8/9 Land Surface Temperature (LST)**, **Sentinel-2 NDVI**, and **OpenStreetMap (OSM)** pedestrian networks to compare conventional shortest-distance routing against heat-aware routing, while benchmarking **Dijkstra's Algorithm** and **A\* Search** on identical graph weights.

Repository: `https://github.com/kp-0705/Heat-Aware-Pedestrian-Route-Optimization-Using-GIS`

---

## 1. Data Sources (Real Satellite & OSM vs. Demo Fallback)

This project cleanly separates **real geospatial observations** from **illustrative offline demo fallbacks**:

1. **Real Satellite Data (Default when `data/processed/lst_c.tif` exists):**
   - **Landsat 9 C2 L2** (`LC09_L2SP_144051_20250422_02_T1`, **2025-04-22**, `1.33%` cloud): `ST_B10` (`lwir11`) + `QA_PIXEL` cloud/shadow masking, 30 m native resolution bilinearly resampled to the 10 m `EPSG:32643` working grid (`min = 30.20 °C`, `mean = 38.29 °C`, `max = 44.14 °C`).
   - **Sentinel-2C L2A** (`S2C_MSIL2A_20250422T050711_R019_T43PGQ_20250422T102513`, **2025-04-22**, `0.40%` cloud): `B04` (Red), `B08` (NIR), and `SCL` cloud/shadow masking at 10 m resolution (`min = -0.2403`, `mean = 0.2069`, `max = 0.7005`).
   - **Observed LST–NDVI Correlation:** Pearson $r = -0.3720$ (confirming vegetative cooling).
2. **Real OpenStreetMap Pedestrian Network (`data/processed/hsr_walk.graphml`):**
   - Walkable road network (`2,368` nodes, `6,446` edges) built with `osmnx.graph_from_bbox(network_type="walk")` and projected to `EPSG:32643`, plus **52 parks/gardens** (`hsr_parks.geojson`) and **26 water polygons** (`hsr_water.geojson`).
3. **Offline Demo Fallback (Clearly Labelled `DEMO` in Code and UI):**
   - Synthetic illustrative rasters (`data/sample/lst_demo.tif`, `ndvi_demo.tif`) and synthetic `12x10` grid (`data/sample/hsr_pedestrian_sample.graphml`) are used **only** when explicitly selected or when offline/missing data prevents loading real files.

---

## 2. Methods & Mathematical Formulations

### 2.1 Sentinel-2 NDVI & Cloud Masking (`modules/real_data.py`)
$$\text{Reflectance} = \frac{\text{DN}}{10000}, \qquad \text{NDVI} = \frac{\text{B08} - \text{B04}}{\text{B08} + \text{B04}} \in [-1, 1]$$
Pixels where `B04 == 0`, `B08 == 0`, or Scene Classification Layer `SCL` $\in \{0, 1, 2, 3, 8, 9, 10\}$ (no-data, saturated, shadows, clouds, cirrus) are masked to `NaN`.

### 2.2 Landsat Land Surface Temperature (`modules/real_data.py`)
- **(a) Collection 2 Level-2 Product (`compute_lst_level2`):**
  $$T_K = \text{DN} \times 0.00341802 + 149.0, \qquad T_C = T_K - 273.15$$
  Invalid fill (`DN == 0`) and `QA_PIXEL` bits 0–4 (fill, dilated cloud, cirrus, cloud, cloud shadow) are masked to `NaN`.
- **(b) Manual Radiative Transfer Chain (`compute_lst_manual_chain`, for demonstration):**
  1. TOA Radiance: $L_\lambda = M_L \cdot Q_{\text{cal}} + A_L$
  2. Brightness Temperature: $T_B = \frac{K_2}{\ln(K_1 / L_\lambda + 1)}$
  3. Fractional Vegetation Cover: $P_v = \text{clip}\!\left(\left(\frac{\text{NDVI} - \text{NDVI}_{\text{soil}}}{\text{NDVI}_{\text{veg}} - \text{NDVI}_{\text{soil}}}\right)^2, 0, 1\right)$
  4. Surface Emissivity: $\varepsilon = 0.004 \cdot P_v + 0.986$
  5. Emissivity-Corrected LST: $\text{LST}_C = \frac{T_B}{1 + \left(\frac{\lambda_{\text{eff}} T_B}{\rho}\right)\ln(\varepsilon)} - 273.15$ ($\rho = 1.438\times 10^{-2}\,\text{m}\cdot\text{K}$)

### 2.3 Configurable Heat Score & Sensitivity (`modules/heat_scoring.py`, `scripts/sensitivity.py`)
Both `LST` and `NDVI` are normalized to $[0, 1]$ using **2nd–98th percentile clipping** (`normalize_raster`). For each road segment:
$$\text{HeatScore}(e) = w_1 \cdot \text{LST}_{\text{norm}}(e) + w_2 \cdot \bigl(1 - \text{NDVI}_{\text{norm}}(e)\bigr), \qquad (w_1 = 0.7,\; w_2 = 0.3\text{ default})$$

Weight sensitivity across 40 OD pairs at $\lambda = 2.0$ (`outputs/sensitivity.png`):
| Weight Setting ($w_1 / w_2$) | Mean Detour (%) | Exposure Reduction (%) | Route Overlap vs. Default |
| :--- | :---: | :---: | :---: |
| LST-Dominant (`0.9 / 0.1`) | 0.94% | 3.70% | 85.2% |
| **Default Balanced (`0.7 / 0.3`)** | **1.39%** | **4.77%** | **100.0%** |
| Vegetation-Heavy (`0.5 / 0.5`) | 1.75% | 6.26% | 88.8% |

### 2.4 Edge Cost, Route Heat Exposure & A\* Admissibility (`modules/routing.py`)
$$\text{Cost}(e) = \text{Length}(e) \times \bigl(1 + \lambda \cdot \text{HeatScore}(e)\bigr), \qquad \text{Route Heat Exposure} = \sum_{e \in P} \text{Length}(e) \cdot \text{HeatScore}(e)$$

**Admissibility Argument & Projection Caveat:**  
A\* uses $h(u) = 0.999 \cdot \sqrt{(x_u - x_{\text{target}})^2 + (y_u - y_{\text{target}})^2}$ in projected `EPSG:32643` UTM metres. Previously, when edge lengths used WGS84 great-circle haversine distances while $h(u)$ used UTM Euclidean distances, UTM projection scale distortion caused $h(u)$ to occasionally exceed edge length at $\lambda = 0$, breaking admissibility. Computing both edge lengths and $h(u)$ in the same projected `EPSG:32643` Euclidean metric—with a $0.999$ floating-point safety margin—guarantees $h(u) \le c^*(u)$ and $|C_{\text{Dijkstra}} - C_{A^*}| < 10^{-6}$ across all tested $\lambda \in \{0, 0.5, 1, 2.5, 5\}$.

---

## 3. Installation & Usage

```powershell
# 1. Install dependencies
py -m pip install -r requirements.txt

# 2. (Optional) Re-fetch & process real Landsat-9 + Sentinel-2 rasters via Planetary Computer STAC
py scripts/prepare_real_data.py

# 3. (Optional) Re-run 120-pair benchmark & weight sensitivity analysis
py scripts/benchmark.py
py scripts/sensitivity.py

# 4. (Optional) Export scored edges GeoPackage for QGIS
py scripts/export_qgis_gpkg.py

# 5. Launch the Streamlit application
py -m streamlit run app.py
```

On Windows, you can also double-click `run.bat` or run `.\run.ps1`.

---

## 4. Benchmark Summary (120 OD Pairs × 5 λ Settings, 5 Repeats)

Generated by `scripts/benchmark.py` (`outputs/benchmark.csv`):
- **Overall Mean Speedup (A\* vs. Dijkstra):** `1.47x` (`44.6%` mean node pruning) with `< 1e-6` cost parity.
- **Effect of $\lambda$:** At $\lambda = 0$, A\* prunes `69.92%` of nodes (`2.36x` speedup). At $\lambda = 5$, pruning drops to `19.50%` (`0.90x`) because the pure-distance heuristic $h(n) = 0.999\,d_{\text{UTM}}(n)$ becomes a smaller fraction of the heat-inflated edge costs $\text{Distance} \times (1 + 5\,\text{HeatScore})$.

---

## 5. Limitations

1. **Single-Date Snapshot:** Satellite observations reflect a single morning overpass (`2025-04-22`, ~10:30 AM local time) and do not capture diurnal heating cycles.
2. **Spatial Resolution:** Landsat TIRS Band 10 has a native **30 m** thermal pixel resolution (resampled to 10 m), which smooths narrow sidewalks and small street trees.
3. **Skin vs. Air Temperature:** Landsat LST measures radiometric ground/roof skin temperature, **not** 2 m ambient air temperature, Mean Radiant Temperature (MRT), or physiological thermal comfort (PET/UTCI).
4. **No Building Shade or Time-of-Day Geometry:** 3D urban canyon shadow casting, wind corridors, and solar azimuth/elevation changes across the day are not modeled.

---

## 6. Project Structure

```
GIS/
├── app.py                              # 3-tab Streamlit + Folium dashboard (Interactive GIS Map, Route Optimization, Results)
├── requirements.txt                    # Open-source Python dependencies
├── README.md                           # Project documentation
├── verify_pipeline.py                  # Full end-to-end verification script
├── run.bat / run.ps1                   # Windows launchers
├── modules/
│   ├── data_loader.py                  # Study area BBox, landmarks, file paths
│   ├── real_data.py                    # Planetary Computer STAC + LST/NDVI derivation
│   ├── satellite_processing.py         # Rasterio I/O, DN auto-scaling, reprojection
│   ├── road_network.py                 # Real OSM walk network (EPSG:32643) & amenities
│   ├── heat_scoring.py                 # Configurable linear scoring & GPKG export
│   ├── routing.py                      # Instrumented Dijkstra & A* + route exposure
│   ├── evaluation.py                   # Experiment A/B metrics & narrative generator
│   └── visualization.py                # Folium maps & Plotly interactive charts
├── scripts/
│   ├── prepare_real_data.py            # CLI to download & align Landsat + Sentinel-2
│   ├── benchmark.py                    # 120-pair Dijkstra vs A* benchmark
│   ├── sensitivity.py                  # 3-weight sensitivity analysis & spatial maps
│   └── export_qgis_gpkg.py             # Export data/processed/edges_heat.gpkg
├── docs/
│   ├── QGIS_GRASS_STEPS.md             # QGIS & GRASS GIS reproducibility guide
│   └── PHASE_REPORT.md                 # Phase-by-phase engineering report & viva Q&A
├── data/
│   ├── raw/                            # Local raw satellite GeoTIFF fallback
│   ├── processed/                      # lst_c.tif, ndvi.tif, hsr_walk.graphml, edges_heat.gpkg
│   └── sample/                         # Clearly labelled synthetic DEMO fallback files
├── outputs/                            # benchmark.csv, boxplots, sensitivity.png, heatmaps
└── tests/
    └── test_routing.py                 # 13 pytest tests (including 200-pair parity)
```

---

## 7. Running Tests & End-to-End Verification

```powershell
py -m pytest -v
py verify_pipeline.py
```

For QGIS and GRASS GIS reproduction steps, see [docs/QGIS_GRASS_STEPS.md](docs/QGIS_GRASS_STEPS.md). For full empirical results and viva Q&A, see [docs/PHASE_REPORT.md](docs/PHASE_REPORT.md).

## Satellite LST Method & Limitations
- **LST Derivation:** The active pipeline uses the **USGS Landsat 9 Level-2 `ST_B10` surface temperature product** (scaled via `0.00341802 * DN + 149.0 - 273.15` °C, with `QA_PIXEL` cloud/water masking), rather than the manual radiative-transfer chain (kept in `modules/real_data.py` for reference).
- **Shade & Solar Exposure Limitation:** Building-cast shadows and tree-canopy solar angle/time-of-day shading are **not** explicitly modelled; instead, vegetation density (Sentinel-2 NDVI) and proximity to OSM parks/water bodies (`w_cool`) serve as thermal-comfort proxies.

## Related Work
1. **CoolWalks (2025)** — Informs the multi-criteria edge-cost formulation `Cost = L * (1 + λ * HeatScore)` that trades off walking detour against thermal exposure.
2. **Mitigating Heat Stress by Reducing Solar Exposure (2025)** — Motivates prioritizing vegetated/park-adjacent corridors and explicitly noting solar/shade modelling as future work.
3. **Urban Heat Island Linkages with Landscape Morphology (2025)** — Supports combining Landsat LST with Sentinel-2 NDVI and urban green/blue infrastructure (parks and Agara Lake) to capture micro-scale UHI gradients.
