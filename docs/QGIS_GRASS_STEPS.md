# QGIS & GRASS GIS Reproducibility Guide

This guide documents how to reproduce the **Heat-Aware Pedestrian Route Optimization** geospatial pipeline (NDVI, Landsat LST scaling, clipping, reprojection, and raster-to-edge sampling) in **QGIS 3.x** and **GRASS GIS 8.x**, and how to assemble a `.qgz` project for your presentation.

---

## 1. QGIS Desktop Step-by-Step Workflow

### Step A: Set Project CRS
1. Open **QGIS Desktop** $\rightarrow$ **Project** $\rightarrow$ **Properties...** $\rightarrow$ **CRS**.
2. Filter for `32643`, select **WGS 84 / UTM zone 43N (`EPSG:32643`)**, click **Apply** and **OK**.

### Step B: Load & Clip Satellite Bands to HSR Layout
1. **Layer** $\rightarrow$ **Add Layer** $\rightarrow$ **Add Raster Layer...** and load:
   - `data/raw/landsat_ST_B10_raw.tif` (Landsat 9 Band 10 DN)
   - `data/raw/sentinel2_B04_raw.tif` (Sentinel-2 Red)
   - `data/raw/sentinel2_B08_raw.tif` (Sentinel-2 NIR)
2. To clip to the study area (`west=77.6300, south=12.9020, east=77.6620, north=12.9280`):
   - **Raster** $\rightarrow$ **Extraction** $\rightarrow$ **Clip Raster by Extent...**
   - Under **Clipping extent**, click the dropdown $\rightarrow$ **Use Map Canvas Extent** or enter `77.6300,77.6620,12.9020,12.9280 [EPSG:4326]`.
   - Click **Run**.

### Step C: Reproject to Common Grid (`EPSG:32643`, 10 m)
1. **Raster** $\rightarrow$ **Projections** $\rightarrow$ **Warp (Reproject)...**
2. **Input layer**: clipped raster.
3. **Target CRS**: `EPSG:32643 - WGS 84 / UTM zone 43N`.
4. **Resampling method to use**: **Bilinear** (use **Nearest neighbour** for `QA_PIXEL` or `SCL` masks).
5. **Output file resolution in target georeferenced units**: `10.0`.
6. Click **Run**.

### Step D: Compute Sentinel-2 NDVI in QGIS Raster Calculator
1. Open **Raster** $\rightarrow$ **Raster Calculator...**
2. Enter the expression (adjust layer names as loaded):
   ```
   ("sentinel2_B08@1" - "sentinel2_B04@1") / ("sentinel2_B08@1" + "sentinel2_B04@1")
   ```
   *(Since reflectance = `DN / 10000`, the `10000` factor cancels out in the ratio).*
3. Set **Output layer** to `data/processed/ndvi_qgis.tif` and **Output CRS** to `EPSG:32643`. Click **OK**.

### Step E: Compute Landsat Level-2 LST (°C) in QGIS Raster Calculator
1. Open **Raster** $\rightarrow$ **Raster Calculator...**
2. Enter the USGS Collection 2 Level-2 scaling formula:
   ```
   ("landsat_ST_B10@1" * 0.00341802 + 149.0) - 273.15
   ```
3. Set **Output layer** to `data/processed/lst_c_qgis.tif` and **Output CRS** to `EPSG:32643`. Click **OK**.

### Step F: Sample Raster Values onto OSM Pedestrian Edges
1. Load `data/processed/edges_heat.gpkg` (or export edges from `hsr_walk.graphml` via GeoPandas).
2. Open **Processing** $\rightarrow$ **Toolbox** (`Ctrl + Alt + T`).
3. Search for **`Sample raster values`** (under *Raster analysis*).
   - Wait: `Sample raster values` operates on **Point** layers! First convert edge midpoints/vertices:
   - Run **Vector** $\rightarrow$ **Geometry Tools** $\rightarrow$ **Centroids...** (or **Processing Toolbox** $\rightarrow$ **Points along geometry** with `Distance = 20 m`) on the street edges.
   - Run **Sample raster values** on the sampled points with `lst_c.tif` (output prefix `lst_`) and again with `ndvi.tif` (output prefix `ndvi_`).
   - Aggregate back to edges using **Join attributes by location (summary)** (`Mean`) on `u, v` edge IDs.
   - Alternatively, open our pre-computed `data/processed/edges_heat.gpkg` directly, which already contains `heat_score`, `ndvi_score`, `raw_lst`, and `length`!

---

## 2. GRASS GIS 8.x Reproducibility Commands

Run these commands inside a GRASS location configured with **EPSG:32643** (`grass --text -c EPSG:32643 ./grass_hsr`):

```bash
# 1. Import raw rasters
r.in.gdal input=data/raw/landsat_ST_B10_raw.tif output=st_b10_raw
r.in.gdal input=data/raw/landsat_QA_PIXEL_raw.tif output=qa_pixel
r.in.gdal input=data/raw/sentinel2_B04_raw.tif output=s2_b04
r.in.gdal input=data/raw/sentinel2_B08_raw.tif output=s2_b08
r.in.gdal input=data/raw/sentinel2_SCL_raw.tif output=s2_scl

# 2. Set computational region to HSR Layout at 10 m UTM resolution
g.region n=1430600 s=1427680 e=788900 w=785390 res=10 -p

# 3. Derive Landsat Level-2 LST (Celsius), masking DN==0
r.mapcalc "lst_c = if(st_b10_raw > 0, (st_b10_raw * 0.00341802 + 149.0) - 273.15, null())"

# 4. Derive Sentinel-2 NDVI, masking SCL cloud/shadow classes (0,1,2,3,8,9,10)
r.mapcalc "ndvi = if(s2_scl == 4 || s2_scl == 5 || s2_scl == 6 || s2_scl == 7, (float(s2_b08) - float(s2_b04)) / (float(s2_b08) + float(s2_b04)), null())"

# 5. Import OSM edges GeoPackage & sample raster statistics onto segments
v.import input=data/processed/edges_heat.gpkg output=hsr_edges
v.to.points input=hsr_edges output=hsr_edge_pts dmax=20
v.what.rast map=hsr_edge_pts raster=lst_c column=qgis_lst
v.what.rast map=hsr_edge_pts raster=ndvi column=qgis_ndvi
```

---

## 3. QGIS Project (`.qgz`) Layer & Styling Setup Guide

This workflow is reproducible in QGIS Desktop (optionally save as `docs/hsr_heat_routing.qgz`) with the following layer order (top to bottom) and symbology:

| Order | Layer File | Geometry / Type | Symbology & Color Ramp |
| :---: | :--- | :--- | :--- |
| 1 | `data/processed/edges_heat.gpkg` | LineString (`EPSG:32643`) | **Graduated** on `heat_score` (5 classes, Quantile / Equal Interval), Color ramp: **YlOrRd**, Width: `0.6 mm` |
| 2 | `data/processed/hsr_parks.geojson` | Polygon (`EPSG:4326`) | Simple Fill `#2d6a4f`, Opacity `45%`, Stroke `#1b4332` `0.4 mm` |
| 3 | `data/processed/hsr_water.geojson` | Polygon (`EPSG:4326`) | Simple Fill `#0077b6`, Opacity `55%`, Stroke `#03045e` `0.4 mm` |
| 4 | `data/processed/lst_c.tif` | Raster (`EPSG:32643`) | **Singleband pseudocolor**, Color ramp: **Turbo**, Min `30°C` / Max `44°C`, Layer Opacity `65%` |
| 5 | `data/processed/ndvi.tif` | Raster (`EPSG:32643`) | **Singleband pseudocolor**, Color ramp: **YlGn**, Min `-0.1` / Max `0.7`, Layer Opacity `65%` |
| 6 | *OpenStreetMap* (XYZ Tiles) | Basemap | Browser Panel $\rightarrow$ **XYZ Tiles** $\rightarrow$ **OpenStreetMap** |

---

## 4. Presentation Screenshots Checklist

Prepare these screenshots for your project report and viva slides:
- [ ] **Screenshot 1:** QGIS canvas showing `lst_c.tif` (Turbo heat ramp) over HSR Layout with Agara Lake cool spot clearly visible.
- [ ] **Screenshot 2:** QGIS canvas showing `ndvi.tif` (YlGn green ramp) highlighting Sector parks and tree-lined avenues.
- [ ] **Screenshot 3:** QGIS canvas showing `edges_heat.gpkg` styled by `heat_score` (`YlOrRd`) zoomed into Sector 1 / 27th Main vs Sector 2 Park.
- [ ] **Screenshot 4:** Attribute table of `edges_heat.gpkg` displaying `u`, `v`, `length`, `heat_score`, `ndvi_score`, `raw_lst`.
- [ ] **Screenshot 5:** Streamlit Dashboard Tab 1 (Interactive GIS Map) (Interactive Folium Map) showing Shortest (red dashed) vs Heat-Aware (green solid) route.
- [ ] **Screenshot 6:** Streamlit Dashboard the offline benchmark (`outputs/benchmark.csv`) (Multi-Pair Benchmark boxplots: Dijkstra vs A* across $\lambda \in \{0, 0.5, 1, 2, 5\}$).
