# Heat-Aware Pedestrian Route Optimization Using GIS and Open Geospatial Data

An open-source GIS web application for urban active mobility and thermal resilience. Recommends pedestrian routes in **HSR Layout, Bengaluru, Karnataka, India** by balancing physical walking distance against estimated land surface heat exposure.

Developed with **Python, Streamlit, Folium, OSMnx, NetworkX, GeoPandas, and Rasterio**.

---

## Table of Contents
1. [Project Introduction](#1-project-introduction)
2. [Key Features](#2-key-features)
3. [Technology Stack](#3-technology-stack)
4. [Installation Instructions](#4-installation-instructions)
5. [How to Run the Application](#5-how-to-run-the-application)
6. [How to Obtain Landsat Data](#6-how-to-obtain-landsat-data)
7. [How to Obtain Sentinel-2 Data](#7-how-to-obtain-sentinel-2-data)
8. [How to Load GeoTIFF Files](#8-how-to-load-geotiff-files)
9. [How to Use the Routing Interface](#9-how-to-use-the-routing-interface)
10. [Explanation of Dijkstra and A* Search](#10-explanation-of-dijkstra-and-a-search)
11. [Project Limitations & Scientific Disclaimer](#11-project-limitations--scientific-disclaimer)
12. [Project Structure](#12-project-structure)
13. [Running Unit Tests](#13-running-unit-tests)

---

## 1. Project Introduction

Rapid urbanization and climate change have exacerbated the **Urban Heat Island (UHI)** effect in dense metropolitan centers like Bengaluru. Asphalt roadways, concrete pavements, and lack of canopy shade cause ground surfaces to reach extreme temperatures (often exceeding 40°C during peak midday sun). 

Traditional navigation platforms (such as Google Maps or OpenStreetMap routing) focus exclusively on minimizing physical distance or travel time. As a result, pedestrians—including schoolchildren, senior citizens, and daily commuters—are often directed through high-heat, sun-baked commercial highways.

This project implements a **Heat-Aware Pedestrian Routing System** that:
- Integrates pedestrian infrastructure networks from **OpenStreetMap** via **OSMnx**.
- Samples raster surface temperature and vegetation indices from **Landsat 8/9** and **Sentinel-2**.
- Applies a mathematical thermal cost function to edge traversal:
  $$\text{Cost} = \text{Distance} \times (1 + \lambda \times \text{HeatScore})$$
- Computes both conventional shortest-distance routes and heat-mitigating routes.
- Empirically benchmarks **Dijkstra's Algorithm** against **A\* Search** with an admissible projected UTM straight-line heuristic.

### Study Area: HSR Layout, Bengaluru
- **Bounding Coordinates:** North: `12.9280°N`, South: `12.9020°N`, East: `77.6620°E`, West: `77.6300°E`.
- **Projected CRS:** EPSG 32643 (WGS 84 / UTM Zone 43N).
- **Features Included:** 7 residential sectors, 27th Main and Outer Ring Road corridors, Agara Lake water body, and major green neighborhood parks.

---

## 2. Key Features

- **Interactive Multi-Layer GIS Map:** Powered by Folium with toggleable layers for base maps (Light, Dark, OSM), Land Surface Temperature (LST) heatmaps, NDVI vegetation canopy, parks, and water bodies.
- **Built-in Demo Mode (Offline-Ready):** Ships with pre-computed, clearly labeled synthetic demo rasters and sample network graph. The application runs immediately without downloading gigabytes of satellite tiles.
- **Custom Satellite Upload Support:** Upload your own Landsat 8/9 Thermal Band (B10) or Sentinel-2 NDVI GeoTIFFs directly through the UI.
- **Dynamic Heat Sensitivity Tuning ($\lambda$):** Adjust heat aversion from $\lambda = 0.0$ (pure shortest distance) to $\lambda = 5.0$ (strong thermal avoidance) via a responsive slider.
- **Rigorous Algorithm Benchmarking:** Side-by-side comparison of Dijkstra and A* measuring exact execution time (ms), expanded graph nodes, and search-space pruning efficiency.
- **Automated Academic Report Generator:** Generates natural language summaries detailing distance detour percentages, heat exposure reductions, and computational trade-offs.

---

## 3. Technology Stack

| Layer | Technology | Version | Purpose |
| :--- | :--- | :--- | :--- |
| **Language** | Python | 3.12+ / 3.13 | Core backend and algorithms |
| **User Interface** | Streamlit | >= 1.30.0 | Reactive interactive web dashboard |
| **Interactive Maps** | Folium & Streamlit-Folium | >= 0.15.0 | Multi-layer Leaflet slippy web map |
| **GIS Vector Processing** | GeoPandas & Shapely | >= 0.14.0 | Spatial geometry, projections, and topology |
| **GIS Raster Processing** | Rasterio & Affine | >= 1.3.9 | GeoTIFF I/O, coordinate sampling, and normalization |
| **Road Network Acquisition** | OSMnx | >= 1.9.0 | Walkable pedestrian network extraction from OpenStreetMap |
| **Graph Algorithms** | NetworkX | >= 3.2.0 | Spatial graph representation, Dijkstra, and A* search |
| **Numerical Computation** | NumPy & Pandas | Latest | Matrix operations, NDVI calculation, and tabular stats |
| **Analytical Visualization** | Plotly & Matplotlib | Latest | Interactive trade-off and performance charts |
| **Testing** | Pytest | >= 8.0.0 | Unit and regression test suite |

---

## 4. Installation Instructions

### Prerequisites
- Python 3.10, 3.11, 3.12, or 3.13 installed.
- Git (optional, for cloning).

### Step 1: Clone or Open the Repository
```bash
git clone https://github.com/your-username/heat-aware-pedestrian-routing.git
cd heat-aware-pedestrian-routing
```
*(Or navigate to `e:\GIS` where the project is installed).*

### Step 2: Create a Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### Quick Command (Using the Windows Python Launcher `py`)
Since Windows may default `python` to an MSYS2 environment that lacks `pip`, use the official launcher **`py`**:

```powershell
# 1. Verify packages
py -c "import numpy; print(numpy.__version__)"

# 2. Install requirements (if needed)
py -m pip install -r requirements.txt

# 3. Launch Streamlit web app
py -m streamlit run app.py
```

---

## 5. How to Run the Application

Launch the Streamlit web dashboard with:

```bash
streamlit run app.py
```

Or on Windows, simply double-click:
```bash
run.bat
```
or run with PowerShell:
```powershell
.\run.ps1
```

Once launched, open your web browser at:
```
http://localhost:8501
```

---

## 6. How to Obtain Landsat Data

To replace the bundled demo raster with genuine satellite observations:

1. Visit the **USGS EarthExplorer** portal: [https://earthexplorer.usgs.gov/](https://earthexplorer.usgs.gov/).
2. Create a free USGS user account.
3. Set your search criteria:
   - **Address/Place:** Enter `HSR Layout, Bengaluru` or coordinate box `12.902, 77.630` to `12.928, 77.662`.
   - **Date Range:** Select cloud-free dry-season months (e.g., February to May).
4. Under **Data Sets**, expand **Landsat** $\rightarrow$ **Landsat Collection 2 Level-2** $\rightarrow$ select **Landsat 8-9 OLI/TIRS C2 L2**.
5. Click **Results**, find a cloud-free scene over Path 144, Row 51 (Bengaluru area).
6. Download the **Surface Temperature (ST)** GeoTIFF product:
   - File format: `*_ST_B10.TIF` (Thermal Infrared Band 10).
7. Apply scale factor if working with raw digital numbers:
   $$\text{LST (°C)} = (\text{Band10} \times 0.00341802 + 149.0) - 273.15$$

---

## 7. How to Obtain Sentinel-2 Data

1. Visit the **Copernicus Data Space Ecosystem**: [https://browser.dataspace.copernicus.eu/](https://browser.dataspace.copernicus.eu/).
2. Search for `HSR Layout, Bengaluru` with cloud cover $< 10\%$.
3. Select **Sentinel-2 Level-2A (Bottom of Atmosphere surface reflectance)**.
4. Download the 10-meter resolution bands:
   - **Band 4 (Red):** `B04_10m.jp2` or `.tif`
   - **Band 8 (Near-Infrared - NIR):** `B08_10m.jp2` or `.tif`
5. Alternatively, export the pre-calculated **NDVI** layer directly from the Copernicus Browser download menu as a GeoTIFF.

---

## 8. How to Load GeoTIFF Files

1. In the application sidebar under **📡 Satellite Data Mode**, select **Upload Custom GeoTIFF**.
2. Upload your downloaded Landsat LST file into the **Upload LST GeoTIFF (.tif)** file uploader.
3. Upload your Sentinel-2 NDVI file into the **Upload NDVI GeoTIFF (.tif)** file uploader.
4. The system will automatically:
   - Validate geographic coordinate bounds and projection using Rasterio.
   - Sample pixel values along all street segments.
   - Switch the UI status badge from `DEMO MODE` to `🛰️ USER SATELLITE MODE ACTIVE`.

---

## 9. How to Use the Routing Interface

1. **Navigate to Tab 3 ("🧭 Route Optimization"):**
   - Select an **Origin Landmark** (e.g., *Sector 1 - BDA Complex*).
   - Select a **Destination Landmark** (e.g., *Sector 4 - Agara Lake Walkway*).
2. **Adjust Heat Sensitivity ($\lambda$) in the Sidebar:**
   - $\lambda = 0.0$: Conventional distance minimization (equivalent to Google Maps).
   - $\lambda = 1.0 - 2.5$: Balanced everyday walk with shaded detours.
   - $\lambda = 3.0 - 5.0$: High thermal penalty; forces routes through parks and tree-lined avenues.
3. **Click "🚀 Calculate Optimal Routes":**
   - The engine computes the shortest route (red dashed line) and heat-aware route (green solid line).
   - Review metrics: Detour distance (+m), detour percentage (+%), and estimated heat exposure reduction (-%).
4. **Inspect Interactive Map (Tab 2):**
   - Pan and zoom the slippy map.
   - Use the top-right layer switcher to view how the heat-aware path avoids red thermal hotspots.
5. **Inspect Algorithm Comparison (Tab 4):**
   - View execution times (ms) and explored nodes count for Dijkstra vs A*.
6. **Review Scientific Report (Tab 5):**
   - Read the automatically synthesized narrative and viva defense talking points.

---

## 10. Explanation of Dijkstra and A* Search

### Edge Cost Function
Both algorithms optimize the identical objective function:
$$\text{Cost}(e) = \text{Length}(e) \times (1 + \lambda \times \text{HeatScore}(e))$$
Where $\text{Length}$ is segment length in metres, $\text{HeatScore} \in [0, 1]$, and $\lambda \ge 0$.

### Dijkstra's Algorithm
- **Principle:** An uninformed priority-queue graph search that expands outward uniformly in all directions from the source node (like expanding wavefront ripples in water).
- **Guarantees:** Always finds the mathematically optimal (lowest cost) path for non-negative edge weights.
- **Drawback:** Expands unnecessary nodes in directions away from the destination.

### A* Search Algorithm
- **Principle:** A guided best-first graph search using the evaluation function:
  $$f(n) = g(n) + h(n)$$
  - $g(n)$: Exact accumulated cost from the start node to node $n$.
  - $h(n)$: Estimated heuristic cost from node $n$ to the target destination.
- **Heuristic Design:** Straight-line Euclidean distance in projected UTM coordinates (metres):
  $$h(u, \text{target}) = \sqrt{(x_u - x_{\text{target}})^2 + (y_u - y_{\text{target}})^2}$$
- **Mathematical Admissibility Proof:**
  1. The minimum possible edge cost per unit distance is $\text{Length} \times (1 + \lambda \times 0) = \text{Length}$.
  2. By Euclidean geometry, straight-line distance is always $\le$ actual walking distance.
  3. Therefore, $h(n) \le \text{actual optimal heat cost } c^*(n)$ always holds.
  4. Because the heuristic never overestimates the true remaining cost, **A\* is mathematically guaranteed to return the exact same optimal path as Dijkstra**, while exploring significantly fewer nodes.

---

## 11. Project Limitations & Scientific Disclaimer

> [!IMPORTANT]
> **Academic GIS Limitations & Scope:**
> 1. **Radiometric vs Ambient Temperature:** Land Surface Temperature (LST) measured by satellite sensors represents the radiometric temperature of the ground surface (asphalt, concrete, rooftop). It is **not identical** to 2m ambient air temperature or human physiological thermal comfort.
> 2. **Temporal Resolution:** Satellite overpasses capture a snapshot in time (e.g., 10:30 AM local time). Diurnal microclimate variations and dynamic cloud shading are not captured in static imagery.
> 3. **Non-Medical Guidance:** This system provides estimated surface-heat exposure minimization for urban planning demonstrations. It does **not** provide medical safety guarantees against heatstroke or dehydration.

---

## 12. Project Structure

```
heat_aware_routing/
├── app.py                      # Main Streamlit interactive web application
├── requirements.txt            # Dependency specification
├── README.md                   # Full academic project documentation
├── run.bat                     # Windows one-click batch launcher
├── run.ps1                     # PowerShell launcher script
│
├── data/
│   ├── sample/                 # Bundled offline sample data
│   │   ├── lst_demo.tif        # Synthetic illustrative LST GeoTIFF
│   │   ├── ndvi_demo.tif       # Synthetic illustrative NDVI GeoTIFF
│   │   └── hsr_pedestrian_sample.graphml # Pre-cached HSR Layout street network
│   └── processed/              # Storage for uploaded user GeoTIFFs
│
├── modules/
│   ├── __init__.py
│   ├── data_loader.py          # Bounding box, presets, and path management
│   ├── satellite_processing.py # Rasterio I/O, NDVI calculation, and colormaps
│   ├── road_network.py         # OSMnx pedestrian network extraction & fallbacks
│   ├── heat_scoring.py         # Road segment raster sampling & cost weighting
│   ├── routing.py              # Dijkstra & A* algorithms with instrumentation
│   ├── evaluation.py           # Trade-off metrics, benchmarks, & text reports
│   └── visualization.py        # Folium interactive maps & Plotly figures
│
└── tests/
    ├── __init__.py
    └── test_routing.py         # Pytest verification suite (7 unit tests)
```

---

## 13. Running Unit Tests

To run the automated verification suite:

```bash
pytest -v
```

All 7 test cases verify:
- GeoTIFF generation and reading validity.
- Mathematical correctness of NDVI index computation.
- Cost formula adherence: $\text{Cost} = \text{Distance} \times (1 + \lambda \times \text{HeatScore})$.
- Mathematical admissibility of the straight-line UTM heuristic ($h(n) \le c^*(n)$).
- Optimality parity (Dijkstra and A* cost equality).
- Search-space pruning efficiency by A* search.
- Active heat avoidance routing behavior under elevated $\lambda$.

---

## 🎓 Academic Credits & Acknowledgments
- **Project Title:** Heat-Aware Pedestrian Route Optimization Using GIS and Open Geospatial Data
- **Study Area:** HSR Layout, Bengaluru, Karnataka, India
- **Data Sources:** OpenStreetMap contributors, NASA/USGS Landsat Program, European Space Agency (ESA) Copernicus Sentinel Program.
- **Audience:** Suitable for undergraduate / postgraduate GIS, Computer Science, and Urban Planning engineering curriculum.
