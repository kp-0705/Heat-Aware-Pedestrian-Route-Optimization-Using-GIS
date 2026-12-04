"""Routing Module Implementing Dijkstra and A* Search with Performance Instrumentation.

Provides:
- Shortest-distance routing (Dijkstra)
- Heat-weighted routing (Dijkstra)
- Heat-weighted routing (A* Search with admissible straight-line UTM heuristic)
- Accurate measurement of execution time and expanded/visited node counts
- Path geometry, distance, cost, and average heat exposure extraction
"""

import time
import math
import heapq
from typing import Dict, Any, List, Tuple, Optional
import networkx as nx
from shapely.geometry import LineString
from pyproj import Transformer

_TO_WGS84 = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True)


def heuristic_straight_line_utm(u: int, target: int, G: nx.Graph) -> float:
    """Admissible and consistent straight-line Euclidean distance heuristic in metres.

    Since edge cost is: Cost = Distance * (1 + lambda * HeatScore) >= Distance,
    and both edge lengths and node coordinates use EPSG:32643 (UTM Zone 43N),
    the straight-line Euclidean distance scaled by 0.999 is strictly admissible and
    consistent (never overestimates even under floating-point rounding or minor
    projection scale differences).
    """
    u_data = G.nodes[u]
    t_data = G.nodes[target]

    dx = float(u_data["utm_x"]) - float(t_data["utm_x"])
    dy = float(u_data["utm_y"]) - float(t_data["utm_y"])
    return 0.999 * math.hypot(dx, dy)


def extract_path_metrics(G: nx.Graph, path: List[int], weight: str = "heat_cost") -> Dict[str, Any]:
    """Calculate path length, accumulated cost, average heat score, and coordinates."""
    if not path or len(path) < 2:
        return {
            "path": path,
            "total_distance": 0.0,
            "total_cost": 0.0,
            "route_heat_exposure": 0.0,
            "avg_heat_score": 0.0,
            "avg_lst": 0.0,
            "coordinates": []
        }

    total_dist = 0.0
    total_cost = 0.0
    weighted_heat_sum = 0.0
    weighted_lst_sum = 0.0
    coords: List[Tuple[float, float]] = []

    is_utm = "32643" in str(G.graph.get("crs", "")).upper()

    def _node_latlon(node_id: int) -> Tuple[float, float]:
        nd = G.nodes[node_id]
        if "lat" in nd and "lon" in nd:
            return (float(nd["lat"]), float(nd["lon"]))
        if is_utm:
            lon, lat = _TO_WGS84.transform(float(nd["x"]), float(nd["y"]))
            return (float(lat), float(lon))
        return (float(nd["y"]), float(nd["x"]))

    coords.append(_node_latlon(path[0]))

    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]

        # In MultiDiGraph, pick edge with minimum weight
        if G.is_multigraph():
            edge_data = min(G.get_edge_data(u, v).values(), key=lambda d: d.get(weight, float("inf")))
        else:
            edge_data = G.get_edge_data(u, v)

        length = float(edge_data.get("length", 1.0))
        cost = float(edge_data.get(weight, length))
        heat = float(edge_data.get("heat_score", 0.5))
        raw_lst = float(edge_data.get("raw_lst", 32.0))

        total_dist += length
        total_cost += cost
        weighted_heat_sum += length * heat
        weighted_lst_sum += length * raw_lst

        # Extract geometry vertices in (lat, lon) order for Folium
        geom = edge_data.get("geometry")
        if geom is not None and hasattr(geom, "coords"):
            pts = list(geom.coords)
            # Ensure geometry orientation matches traversal u -> v
            if is_utm:
                ux, uy = float(G.nodes[u]["x"]), float(G.nodes[u]["y"])
                if math.hypot(pts[0][0] - ux, pts[0][1] - uy) > math.hypot(pts[-1][0] - ux, pts[-1][1] - uy):
                    pts = list(reversed(pts))
                for px, py in pts[1:]:
                    lon, lat = _TO_WGS84.transform(px, py)
                    coords.append((float(lat), float(lon)))
            else:
                for pt in pts[1:]:
                    coords.append((pt[1], pt[0]))
        else:
            coords.append(_node_latlon(v))

    avg_heat = (weighted_heat_sum / total_dist) if total_dist > 0 else 0.0
    avg_lst = (weighted_lst_sum / total_dist) if total_dist > 0 else 32.0

    return {
        "path": path,
        "total_distance": float(total_dist),
        "total_cost": float(total_cost),
        "route_heat_exposure": round(float(weighted_heat_sum), 2),
        "avg_heat_score": round(avg_heat, 6),
        "avg_lst": round(avg_lst, 2),
        "coordinates": coords
    }


def dijkstra_routing(G: nx.Graph,
                     source: int,
                     target: int,
                     weight: str = "heat_cost") -> Dict[str, Any]:
    """Instrumented Dijkstra implementation measuring actual expanded nodes and execution time.

    Parameters
    ----------
    G : nx.Graph
        Road network graph.
    source : int
        Start node ID.
    target : int
        Destination node ID.
    weight : str
        Edge attribute to minimize ('length' or 'heat_cost').

    Returns
    -------
    dict
        Execution metrics and path geometry.
    """
    start_time = time.perf_counter()

    distances: Dict[int, float] = {source: 0.0}
    predecessors: Dict[int, int] = {}
    pq: List[Tuple[float, int]] = [(0.0, source)]
    visited = set()
    expanded_nodes = 0

    target_found = False

    while pq:
        dist_u, u = heapq.heappop(pq)

        if u in visited:
            continue

        visited.add(u)
        expanded_nodes += 1

        if u == target:
            target_found = True
            break

        # Explore neighbors
        for v in G.neighbors(u):
            if v in visited:
                continue

            # In MultiDiGraph, find edge with smallest cost
            if G.is_multigraph():
                edge_data = min(G.get_edge_data(u, v).values(), key=lambda d: d.get(weight, float("inf")))
            else:
                edge_data = G.get_edge_data(u, v)

            cost = float(edge_data.get(weight, 1.0))
            new_dist = dist_u + cost

            if new_dist < distances.get(v, float("inf")):
                distances[v] = new_dist
                predecessors[v] = u
                heapq.heappush(pq, (new_dist, v))

    runtime_ms = (time.perf_counter() - start_time) * 1000.0

    if not target_found:
        return {
            "success": False,
            "path": [],
            "expanded_nodes": expanded_nodes,
            "runtime_ms": round(runtime_ms, 3),
            "total_distance": 0.0,
            "total_cost": 0.0,
            "avg_heat_score": 0.0,
            "coordinates": []
        }

    # Reconstruct path
    curr = target
    path = []
    while curr is not None:
        path.append(curr)
        curr = predecessors.get(curr)
    path.reverse()

    metrics = extract_path_metrics(G, path, weight=weight)
    metrics.update({
        "success": True,
        "algorithm": f"Dijkstra ({weight})",
        "expanded_nodes": expanded_nodes,
        "runtime_ms": round(runtime_ms, 3)
    })
    return metrics


def astar_routing(G: nx.Graph,
                  source: int,
                  target: int,
                  weight: str = "heat_cost",
                  heuristic_mode: str = "heat_aware") -> Dict[str, Any]:
    """Instrumented A* Search implementation using admissible straight-line UTM heuristic.

    Parameters
    ----------
    G : nx.Graph
        Road network graph.
    source : int
        Start node ID.
    target : int
        Destination node ID.
    weight : str
        Edge attribute to minimize (usually 'heat_cost').
    heuristic_mode : str
        'heat_aware' scales straight-line distance by min(heat_cost / length) over all edges;
        'distance' uses pure straight-line distance. Both are strictly admissible.

    Returns
    -------
    dict
        Execution metrics and path geometry.
    """
    start_time = time.perf_counter()

    h_scale = 1.0
    if weight == "heat_cost" and heuristic_mode == "heat_aware" and G.number_of_edges() > 0:
        h_scale = min(
            float(d.get("heat_cost", d.get("length", 1.0))) / max(float(d.get("length", 1.0)), 1e-6)
            for _, _, d in G.edges(data=True)
        )
        h_scale = max(1.0, h_scale)

    g_score: Dict[int, float] = {source: 0.0}
    h_start = h_scale * heuristic_straight_line_utm(source, target, G)
    f_score: Dict[int, float] = {source: h_start}

    predecessors: Dict[int, int] = {}
    # Priority Queue stores (f_score, g_score, node_id)
    pq: List[Tuple[float, float, int]] = [(h_start, 0.0, source)]
    closed_set = set()
    expanded_nodes = 0

    target_found = False

    while pq:
        f_u, g_u, u = heapq.heappop(pq)

        if u in closed_set:
            continue

        closed_set.add(u)
        expanded_nodes += 1

        if u == target:
            target_found = True
            break

        for v in G.neighbors(u):
            if v in closed_set:
                continue

            if G.is_multigraph():
                edge_data = min(G.get_edge_data(u, v).values(), key=lambda d: d.get(weight, float("inf")))
            else:
                edge_data = G.get_edge_data(u, v)

            cost = float(edge_data.get(weight, 1.0))
            tentative_g = g_u + cost

            if tentative_g < g_score.get(v, float("inf")):
                predecessors[v] = u
                g_score[v] = tentative_g
                h_v = h_scale * heuristic_straight_line_utm(v, target, G)
                f_v = tentative_g + h_v
                f_score[v] = f_v
                heapq.heappush(pq, (f_v, tentative_g, v))

    runtime_ms = (time.perf_counter() - start_time) * 1000.0

    if not target_found:
        return {
            "success": False,
            "path": [],
            "expanded_nodes": expanded_nodes,
            "runtime_ms": round(runtime_ms, 3),
            "total_distance": 0.0,
            "total_cost": 0.0,
            "avg_heat_score": 0.0,
            "coordinates": []
        }

    # Reconstruct path
    curr = target
    path = []
    while curr is not None:
        path.append(curr)
        curr = predecessors.get(curr)
    path.reverse()

    metrics = extract_path_metrics(G, path, weight=weight)
    metrics.update({
        "success": True,
        "algorithm": f"A* Search ({weight})",
        "expanded_nodes": expanded_nodes,
        "runtime_ms": round(runtime_ms, 3)
    })
    return metrics


def run_comparative_routing(G: nx.Graph,
                            source: int,
                            target: int) -> Dict[str, Any]:
    """Execute all three routes on the same graph and return comprehensive results:

    1. Shortest Dijkstra (distance-only)
    2. Heat-aware Dijkstra (heat-weighted)
    3. Heat-aware A* (heat-weighted with heuristic)
    """
    shortest_res = dijkstra_routing(G, source, target, weight="length")
    heat_dijkstra_res = dijkstra_routing(G, source, target, weight="heat_cost")
    heat_astar_res = astar_routing(G, source, target, weight="heat_cost")

    return {
        "shortest_dijkstra": shortest_res,
        "heat_dijkstra": heat_dijkstra_res,
        "heat_astar": heat_astar_res,
        "source": source,
        "target": target
    }
