import osmnx as ox
import networkx as nx
from shapely.geometry import Polygon
import pandas as pd
import geopandas as gpd
from pathlib import Path
from urllib.parse import urlencode
import json

#****crime*****
def download_crime_data():

    # Avoid downloading data again if already saved
    if Path("data/crimes.csv").exists():
        return pd.read_csv("data/crimes.csv")

    url = "https://data.cityofnewyork.us/resource/qgea-i56i.csv"

    # Filter relevant nighttime crimes
    query = """
        boro_nm = 'MANHATTAN'
        AND cmplnt_fr_dt >= '2025-01-01T00:00:00'
        AND cmplnt_fr_dt < '2026-01-01T00:00:00'
        AND latitude BETWEEN 40.743 AND 40.772
        AND longitude BETWEEN -74.000 AND -73.963
        AND (
            cmplnt_fr_tm >= '20:00:00'
            OR cmplnt_fr_tm < '06:00:00'
        )
        AND ofns_desc IN (
            'ROBBERY',
            'FELONY ASSAULT',
            'ASSAULT 3 & RELATED OFFENSES',
            'HARRASSMENT 2'
        )
    """

    params = {
        "$select": "cmplnt_num,cmplnt_fr_dt,cmplnt_fr_tm,"
                   "ofns_desc,latitude,longitude,prem_typ_desc",
        "$where": query,
        "$limit": 50000
    }

    crimes = pd.read_csv(url + "?" + urlencode(params))

    # Remove incidents with missing coordinates
    crimes = crimes.dropna(subset=["latitude", "longitude"])

    crimes.to_csv("data/crimes.csv", index=False)

    return crimes

def filter_crimes(crimes):

    # Keep incidents relevant to outdoor pedestrian safety
    premises = [
        "STREET",
        "PARK/PLAYGROUND",
        "PARKING LOT/GARAGE (PUBLIC)",
        "OPEN AREAS (OPEN LOTS)",
        "BUS STOP",
        "MARINA/PIER",
        "BRIDGE"
    ]

    return crimes[crimes["prem_typ_desc"].isin(premises)].copy()

def crime_to_geodataframe(crimes):

    # Convert latitude and longitude into point geometries
    crime_gdf = gpd.GeoDataFrame(
        crimes,
        geometry=gpd.points_from_xy(
            crimes["longitude"],
            crimes["latitude"]
        ),
        crs="EPSG:4326"
    )

    # Project coordinates into meters
    crime_gdf = crime_gdf.to_crs("EPSG:32618")

    return crime_gdf

def calculate_crime_density(G, crime_gdf):

    # Convert graph edges into a GeoDataFrame
    edges = ox.graph_to_gdfs(G, nodes=False)

    # Use the same coordinate system as crime data
    edges = edges.to_crs(crime_gdf.crs)

    # Create a 50m buffer around each edge
    buffers = edges.copy()
    buffers["geometry"] = edges.geometry.buffer(50)

    # Find crimes within each edge's buffer
    matches = gpd.sjoin(
        buffers,
        crime_gdf[["geometry"]],
        how="inner",
        predicate="intersects"
    )

    # Count matching crimes for each edge
    counts = matches.groupby(level=[0, 1, 2]).size()

    # Calculate and store crime density
    for u, v, k, data in G.edges(keys=True, data=True):

        count = counts.get((u, v, k), 0)

        data["crime_count"] = int(count)
        data["crime_density"] = (
            count / data["effective_length"]
        )

def normalize_crime_density(G):

    densities = [
        data["crime_density"]
        for u, v, k, data in G.edges(keys=True, data=True)
    ]

    min_density = min(densities)
    max_density = max(densities)

    # Normalize crime densities to [0, 1]
    for u, v, k, data in G.edges(keys=True, data=True):

        if max_density == min_density:
            data["crime_score"] = 0.0
        else:
            data["crime_score"] = (
                (data["crime_density"] - min_density)
                / (max_density - min_density)
            )

#****light****
def download_lighting_data(polygon):

    # Load previously downloaded data
    if Path("data/streetlights.geojson").exists():
        return gpd.read_file("data/streetlights.geojson")

    # Retrieve streetlamps from OpenStreetMap
    lights = ox.features_from_polygon(
        polygon,
        tags={"highway": "street_lamp"}
    )

    # Keep only point geometries
    lights = lights[lights.geometry.geom_type == "Point"].copy()
    lights = lights[["geometry"]]

    # Save for future use
    lights.to_file(
        "data/streetlights.geojson",
        driver="GeoJSON"
    )

    return lights

def calculate_lighting_density(G, lights):

    # Project streetlamp coordinates into meters
    lights = lights.to_crs("EPSG:32618")

    # Convert graph edges into geographical lines
    edges = ox.graph_to_gdfs(G, nodes=False)
    edges = edges.to_crs(lights.crs)

    # Create a 20m buffer around each edge
    buffers = edges.copy()
    buffers["geometry"] = edges.geometry.buffer(20)

    # Match streetlamps to nearby edges
    matches = gpd.sjoin(
        buffers,
        lights[["geometry"]],
        how="inner",
        predicate="intersects"
    )

    # Count streetlamps for each edge
    counts = matches.groupby(level=[0, 1, 2]).size()

    # Calculate lighting density
    for u, v, k, data in G.edges(keys=True, data=True):

        count = counts.get((u, v, k), 0)

        data["lighting_count"] = int(count)
        data["lighting_density"] = (
            count / data["effective_length"]
        )

def normalize_lighting_density(G):

    densities = [
        data["lighting_density"]
        for u, v, k, data in G.edges(keys=True, data=True)
    ]

    min_density = min(densities)
    max_density = max(densities)

    # Normalize lighting densities to [0, 1]
    for u, v, k, data in G.edges(keys=True, data=True):

        if max_density == min_density:
            data["lighting_score"] = 0.0
        else:
            data["lighting_score"] = (
                (data["lighting_density"] - min_density)
                / (max_density - min_density)
            )

def calculate_edge_risk(G, crime_weight=0.5, lighting_weight=0.5):

    for u, v, k, data in G.edges(keys=True, data=True):

        data["risk"] = (
            crime_weight * data["crime_score"]
            + lighting_weight * (1 - data["lighting_score"])
        )

        data["risk_cost"] = data["length"] * data["risk"]

def get_route_nodes(G):

    # Columbus Circle
    start = ox.distance.nearest_nodes(
        G, X=-73.9819, Y=40.7680
    )

    # Grand Central Terminal
    end = ox.distance.nearest_nodes(
        G, X=-73.9772, Y=40.7527
    )

    return int(start), int(end)

def calculate_references(G, start, end):

    # Minimum possible walking distance
    D_min = nx.shortest_path_length(
        G, start, end, weight="length"
    )

    # Minimum possible accumulated risk
    R_min = nx.shortest_path_length(
        G, start, end, weight="risk_cost"
    )

    if D_min <= 0 or R_min <= 0:
        raise ValueError("Invalid normalization references")

    return float(D_min), float(R_min)

def calculate_edge_costs(G, D_min, R_min,
                         alpha=0.5, beta=0.5):

    for u, v, k, data in G.edges(keys=True, data=True):

        data["cost"] = (
            alpha * data["length"] / D_min
            + beta * data["risk_cost"] / R_min
        )

def convert_to_digraph(G):

    return ox.convert.to_digraph(G, weight="cost")

def save_processed_graph(G, start, end, D_min, R_min):

    # Create a clean DiGraph
    H = nx.DiGraph()

    # Retain node IDs and coordinates
    for node, data in G.nodes(data=True):
        H.add_node(
            int(node),
            x=float(data["x"]),
            y=float(data["y"])
        )

    # Retain only numerical edge attributes
    attributes = [
        "length",
        "effective_length",
        "crime_count",
        "crime_density",
        "crime_score",
        "lighting_count",
        "lighting_density",
        "lighting_score",
        "risk",
        "risk_cost",
        "cost"
    ]

    for u, v, data in G.edges(data=True):
        H.add_edge(int(u), int(v), **{
            attr: float(data[attr])
            for attr in attributes
        })

    # Save H, NOT G
    nx.write_graphml(H, "data/midtown_processed.graphml")

    metadata = {
        "start": start,
        "end": end,
        "D_min": D_min,
        "R_min": R_min,
        "alpha": 0.5,
        "beta": 0.5,
        "crime_weight": 0.5,
        "lighting_weight": 0.5
    }

    with open("data/route_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

# Define the boundaries of our Midtown study region
polygon = Polygon([
    (-73.986, 40.770),  # Northwest
    (-73.966, 40.761),  # Northeast
    (-73.978, 40.745),  # Southeast
    (-73.997, 40.753)   # Southwest
])

# --- Pedestrian network ---

G = ox.graph_from_polygon(
    polygon,
    network_type="walk",
    simplify=True
)

# Set minimum denominator for density calculations
for u, v, k, data in G.edges(keys=True, data=True):
    data["effective_length"] = max(data["length"], 20.0)

ox.save_graphml(G, "data/midtown.graphml")

print("Number of nodes:", G.number_of_nodes())
print("Number of edges:", G.number_of_edges())


# --- Crime data preprocessing ---

crimes = download_crime_data()
print("\nTotal crimes:", len(crimes))

crimes = filter_crimes(crimes)
print("Filtered crimes:", len(crimes))

crime_gdf = crime_to_geodataframe(crimes)

print("\nCrime types:")
print(crimes["ofns_desc"].value_counts())

print("\nCRS:", crime_gdf.crs)

calculate_crime_density(G, crime_gdf)

normalize_crime_density(G)

scores = [
    data["crime_score"]
    for u, v, k, data in G.edges(keys=True, data=True)
]

print("\nCrime score statistics:")
print(pd.Series(scores).describe())

# Save intermediate graph with crime attributes
ox.save_graphml(G, "data/midtown_crime.graphml")

# --- Street lighting preprocessing ---

lights = download_lighting_data(polygon)

print("\nNumber of streetlamps:", len(lights))

calculate_lighting_density(G, lights)
normalize_lighting_density(G)

scores = [
    data["lighting_score"]
    for u, v, k, data in G.edges(keys=True, data=True)
]

covered = sum(
    data["lighting_count"] > 0
    for u, v, k, data in G.edges(keys=True, data=True)
)

print("\nLighting score statistics:")
print(pd.Series(scores).describe())

print("Edges with mapped streetlamps:", covered)
print("Edges without mapped streetlamps:",
      G.number_of_edges() - covered)

print("Lighting coverage:",
      round(100 * covered / G.number_of_edges(), 2), "%")

# Save intermediate graph
ox.save_graphml(G, "data/midtown_safety.graphml")

# --- Combined edge risk ---
calculate_edge_risk(G)

# --- Start and destination ---
start, end = get_route_nodes(G)

print("\nStart node:", start)
print("End node:", end)

# --- Normalization references ---
D_min, R_min = calculate_references(G, start, end)

print("\nMinimum distance:", D_min)
print("Minimum accumulated risk:", R_min)

# --- Combined edge costs ---
calculate_edge_costs(G, D_min, R_min)

# --- Convert to DiGraph ---
G_final = convert_to_digraph(G)

print("\nOriginal edges:", G.number_of_edges())
print("Final edges:", G_final.number_of_edges())
print("Final nodes:", G_final.number_of_nodes())

# --- Save processed graph ---
save_processed_graph(G_final, start, end, D_min, R_min)

# --- Verify optimal cost ---
optimal_cost = nx.shortest_path_length(
    G_final, start, end, weight="cost"
)

print("\nOptimal combined cost:", optimal_cost)
print("Optimal fitness:", 1 / (1 + optimal_cost))

print("\nPreprocessing complete!")
