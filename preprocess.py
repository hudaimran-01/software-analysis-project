import osmnx as ox
import networkx as nx
from shapely.geometry import Polygon
import pandas as pd
import geopandas as gpd
from pathlib import Path
from urllib.parse import urlencode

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


