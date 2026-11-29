import osmnx as ox
import networkx as nx
from shapely.geometry import Polygon
ox.settings.log_console = True
ox.settings.use_cache = True

# Define the boundaries of our Midtown study region
polygon = Polygon([
    (-73.986, 40.770),  # Northwest
    (-73.966, 40.761),  # Northeast
    (-73.978, 40.745),  # Southeast
    (-73.997, 40.753)   # Southwest
])

# Download the pedestrian street network
G = ox.graph_from_polygon(
    polygon,
    network_type="walk",
    simplify=True
)

# Set a minimum denominator of 20m for density calculations
# to reduce bias towards shorter edges
for u, v, k, data in G.edges(keys=True, data=True):
    data["effective_length"] = max(data["length"], 20.0)

# Print graph size
print("Number of nodes:", G.number_of_nodes())
print("Number of edges:", G.number_of_edges())

# Save graph for future use
ox.save_graphml(G, "data/midtown.graphml")

# Visualize the street network
print("\nSample nodes:")

for node, data in list(G.nodes(data=True))[:3]:
    print(node, data)

print("\nSample edges:")

for u, v, k, data in list(
    G.edges(keys=True, data=True)
)[:3]:
    print(u, v, k, data)

ox.plot_graph(G)


