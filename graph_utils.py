import networkx as nx
import json


def load_graph():

    G = nx.read_graphml(
        "data/midtown_processed.graphml",
        node_type=int
    )

    with open("data/route_metadata.json") as f:
        metadata = json.load(f)

    return G, metadata

if __name__ == "__main__":

    G, metadata = load_graph()

    print("Graph type:", type(G))
    print("Nodes:", G.number_of_nodes())
    print("Edges:", G.number_of_edges())

    print("Sample edge:")
    print(next(iter(G.edges(data=True))))

    optimal_cost = nx.shortest_path_length(
        G,
        metadata["start"],
        metadata["end"],
        weight="cost"
    )

    print("Optimal fitness:", 1 / (1 + optimal_cost))
