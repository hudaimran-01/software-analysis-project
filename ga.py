"""
Core genetic algorithm for safe walking routes 

A chromosome is a list of node IDs from START to END, where each consecutive
pair of nodes is connected by an edge in the graph.

The graph is expected to be a NetworkX DiGraph whose edges have:
    G[u][v]["length"]  distance in meters
    G[u][v]["risk"]    safety risk in [0, 1] (higher = more dangerous)

Until preprocessing is finished, load_graph() turns the current
data/midtown.graphml into a DiGraph and fills in TEMPORARY random risk
values so the GA can be tested.

Genetic operators (crossover, mutate, is_valid, remove_cycles) live in
operators.py (Member 3). If that file does not exist yet, simple placeholder
versions at the bottom of this file are used instead.
"""

import json
import math
import random

import networkx as nx



# Default parameters 
DEFAULT_PARAMS = {
    "population_size": 50,
    "selection": "roulette",        # "roulette" or "rank"
    "crossover_prob": 0.8,
    "mutation_prob": 0.2,
    "max_generations": 100,
    "elitism": 1,
    "alpha": 0.5,                   # weight on distance
    "beta": 0.5,                    # weight on risk
    "random_weight_low": 0.5,       # randomized Dijkstra multiplier range
    "random_weight_high": 2.0,
}


def load_params(path="config.json"):
    """Return DEFAULT_PARAMS updated with anything set in config.json."""
    params = dict(DEFAULT_PARAMS)
    try:
        with open(path) as f:
            text = f.read().strip()
        if text:
            params.update(json.loads(text))
    except FileNotFoundError:
        pass
    return params



# Graph loading  

def load_graph(path="data/midtown.graphml", temp_risk_seed=None):
    """
    Load the graph as a DiGraph with numeric "length" and "risk" on every edge.

    - Parallel edges: keeps the shortest one between each pair of nodes.
      (Final version from preprocessing should keep the lowest combined cost.)
    - If edges have no "risk" yet, assigns temporary random risk in [0, 1].
      Pass temp_risk_seed to make these temporary values repeatable.
    """
    raw = nx.read_graphml(path)
    G = nx.DiGraph()
    G.add_nodes_from(raw.nodes(data=True))

    for u, v, data in raw.edges(data=True):
        length = float(data["length"])
        risk = float(data["risk"]) if "risk" in data else None
        if not G.has_edge(u, v) or length < G[u][v]["length"]:
            G.add_edge(u, v, length=length, risk=risk)

    if any(d["risk"] is None for _, _, d in G.edges(data=True)):
        rng = random.Random(temp_risk_seed)
        for u, v, d in G.edges(data=True):
            if d["risk"] is None:
                d["risk"] = rng.random()

    return G


def nearest_node(G, lat, lon):
    """Return the node closest to (lat, lon). Nodes store x = lon, y = lat."""
    def dist(n):
        x, y = float(G.nodes[n]["x"]), float(G.nodes[n]["y"])
        return math.hypot((x - lon) * math.cos(math.radians(lat)), y - lat)
    return min(G.nodes, key=dist)



# Initial population: randomized Dijkstra


def random_path(G, start, end, rng, low=0.5, high=2.0):
    """
    Randomized Dijkstra: multiply each edge length by a random factor in
    [low, high], then return the shortest path under those temporary weights.
    Every path it returns is valid and connected.
    """
    factors = {}

    def weight(u, v, d):
        if (u, v) not in factors:
            factors[(u, v)] = rng.uniform(low, high)
        return d["length"] * factors[(u, v)]

    return nx.dijkstra_path(G, start, end, weight=weight)


def initial_population(G, start, end, params, rng):
    low, high = params["random_weight_low"], params["random_weight_high"]
    return [random_path(G, start, end, rng, low, high)
            for _ in range(params["population_size"])]


# Fitness


def path_distance(path, G):
    """D(path) = sum of edge lengths."""
    return sum(G[u][v]["length"] for u, v in zip(path, path[1:]))


def path_risk(path, G):
    """R(path) = sum of edge length * edge risk."""
    return sum(G[u][v]["length"] * G[u][v]["risk"] for u, v in zip(path, path[1:]))


def reference_values(G, start, end):
    """
    Dmin: distance of the shortest path (Dijkstra on length).
    Rmin: risk of the lowest-risk path (Dijkstra on length * risk).
    Computed once per start/end pair and used to normalize every path.
    """
    shortest = nx.dijkstra_path(G, start, end, weight="length")
    safest = nx.dijkstra_path(
        G, start, end, weight=lambda u, v, d: d["length"] * d["risk"])
    Dmin = path_distance(shortest, G)
    Rmin = max(path_risk(safest, G), 1e-9)   # guard against Rmin = 0
    return {"Dmin": Dmin, "Rmin": Rmin, "shortest": shortest, "safest": safest}


def path_cost(path, G, params, ref):
    """cost = alpha * D/Dmin + beta * R/Rmin  (lower is better)"""
    Dn = path_distance(path, G) / ref["Dmin"]
    Rn = path_risk(path, G) / ref["Rmin"]
    return params["alpha"] * Dn + params["beta"] * Rn


def fitness(path, G, params, ref):
    """fitness = 1 / (1 + cost)  (higher is better, always positive)"""
    return 1.0 / (1.0 + path_cost(path, G, params, ref))


def optimal_path(G, start, end, params, ref):
    """
    The cost is a sum over edges, so weighted Dijkstra finds the true optimum.
    Used only as a reference point to see how close the GA gets.
    """
    a, b = params["alpha"], params["beta"]
    w = lambda u, v, d: a * d["length"] / ref["Dmin"] + b * d["length"] * d["risk"] / ref["Rmin"]
    return nx.dijkstra_path(G, start, end, weight=w)



# Selection


def roulette_select(pop, fits, rng):
    """Pick one individual with probability proportional to its fitness."""
    return rng.choices(pop, weights=fits, k=1)[0]


def rank_select(pop, fits, rng):
    """
    Linear rank selection: sort by fitness, worst gets weight 1,
    best gets weight N. Probability depends on rank, not raw fitness.
    """
    order = sorted(range(len(pop)), key=lambda i: fits[i])
    ranks = [0] * len(pop)
    for r, i in enumerate(order, start=1):
        ranks[i] = r
    return rng.choices(pop, weights=ranks, k=1)[0]


SELECTION = {"roulette": roulette_select, "rank": rank_select}


# Main GA loop


def run_ga(G, start, end, params, seed, ref=None):
    """
    Run one GA trial.

    Returns a dict with:
        best_path, best_fitness, best_cost
        history: list of {"generation", "best", "mean"} per generation
        evaluations: number of fitness evaluations (for random-search budget)
    """
    ops = _load_operators()
    rng = random.Random(seed)
    ref = ref or reference_values(G, start, end)
    select = SELECTION[params["selection"]]

    cache = {}
    evaluations = 0

    def fit(path):
        nonlocal evaluations
        key = tuple(path)
        if key not in cache:
            cache[key] = fitness(path, G, params, ref)
            evaluations += 1
        return cache[key]

    pop = initial_population(G, start, end, params, rng)
    history = []
    best_path, best_fit = None, -1.0

    for gen in range(params["max_generations"] + 1):
        fits = [fit(p) for p in pop]

        # track the best route seen so far and per-generation stats
        i_best = max(range(len(pop)), key=lambda i: fits[i])
        if fits[i_best] > best_fit:
            best_path, best_fit = pop[i_best], fits[i_best]
        history.append({"generation": gen,
                        "best": max(fits),
                        "mean": sum(fits) / len(fits)})

        if gen == params["max_generations"]:   # termination
            break

        # elitism: copy the top individuals unchanged
        ranked = sorted(range(len(pop)), key=lambda i: fits[i], reverse=True)
        new_pop = [list(pop[i]) for i in ranked[:params["elitism"]]]

        while len(new_pop) < params["population_size"]:
            p1 = select(pop, fits, rng)
            p2 = select(pop, fits, rng)

            if rng.random() < params["crossover_prob"]:
                c1, c2 = ops.crossover(p1, p2, rng)
            else:
                c1, c2 = list(p1), list(p2)

            for child, parent in ((c1, p1), (c2, p2)):
                if rng.random() < params["mutation_prob"]:
                    child = ops.mutate(child, G, rng)
                child = ops.remove_cycles(child)
                # invalid child: reject it and keep a copy of its parent
                if not ops.is_valid(child, G, start, end):
                    child = list(parent)
                if len(new_pop) < params["population_size"]:
                    new_pop.append(child)

        pop = new_pop

    return {
        "best_path": best_path,
        "best_fitness": best_fit,
        "best_cost": path_cost(best_path, G, params, ref),
        "history": history,
        "evaluations": evaluations,
    }


# ---------------------------------------------------------------------------
# This is temporary part for testing purposes only
# ---------------------------------------------------------------------------

def _load_operators():
    try:
        import operators as ops   # Member 3's file (imported here to avoid circular imports)
        needed = ("crossover", "mutate", "is_valid", "remove_cycles")
        if all(hasattr(ops, n) for n in needed):
            return ops
    except ImportError:
        pass
    return _PlaceholderOperators


class _PlaceholderOperators:
    """TEMPORARY stand-ins so ga.py can be tested before operators.py exists."""

    @staticmethod
    def crossover(p1, p2, rng):
        common = list(set(p1[1:-1]) & set(p2[1:-1]))
        if not common:
            return list(p1), list(p2)
        node = rng.choice(common)
        i, j = p1.index(node), p2.index(node)
        return p1[:i] + p2[j:], p2[:j] + p1[i:]

    @staticmethod
    def mutate(path, G, rng):
        if len(path) < 3:
            return list(path)
        i, j = sorted(rng.sample(range(len(path)), 2))
        middle = random_path(G, path[i], path[j], rng)
        return path[:i] + middle + path[j + 1:]

    @staticmethod
    def remove_cycles(path):
        out, seen = [], {}
        for node in path:
            if node in seen:
                out = out[:seen[node] + 1]
                seen = {n: k for k, n in enumerate(out)}
            else:
                seen[node] = len(out)
                out.append(node)
        return out

    @staticmethod
    def is_valid(path, G, start, end):
        return (len(path) >= 2 and path[0] == start and path[-1] == end
                and all(G.has_edge(u, v) for u, v in zip(path, path[1:])))




if __name__ == "__main__":
    import time

    params = load_params()
    G = load_graph(temp_risk_seed=0)
    start = params.get("start") or nearest_node(G, 40.7530, -73.9970)   # ~34th St & 9th Ave
    end = params.get("end") or nearest_node(G, 40.7617, -73.9668)       # ~59th St & 3rd Ave
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"Start {start}  End {end}")

    ref = reference_values(G, start, end)
    opt = optimal_path(G, start, end, params, ref)
    print(f"Dmin = {ref['Dmin']:.0f} m   Rmin = {ref['Rmin']:.1f}")
    print(f"Dijkstra optimum: cost {path_cost(opt, G, params, ref):.4f}, "
          f"fitness {fitness(opt, G, params, ref):.4f}")

    for sel in ("roulette", "rank"):
        p = dict(params, selection=sel)
        t = time.time()
        r = run_ga(G, start, end, p, seed=0, ref=ref)
        print(f"\n{sel}: best fitness {r['best_fitness']:.4f}, cost {r['best_cost']:.4f}, "
              f"distance {path_distance(r['best_path'], G):.0f} m, "
              f"{r['evaluations']} evaluations, {time.time() - t:.1f}s")
        print("  best by generation:",
              [round(h["best"], 4) for h in r["history"][::20]])