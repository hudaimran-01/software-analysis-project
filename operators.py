import itertools

from ga import random_path


# swap path endings at a node both parents share
def crossover(p1, p2, rng):
    shared = set(p2[1:-1])
    common = [n for n in p1[1:-1] if n in shared]
    if not common:   # nothing shared, keep the parents
        return list(p1), list(p2)

    node = rng.choice(common)
    i, j = p1.index(node), p2.index(node)
    return p1[:i] + p2[j:], p2[:j] + p1[i:]


# reroute the part between two random nodes
def mutate(path, G, rng):
    if len(path) < 2:
        return list(path)
    i, j = sorted(rng.sample(range(len(path)), 2))
    return path[:i] + random_path(G, path[i], path[j], rng) + path[j + 1:]


# drop any loops from a path
def remove_cycles(path):
    out = []
    position = {}
    for node in path:
        if node in position:   
            for dropped in out[position[node] + 1:]:
                del position[dropped]
            del out[position[node] + 1:]
        else:
            position[node] = len(out)
            out.append(node)
    return out


# check the path goes start to end on real edges without repeats
def is_valid(path, G, start, end):
    return (len(path) >= 2
            and path[0] == start
            and path[-1] == end
            and len(set(path)) == len(path)
            and all(G.has_edge(u, v) for u, v in itertools.pairwise(path)))