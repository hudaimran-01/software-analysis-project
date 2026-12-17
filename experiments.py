# roulette vs rank selection, and GA vs random search
# run: python experiments.py

import csv
import json
import os
import random
import statistics
import time

import ga
from graph_utils import load_graph

RESULTS_DIR = "results"
TOLERANCE = 1e-9


# run the GA once and collect its stats
def run_trial(G, start, end, params, seed, ref, optimum):
    began = time.perf_counter()
    result = ga.run_ga(G, start, end, params, seed=seed, ref=ref)
    runtime = time.perf_counter() - began

    path, best = result["best_path"], result["best_fitness"]
    distance = ga.path_distance(path, G)
    row = {
        "selection": params["selection"],
        "seed": seed,
        "best_fitness": best,
        "best_cost": result["best_cost"],
        "gap_percent": 100 * (optimum - best) / optimum,
        "distance_m": distance,
        "accumulated_risk": ga.path_risk(path, G),
        "mean_edge_risk": ga.path_risk(path, G) / distance,
        "best_found_generation": next(
            h["generation"] for h in result["history"] if h["best"] >= best - TOLERANCE),
        "final_mean_fitness": result["history"][-1]["mean"],
        "evaluations": result["evaluations"],
        "runtime_s": runtime,
    }
    return result, row


# best score seen after each evaluation
def best_so_far(scores):
    out, best = [], 0.0
    for score in scores:
        best = max(best, score)
        out.append(best)
    return out


# run a trial and also record every unique route the GA scores, in order
def run_recorded_trial(*args):
    scores = []
    original = ga.fitness

    def record(*fitness_args):
        scores.append(original(*fitness_args))
        return scores[-1]

    ga.fitness = record
    try:
        result, row = run_trial(*args)
    finally:
        ga.fitness = original
    return result, row, best_so_far(scores)


# sample random routes until we've scored `budget` different ones
def random_search(G, start, end, params, seed, ref, budget):
    rng = random.Random(seed)
    seen, scores = set(), []
    while len(scores) < budget:
        path = ga.random_path(G, start, end, rng,
                              params["random_weight_low"], params["random_weight_high"])
        if tuple(path) not in seen:   # repeats don't count, same as the GA
            seen.add(tuple(path))
            scores.append(ga.fitness(path, G, params, ref))
    return best_so_far(scores)


def summarize_search(method, curves, optimum):
    best = [c[-1] for c in curves]
    return {
        "method": method,
        "mean_evaluations": statistics.mean(len(c) for c in curves),
        "mean_best_fitness": statistics.mean(best),
        "std_best_fitness": statistics.stdev(best),
        "max_best_fitness": max(best),
        "mean_gap_percent": 100 * (optimum - statistics.mean(best)) / optimum,
        "optimum_hits": sum(b >= optimum - TOLERANCE for b in best),
    }


# give random search the same number of evaluations as each GA trial
def compare_random_search(G, start, end, params, ref, optimum, curves):
    random_curves = []
    for i, seed in enumerate(params["seeds"]):
        budget = max(len(c[i]) for c in curves.values())
        random_curves.append(random_search(G, start, end, params, seed, ref, budget))

    rows = []
    for selection, ga_curves in curves.items():
        cut = [r[:len(g)] for r, g in zip(random_curves, ga_curves)]
        wins = sum(g[-1] > r[-1] for g, r in zip(ga_curves, cut))
        rows.append(summarize_search(f"GA ({selection})", ga_curves, optimum))
        rows.append(summarize_search(f"Random ({selection} budget)", cut, optimum))
        print(f"GA ({selection}) beats random search on {wins}/{len(cut)} seeds")
    write_csv("random_search.csv", rows)

    history = []
    for method, runs in dict(curves, random=random_curves).items():
        length = min(len(c) for c in runs)   # only where every seed has data
        for i in range(length):
            values = [c[i] for c in runs]
            history.append({"method": method, "evaluations": i + 1,
                            "mean": statistics.mean(values),
                            "std": statistics.stdev(values)})
    write_csv("random_search_history.csv", history)

    for row in rows:
        print("{method:26s} evals {mean_evaluations:6.0f}  mean {mean_best_fitness:.6f}  "
              "std {std_best_fitness:.6f}  max {max_best_fitness:.6f}  "
              "gap {mean_gap_percent:.3f}%  hits {optimum_hits}".format(**row))


# average the trials for one selection method
def summarize(rows, optimum):
    best = [r["best_fitness"] for r in rows]
    mean = lambda key: statistics.mean(r[key] for r in rows)
    return {
        "selection": rows[0]["selection"],
        "trials": len(rows),
        "mean_best_fitness": statistics.mean(best),
        "std_best_fitness": statistics.stdev(best) if len(best) > 1 else 0.0,
        "max_best_fitness": max(best),
        "min_best_fitness": min(best),
        "mean_gap_percent": mean("gap_percent"),
        "optimum_hits": sum(b >= optimum - TOLERANCE for b in best),
        "mean_distance_m": mean("distance_m"),
        "mean_accumulated_risk": mean("accumulated_risk"),
        "mean_best_found_generation": mean("best_found_generation"),
        "mean_final_mean_fitness": mean("final_mean_fitness"),
        "mean_evaluations": mean("evaluations"),
        "mean_runtime_s": mean("runtime_s"),
    }


# save a list of dicts as a csv
def write_csv(name, rows):
    with open(os.path.join(RESULTS_DIR, name), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# format the summary as a table for the report
def markdown_table(summary, optimum):
    columns = [
        ("Selection", "selection", "{}"),
        ("Mean best fitness", "mean_best_fitness", "{:.6f}"),
        ("Std", "std_best_fitness", "{:.6f}"),
        ("Max", "max_best_fitness", "{:.6f}"),
        ("Min", "min_best_fitness", "{:.6f}"),
        ("Mean gap (%)", "mean_gap_percent", "{:.3f}"),
        ("Optimum hits", "optimum_hits", "{}"),
        ("Mean distance (m)", "mean_distance_m", "{:.0f}"),
        ("Mean best-found gen.", "mean_best_found_generation", "{:.1f}"),
        ("Mean evaluations", "mean_evaluations", "{:.0f}"),
    ]
    lines = [
        (f"Dijkstra optimal fitness: {optimum:.6f}. "
        f"{summary[0]['trials']} trials per configuration."),
        "",
        "| " + " | ".join(title for title, _, _ in columns) + " |",
        "|" + "---|" * len(columns),
    ]
    for row in summary:
        lines.append("| " + " | ".join(f.format(row[k]) for _, k, f in columns) + " |")
    return "\n".join(lines) + "\n"


# run every method on every seed and save the results
def main():
    params = ga.load_params()
    G, metadata = load_graph()
    start, end = metadata["start"], metadata["end"]

    # weights have to match the ones used in preprocessing
    if (params["alpha"], params["beta"]) != (metadata["alpha"], metadata["beta"]):
        raise ValueError("alpha/beta in config.json differ from route_metadata.json; "
                         "rerun preprocessing or restore them")

    ref = ga.reference_values(G, start, end)
    optimal = ga.optimal_path(G, start, end, params, ref)
    optimum = ga.fitness(optimal, G, params, ref)
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"Dijkstra optimal fitness: {optimum:.10f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    trials, history, summary = [], [], []
    best_paths = {"optimal": optimal}
    curves = {}

    for selection in params["selection_methods"]:
        config = dict(params, selection=selection)
        rows, best = [], None
        curves[selection] = []

        for seed in params["seeds"]:
            result, row, curve = run_recorded_trial(
                G, start, end, config, seed, ref, optimum)
            curves[selection].append(curve)
            rows.append(row)
            history += [{"selection": selection, "seed": seed, **h}
                        for h in result["history"]]
            if best is None or result["best_fitness"] > best["best_fitness"]:
                best = result
            print(f"{selection:8s} seed {seed}: best {row['best_fitness']:.6f} "
                  f"(gap {row['gap_percent']:.3f}%), {row['runtime_s']:.1f}s")

        trials += rows
        summary.append(summarize(rows, optimum))
        best_paths[selection] = best["best_path"]

    write_csv("trials.csv", trials)
    write_csv("history.csv", history)
    write_csv("summary.csv", summary)
    table = markdown_table(summary, optimum)
    with open(os.path.join(RESULTS_DIR, "summary.md"), "w") as f:
        f.write(table)
    with open(os.path.join(RESULTS_DIR, "best_paths.json"), "w") as f:
        json.dump({"optimal_fitness": optimum, "paths": best_paths}, f)

    print("\n" + table)
    compare_random_search(G, start, end, params, ref, optimum, curves)
    print(f"Results saved to {RESULTS_DIR}/. Run plots.py for figures.")


if __name__ == "__main__":
    main()
