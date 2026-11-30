# compares roulette and rank selection, run: python experiments.py

import csv
import json
import os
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
        f"Dijkstra optimal fitness: {optimum:.6f}. "
        f"{summary[0]['trials']} trials per configuration.",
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

    for selection in params["selection_methods"]:
        config = dict(params, selection=selection)
        rows, best = [], None

        for seed in params["seeds"]:
            result, row = run_trial(G, start, end, config, seed, ref, optimum)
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
    print(f"Results saved to {RESULTS_DIR}/. Run plots.py for figures.")


if __name__ == "__main__":
    main()
