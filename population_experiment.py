
# Compares population sizes: 25, 50, and 100
# Run: python population_experiment.py

import csv
import os
import statistics
import time

import matplotlib.pyplot as plt

import ga
from graph_utils import load_graph


RESULTS_DIR = "results/population_size"
POPULATION_SIZES = [25, 50, 100]
SEEDS = list(range(10))
TOLERANCE = 1e-9


def write_csv(filename, rows):
    if not rows:
        return

    with open(os.path.join(RESULTS_DIR, filename), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_trial(G, start, end, params, seed, ref, optimum):
    began = time.perf_counter()
    result = ga.run_ga(G, start, end, params, seed=seed, ref=ref)
    runtime = time.perf_counter() - began

    path = result["best_path"]
    best = result["best_fitness"]
    distance = ga.path_distance(path, G)

    # Convert generation-best values into best-so-far values.
    best_so_far = []
    current_best = 0.0

    for h in result["history"]:
        current_best = max(current_best, h["best"])
        best_so_far.append(current_best)

    best_found_generation = next(
        i for i, value in enumerate(best_so_far)
        if value >= best - TOLERANCE
    )

    row = {
        "population_size": params["population_size"],
        "seed": seed,
        "best_fitness": best,
        "best_cost": result["best_cost"],
        "gap_percent": 100 * (optimum - best) / optimum,
        "distance_m": distance,
        "accumulated_risk": ga.path_risk(path, G),
        "best_found_generation": best_found_generation,
        "evaluations": result["evaluations"],
        "runtime_s": runtime,
    }

    return result, row, best_so_far


def summarize(population_size, rows):
    values = [r["best_fitness"] for r in rows]

    return {
        "population_size": population_size,
        "trials": len(rows),
        "mean_best_fitness": statistics.mean(values),
        "std_best_fitness": statistics.stdev(values),
        "min_best_fitness": min(values),
        "max_best_fitness": max(values),
        "mean_gap_percent": statistics.mean(
            r["gap_percent"] for r in rows
        ),
        "optimum_hits": sum(
            r["gap_percent"] <= TOLERANCE for r in rows
        ),
        "mean_best_found_generation": statistics.mean(
            r["best_found_generation"] for r in rows
        ),
        "mean_evaluations": statistics.mean(
            r["evaluations"] for r in rows
        ),
        "mean_runtime_s": statistics.mean(
            r["runtime_s"] for r in rows
        ),
    }


def make_convergence_plot(histories):
    plt.figure(figsize=(9, 5))

    for population_size, runs in histories.items():
        generations = range(len(runs[0]))

        means = [
            statistics.mean(run[g] for run in runs)
            for g in generations
        ]

        stds = [
            statistics.stdev(run[g] for run in runs)
            for g in generations
        ]

        plt.plot(
            generations,
            means,
            label=f"Population size {population_size}"
        )

        lower = [m - s for m, s in zip(means, stds)]
        upper = [m + s for m, s in zip(means, stds)]

        plt.fill_between(generations, lower, upper, alpha=0.15)

    plt.xlabel("Generation")
    plt.ylabel("Mean best-so-far fitness")
    plt.title("Effect of Population Size on GA Convergence")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(RESULTS_DIR, "population_convergence.png"),
        dpi=300
    )
    plt.close()


def main():
    params = ga.load_params()
    G, metadata = load_graph()
    start, end = metadata["start"], metadata["end"]

    if (params["alpha"], params["beta"]) != (
        metadata["alpha"], metadata["beta"]
    ):
        raise ValueError(
            "alpha/beta in config.json differ from route_metadata.json"
        )

    ref = ga.reference_values(G, start, end)
    optimal = ga.optimal_path(G, start, end, params, ref)
    optimum = ga.fitness(optimal, G, params, ref)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Graph: {G.number_of_nodes()} nodes, "
          f"{G.number_of_edges()} edges")
    print(f"Fixed selection method: {params['selection']}")
    print(f"Generations: {params['max_generations']}")
    print(f"Dijkstra optimal fitness: {optimum:.10f}")

    all_trials = []
    all_history = []
    summaries = []
    convergence = {}

    for population_size in POPULATION_SIZES:
        config = dict(params, population_size=population_size)

        rows = []
        convergence[population_size] = []

        print(f"\nPopulation size: {population_size}")

        for seed in SEEDS:
            result, row, best_so_far = run_trial(
                G, start, end, config, seed, ref, optimum
            )

            rows.append(row)
            convergence[population_size].append(best_so_far)

            for h, best_value in zip(
                result["history"], best_so_far
            ):
                all_history.append({
                    "population_size": population_size,
                    "seed": seed,
                    "generation": h["generation"],
                    "generation_best": h["best"],
                    "generation_mean": h["mean"],
                    "best_so_far": best_value,
                })

            print(
                f"  Seed {seed}: fitness {row['best_fitness']:.6f}, "
                f"gap {row['gap_percent']:.3f}%, "
                f"runtime {row['runtime_s']:.1f}s"
            )

        all_trials.extend(rows)
        summaries.append(summarize(population_size, rows))

    write_csv("trials.csv", all_trials)
    write_csv("history.csv", all_history)
    write_csv("summary.csv", summaries)

    make_convergence_plot(convergence)

    print("\nSUMMARY")
    print(
        "| Population | Mean best fitness | Std | Mean gap (%) "
        "| Optimum hits | Mean runtime (s) |"
    )
    print("|---:|---:|---:|---:|---:|---:|")

    for row in summaries:
        print(
            f"| {row['population_size']} "
            f"| {row['mean_best_fitness']:.6f} "
            f"| {row['std_best_fitness']:.6f} "
            f"| {row['mean_gap_percent']:.3f} "
            f"| {row['optimum_hits']}/10 "
            f"| {row['mean_runtime_s']:.2f} |"
        )

    print(f"\nResults saved in {RESULTS_DIR}/")


if __name__ == "__main__":
    main()

