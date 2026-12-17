
# Compares mutation probabilities: 0.0, 0.2, and 0.4
# Run: python mutation_experiment.py

import csv
import os
import statistics
import time

import matplotlib.pyplot as plt

import ga
from graph_utils import load_graph


RESULTS_DIR = "results/mutation_probability"
MUTATION_PROBS = [0.0, 0.2, 0.4]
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
        "mutation_prob": params["mutation_prob"],
        "seed": seed,
        "best_fitness": best,
        "best_cost": result["best_cost"],
        "gap_percent": 100 * (optimum - best) / optimum,
        "distance_m": ga.path_distance(path, G),
        "accumulated_risk": ga.path_risk(path, G),
        "best_found_generation": best_found_generation,
        "evaluations": result["evaluations"],
        "runtime_s": runtime,
    }

    return result, row, best_so_far


def summarize(probability, rows):
    values = [r["best_fitness"] for r in rows]

    return {
        "mutation_prob": probability,
        "trials": len(rows),
        "mean_best_fitness": statistics.mean(values),
        "std_best_fitness": statistics.stdev(values),
        "mean_gap_percent": statistics.mean(
            r["gap_percent"] for r in rows
        ),
        "optimum_hits": sum(
            r["gap_percent"] <= TOLERANCE for r in rows
        ),
        "mean_runtime_s": statistics.mean(
            r["runtime_s"] for r in rows
        ),
    }


def make_convergence_plot(histories):
    plt.figure(figsize=(9, 5))

    for probability, runs in histories.items():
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
            label=f"Mutation probability {probability}"
        )

        plt.fill_between(
            generations,
            [m - s for m, s in zip(means, stds)],
            [m + s for m, s in zip(means, stds)],
            alpha=0.15
        )

    plt.xlabel("Generation")
    plt.ylabel("Mean best-so-far fitness")
    plt.title("Effect of Mutation Probability on GA Convergence")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(RESULTS_DIR, "mutation_convergence.png"),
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

    # Hold population size fixed for this experiment.
    base_params = dict(params, population_size=50)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Graph: {G.number_of_nodes()} nodes, "
          f"{G.number_of_edges()} edges")
    print(f"Population size: {base_params['population_size']}")
    print(f"Selection: {base_params['selection']}")
    print(f"Generations: {base_params['max_generations']}")
    print(f"Dijkstra optimal fitness: {optimum:.10f}")

    all_trials = []
    all_history = []
    summaries = []
    convergence = {}

    for probability in MUTATION_PROBS:
        config = dict(base_params, mutation_prob=probability)

        rows = []
        convergence[probability] = []

        print(f"\nMutation probability: {probability}")

        for seed in SEEDS:
            result, row, best_so_far = run_trial(
                G, start, end, config, seed, ref, optimum
            )

            rows.append(row)
            convergence[probability].append(best_so_far)

            for h, best_value in zip(
                result["history"], best_so_far
            ):
                all_history.append({
                    "mutation_prob": probability,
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
        summaries.append(summarize(probability, rows))

    write_csv("trials.csv", all_trials)
    write_csv("history.csv", all_history)
    write_csv("summary.csv", summaries)

    make_convergence_plot(convergence)

    print("\nSUMMARY")
    print(
        "| Mutation probability | Mean best fitness | Std | "
        "Mean gap (%) | Optimum hits | Mean runtime (s) |"
    )
    print("|---:|---:|---:|---:|---:|---:|")

    for row in summaries:
        print(
            f"| {row['mutation_prob']:.1f} "
            f"| {row['mean_best_fitness']:.6f} "
            f"| {row['std_best_fitness']:.6f} "
            f"| {row['mean_gap_percent']:.3f} "
            f"| {row['optimum_hits']}/10 "
            f"| {row['mean_runtime_s']:.2f} |"
        )

    print(f"\nResults saved in {RESULTS_DIR}/")


if __name__ == "__main__":
    main()

