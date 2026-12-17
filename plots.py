# run experiments.py first

import csv
import json
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from graph_utils import load_graph

RESULTS_DIR = "results"
STYLE = {
    "roulette": ("Roulette wheel", "#2a78d6", "-", "o"),
    "rank": ("Rank", "#eb6834", "--", "s"),
}
INK = "#0b0b0b"
MUTED = "#c3c2b7"

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e5df",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


# load a results csv
def read_csv(name):
    with open(os.path.join(RESULTS_DIR, name), newline="") as f:
        return list(csv.DictReader(f))


# save a figure and close it
def save(fig, name):
    fig.savefig(os.path.join(RESULTS_DIR, name))
    plt.close(fig)
    print(f"Saved {RESULTS_DIR}/{name}")


# fitness over generations, averaged across trials
def plot_convergence(history, optimum):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

    for ax, key, title in zip(axes, ("best", "mean"),
                              ("Best fitness", "Population mean fitness")):
        for selection, (label, color, line, _) in STYLE.items():
            by_gen = {}
            for row in history:
                if row["selection"] == selection:
                    by_gen.setdefault(int(row["generation"]), []).append(float(row[key]))
            if not by_gen:
                continue
            gens = sorted(by_gen)
            avg = [statistics.mean(by_gen[g]) for g in gens]
            std = [statistics.pstdev(by_gen[g]) for g in gens]
            ax.plot(gens, avg, color=color, linestyle=line, linewidth=2, label=label)
            ax.fill_between(gens, [a - s for a, s in zip(avg, std)],
                            [a + s for a, s in zip(avg, std)],
                            color=color, alpha=0.15, linewidth=0)
        ax.axhline(optimum, color=INK, linestyle=":", linewidth=1.2,
                   label="Dijkstra optimum")
        ax.set_title(title)
        ax.set_xlabel("Generation")

    axes[0].set_ylabel("Fitness (mean ± std over trials)")
    axes[1].legend(loc="lower right")
    save(fig, "convergence.png")


# best fitness for each seed
def plot_final_fitness(trials, optimum):
    fig, ax = plt.subplots(figsize=(8, 4))

    for offset, (selection, (label, color, _, marker)) in zip((-0.12, 0.12), STYLE.items()):
        rows = [r for r in trials if r["selection"] == selection]
        ax.scatter([int(r["seed"]) + offset for r in rows],
                   [float(r["best_fitness"]) for r in rows],
                   color=color, marker=marker, s=50, label=label, zorder=3)

    ax.axhline(optimum, color=INK, linestyle=":", linewidth=1.2, label="Dijkstra optimum")
    ax.set_xticks(sorted({int(r["seed"]) for r in trials}))
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.set_xlabel("Random seed")
    ax.set_ylabel("Best fitness found")
    ax.set_title("Best fitness per trial")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    save(fig, "final_fitness.png")


# draw the best routes next to the optimal one
def plot_routes(paths):
    G, metadata = load_graph()
    pos = {n: (d["x"], d["y"]) for n, d in G.nodes(data=True)}
    aspect = 1 / math.cos(math.radians(statistics.mean(y for _, y in pos.values())))
    shown = [s for s in STYLE if s in paths]

    fig, axes = plt.subplots(1, len(shown), figsize=(5 * len(shown), 5.5), squeeze=False)
    for ax, selection in zip(axes[0], shown):
        label, color, _, _ = STYLE[selection]
        ax.add_collection(LineCollection(
            [(pos[u], pos[v]) for u, v in G.edges()], colors=MUTED, linewidths=0.4))
        ax.plot(*zip(*(pos[n] for n in paths[selection])),
                color=color, linewidth=3, label=f"{label} best")
        ax.plot(*zip(*(pos[n] for n in paths["optimal"])),
                color=INK, linestyle=":", linewidth=1.5, label="Dijkstra optimum")
        for key, name, marker in (("start", "Start", "o"), ("end", "Destination", "*")):
            ax.scatter(*pos[metadata[key]], color=INK, marker=marker, s=90,
                       label=name, zorder=3)
        ax.set_aspect(aspect)
        ax.autoscale_view()
        ax.set_axis_off()
        ax.set_title(label)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=2)
    save(fig, "routes.png")


# GA vs random search by number of routes evaluated
def plot_random_search(history, optimum):
    styles = {name: (f"GA, {label.lower()}", color, line)
              for name, (label, color, line, _) in STYLE.items()}
    styles["random"] = ("Random search", "#4a3aa7", "-.")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, (label, color, line) in styles.items():
        rows = [r for r in history if r["method"] == name]
        x = [int(r["evaluations"]) for r in rows]
        avg = [float(r["mean"]) for r in rows]
        std = [float(r["std"]) for r in rows]
        ax.plot(x, avg, color=color, linestyle=line, linewidth=2, label=label)
        ax.fill_between(x, [a - s for a, s in zip(avg, std)],
                        [a + s for a, s in zip(avg, std)],
                        color=color, alpha=0.12, linewidth=0)
    ax.axhline(optimum, color=INK, linestyle=":", linewidth=1.2, label="Dijkstra optimum")
    ax.set_ylim(bottom=0.490)
    ax.set_xlabel("Unique route evaluations")
    ax.set_ylabel("Best fitness so far (mean ± std)")
    ax.legend(loc="lower right")
    save(fig, "random_search.png")


# make all the figures
def main():
    with open(os.path.join(RESULTS_DIR, "best_paths.json")) as f:
        best = json.load(f)

    plot_convergence(read_csv("history.csv"), best["optimal_fitness"])
    plot_final_fitness(read_csv("trials.csv"), best["optimal_fitness"])
    plot_routes(best["paths"])
    plot_random_search(read_csv("random_search_history.csv"), best["optimal_fitness"])


if __name__ == "__main__":
    main()
