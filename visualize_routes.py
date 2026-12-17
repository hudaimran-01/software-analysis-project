
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shapely import wkt

from graph_utils import load_graph
from ga import (
    load_params,
    reference_values,
    optimal_path,
    run_ga,
    path_distance,
    path_risk,
)

# -------------------------
# Configuration
# -------------------------

GA_SEED = 2


# -------------------------
# Load graph and calculate routes
# -------------------------

G, metadata = load_graph()

start = metadata["start"]
end = metadata["end"]

params = load_params()
params["selection"] = "rank"

ref = reference_values(G, start, end)

shortest_path = ref["shortest"]
minimum_risk_path = ref["safest"]
combined_optimal_path = optimal_path(G, start, end, params, ref)

result = run_ga(G, start, end, params, seed=GA_SEED, ref=ref)
best_ga_path = result["best_path"]


# -------------------------
# Calculate route metrics
# -------------------------

shortest_distance = path_distance(shortest_path, G)
shortest_risk = path_risk(shortest_path, G)

optimized_distance = path_distance(combined_optimal_path, G)
optimized_risk = path_risk(combined_optimal_path, G)

ga_fitness = result["best_fitness"]

distance_increase = (
    (optimized_distance - shortest_distance) / shortest_distance
) * 100

risk_reduction = (
    (shortest_risk - optimized_risk) / shortest_risk
) * 100 if shortest_risk > 0 else 0

print("\n========== ROUTE COMPARISON ==========")

print("\nShortest-distance route")
print(f"Distance: {shortest_distance:.2f} m")
print(f"Risk: {shortest_risk:.2f}")

print("\nOptimized route")
print(f"Distance: {optimized_distance:.2f} m")
print(f"Risk: {optimized_risk:.2f}")

print("\nGenetic algorithm")
print(f"Seed: {GA_SEED}")
print(f"Fitness: {ga_fitness:.12f}")

print("\nDistance increase: {:.2f}%".format(distance_increase))


# -------------------------
# Geometry helper
# -------------------------

def get_edge_coordinates(G, u, v):

    geometry = G[u][v].get("geometry")

    if isinstance(geometry, str):
        try:
            geometry = wkt.loads(geometry)
        except Exception:
            geometry = None

    if geometry is not None and hasattr(geometry, "coords"):
        coords = list(geometry.coords)
        return (
            [point[0] for point in coords],
            [point[1] for point in coords],
        )

    return (
        [G.nodes[u]["x"], G.nodes[v]["x"]],
        [G.nodes[u]["y"], G.nodes[v]["y"]],
    )


# -------------------------
# Draw a route
# -------------------------

def draw_route(ax, G, path, color, linewidth, linestyle="-", zorder=3):

    for u, v in zip(path[:-1], path[1:]):

        xs, ys = get_edge_coordinates(G, u, v)

        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            alpha=0.95,
            zorder=zorder,
            solid_capstyle="round",
        )


# -------------------------
# Main visualization
# -------------------------

def plot_routes(G, output_file="route_comparison.png"):

    fig, ax = plt.subplots(figsize=(13, 13))

    # Background street network
    for u, v in G.edges():

        xs, ys = get_edge_coordinates(G, u, v)

        ax.plot(
            xs,
            ys,
            color="#D5D9DE",
            linewidth=0.55,
            alpha=0.8,
            zorder=1,
        )

    # Draw shortest-distance baseline
    draw_route(
        ax,
        G,
        shortest_path,
        color="#2878B5",
        linewidth=3,
        linestyle="--",
        zorder=3,
    )

    # Draw the selected optimized route
    draw_route(
        ax,
        G,
        combined_optimal_path,
        color="#159447",
        linewidth=4,
        zorder=4,
    )

    # Start marker
    ax.scatter(
        G.nodes[start]["x"],
        G.nodes[start]["y"],
        s=130,
        color="#222222",
        edgecolors="white",
        linewidths=1.5,
        zorder=6,
    )

    ax.annotate(
        "START\nColumbus Circle",
        xy=(G.nodes[start]["x"], G.nodes[start]["y"]),
        xytext=(12, 12),
        textcoords="offset points",
        fontsize=10,
        fontweight="bold",
        color="#222222",
        zorder=7,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="#AAAAAA",
            alpha=0.95,
        ),
    )

    # Destination marker
    ax.scatter(
        G.nodes[end]["x"],
        G.nodes[end]["y"],
        s=140,
        color="#F2C744",
        edgecolors="#222222",
        linewidths=1.5,
        zorder=6,
    )

    ax.annotate(
        "DESTINATION\nGrand Central Terminal",
        xy=(G.nodes[end]["x"], G.nodes[end]["y"]),
        xytext=(12, -30),
        textcoords="offset points",
        fontsize=10,
        fontweight="bold",
        color="#222222",
        zorder=7,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="#AAAAAA",
            alpha=0.95,
        ),
    )

    # Legend
    legend_items = [
        Line2D(
            [0], [0],
            color="#2878B5",
            linewidth=3,
            linestyle="--",
            label=f"Shortest-distance route ({shortest_distance:.0f} m)",
        ),
        Line2D(
            [0], [0],
            color="#159447",
            linewidth=4,
            label="Optimized route (minimum risk / combined optimum / GA)",
        ),
    ]

    ax.legend(
        handles=legend_items,
        loc="lower left",
        fontsize=10,
        frameon=True,
        framealpha=0.95,
        borderpad=1,
    )

    # Results summary
    summary = (
        "ROUTE OPTIMIZATION RESULTS\n"
        "--------------------------------\n"
        f"Shortest route:       {shortest_distance:,.0f} m\n"
        f"Optimized route:      {optimized_distance:,.0f} m\n"
        f"Extra distance:       +{distance_increase:.1f}%\n\n"
        f"Shortest-route risk:  {shortest_risk:,.2f}\n"
        f"Optimized-route risk: {optimized_risk:,.2f}\n\n"
        "GA VALIDATION\n"
        "--------------------------------\n"
        f"Selection: Rank\n"
        f"Seed: {GA_SEED}\n"
        f"GA fitness: {ga_fitness:.6f}\n"
        "GA matches exact optimum: "
        f"{'Yes' if best_ga_path == combined_optimal_path else 'No'}"
    )

    ax.text(
        0.98,
        0.98,
        summary,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        horizontalalignment="right",
        fontfamily="monospace",
        bbox=dict(
            boxstyle="round,pad=0.7",
            facecolor="white",
            edgecolor="#888888",
            alpha=0.96,
        ),
        zorder=8,
    )

    # Title and layout
    ax.set_title(
        "Finding a Safer Walking Route in Midtown Manhattan",
        fontsize=16,
        fontweight="bold",
        pad=18,
    )

    ax.set_xlabel("Longitude / Easting")
    ax.set_ylabel("Latitude / Northing")

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()

    fig.tight_layout()

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"\nSaved visualization to {output_file}")


# -------------------------
# Generate visualization
# -------------------------

plot_routes(G)

