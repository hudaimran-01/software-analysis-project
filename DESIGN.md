# Design Notes

## 1. Problem and Study Region

Find walking routes that balance pedestrian safety and travel distance using a genetic algorithm.

Study region: Midtown Manhattan, approximately bounded by 34th Street, 59th Street, 9th Avenue and 3rd Avenue.

## 2. Graph Representation

- Use OSMnx to retrieve the pedestrian network and NetworkX for graph operations.
- Nodes represent intersections, pedestrian crossings and other network points.
- Edges represent walkable connections, with distances measured in meters.
- Current network: 2,213 nodes and 6,944 directed edges.

### Parallel Edges

Convert the MultiDiGraph into a DiGraph after computing safety scores, retaining the edge with the lowest combined distance and risk cost between each pair of nodes.

This removes ambiguity in our node-based chromosome representation without prioritizing distance over safety or vice versa.

### Minimum Effective Length

`effective_length = max(length, 20)`

Use a minimum denominator of 20 meters when calculating densities to reduce disproportionately high density values for short edges. Actual distances remain unchanged to preserve accurate route lengths and connectivity.

## 3. Safety Data

### Crime

- Source: NYPD Complaint Data Historic.
- Proposed filters: 2025, Manhattan, pedestrian safety-related crimes, 8 PM–6 AM.
- Count relevant incidents within 50 meters of each edge.
- Divide the count by the effective edge length and normalize.

### Lighting

- Source: OpenStreetMap streetlamp locations and lighting attributes.
- Calculate and normalize lighting scores.
- Missing lighting data does not necessarily indicate poor lighting.
- Exact methodology depends on data availability.

## 4. Genetic Algorithm

| Component | Design |
|---|---|
| Chromosome | Ordered list of node IDs from origin to destination. |
| Initialization | Randomized Dijkstra using temporary edge weights obtained by multiplying actual lengths by random values between 0.5 and 2. |
| Fitness | Weighted combination of distance and accumulated risk, converted to positive fitness. |
| Selection | Roulette-wheel and rank selection. |
| Crossover | Combine two paths at a randomly selected common intermediate node. If none exists, copy the fitter parent. |
| Mutation | Select two nodes along a path and replace the subpath using randomized Dijkstra. |
| Invalid individuals | Reject invalid paths and retain a valid parent. No separate penalty for cycles, as they naturally increase distance. |
| Replacement | Generational replacement with one elite preserved. |
| Termination | Configurable maximum number of generations. |

### Fitness Calculation

Normalize crime and lighting densities and calculate edge risk:

`risk = crime_weight * crime_score + lighting_weight * (1 - lighting_score)`

Calculate total path distance and accumulated risk:

- `D = sum(edge_length)`
- `R = sum(edge_length * edge_risk)`

Proposed normalization:

- `Dn = D / Dmin`
- `Rn = R / Rmin`

Calculate fitness:

`cost = alpha * Dn + beta * Rn`

`fitness = 1 / (1 + cost)`

Higher fitness is better. A fallback is needed if Rmin is zero or very small.

## 5. Proposed Baseline

| Parameter | Value |
|---|---|
| Population size | 50 |
| Selection | Roulette wheel |
| Crossover probability | 0.8 |
| Mutation probability | 0.2 |
| Maximum generations | 100 |
| Elitism | 1 |
| Distance and risk weights | 0.5 each |
| Crime and lighting weights | 0.5 each |
| Trials per configuration | 10 |
| Seeds | 0–9 |

Adjust generation counts when comparing population sizes to maintain comparable fitness-evaluation budgets.

## 6. Limitations and Open Decisions

- Street lighting data may be incomplete.
- Randomized Dijkstra may generate duplicate paths.
- Crime incidents may contribute to multiple nearby edges.
- Historical crime reports are only a proxy for safety.
- Parallel edge selection depends on fitness weights.
- Risk normalization fallback is yet to be determined.
- The additive cost function can also be optimized using weighted Dijkstra.
