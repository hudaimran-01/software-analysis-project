# Evolutionary Search for Safe Walking Routes

CS 367: Software Analysis | Bryn Mawr College | Fall 2026

## Overview

A genetic algorithm that finds walking routes in Midtown Manhattan by balancing travel distance and pedestrian safety using crime and street lighting data.

## Repository Structure

| File/Directory | Purpose |
|---|---|
| `preprocess.py` | Downloads the street network and processes crime and lighting data. |
| `ga.py` | Implements the genetic algorithm and fitness function. |
| `experiments.py` | Runs parameter experiments and random search comparisons. |
| 'operators.py' | Implements crossover, mutation and path validation for the genetic algorithm. |
| `plots.py` | Generates experimental plots and route visualizations. |
| `config.json` | Stores configurable GA parameters. |
| `requirements.txt` | Python dependencies. |
| `DESIGN.md` | Design decisions, justifications and assumptions. |
| `data/` | Raw and processed datasets, including graph files. |
| `results/` | Experimental results and plots. |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Project

Download and preprocess the pedestrian network:

```bash
python preprocess.py
```

Additional commands will be added as the implementation progresses.

## Data Sources

- [OpenStreetMap](https://www.openstreetmap.org/) — pedestrian network and lighting data.
- [NYPD Complaint Data Historic](https://data.cityofnewyork.us/Public-Safety/NYPD-Complaint-Data-Historic/qgea-i56i) — crime data.

## Current Progress

- [x] Download pedestrian network (2,213 nodes, 6,944 directed edges)
- [x] Calculate effective edge lengths
- [ ] Process crime and lighting data
- [ ] Finalize graph representation
- [ ] Implement genetic algorithm
- [ ] Run baseline and parameter experiments
- [ ] Compare against random search

See `DESIGN.md` for implementation details and design decisions.
