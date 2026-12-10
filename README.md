# Distributed Computing — K-Means, Performance Comparison & Experiment History

A modular Python backend for the **Distributed Computing Final Project**, built under `src/` so multiple engineers can plug in different algorithms (K-Means Clustering, Graph Processing, Monte Carlo Simulation) on top of a shared monitoring, performance comparison, and reporting architecture.

## Implemented Components

- **Problem 1: Manual Large-Scale K-Means Clustering** (`src/algorithms/kmeans/`)
  - **100% manual NumPy implementation** (no `scikit-learn` in the core algorithm; `validate_with_sklearn` is provided strictly as an optional validation utility).
  - **Mode 1 — Sequential** (`sequential.py`): Single-process execution.
  - **Mode 2 — Multi-Core** (`multicore.py`): Parallel chunk processing via Python `multiprocessing` (`ProcessPoolExecutor`), supporting **Static** & **Dynamic** scheduling, **Load Balancing**, and **Fault Tolerance** simulation & recovery.
  - **Mode 3 — Distributed** (`distributed.py`): Distributed chunk execution across **Dask Distributed** workers with partial-sum aggregation, communication overhead tracking, and worker fault recovery.
  - **Pluggable Base Interface** (`src/algorithms/base.py`): `BaseAlgorithm` contract ready for Graph Processing and Monte Carlo engineers.
- **Monitoring & Performance Metrics** (`src/monitoring/`)
  - Real-time CPU & RAM sampling (`psutil`, including worker child processes).
  - Execution Time, Speedup ($S = T_{\text{seq}} / T_{\text{par}}$), Parallel Efficiency ($E = S / P$), Scalability, Load Imbalance Ratio, Worker Utilization, and Communication Overhead.
- **Section 5: Performance Comparison Charts** (`src/visualization/comparison_charts.py`)
  - Matplotlib `Figure` generators (GUI-agnostic & headless-safe) comparing all three modes:
    - Execution Time Comparison
    - Speedup Comparison (with ideal linear speedup line)
    - Parallel Efficiency Comparison
    - Scalability (vs Dataset Size or Worker Count)
    - Memory Consumption Comparison (Avg vs Peak RAM)
    - Worker Utilization Comparison
    - Task Distribution Across Workers
    - Compute vs Communication & Task Creation Overhead Breakdown
- **Section 6: Experiment History & CSV / PDF Reports** (`src/history/`)
  - `ExperimentHistoryStore`: SQLite-backed persistence (`save`, `get`, `list_all`, `compare`, `delete`, `clear`).
  - `export_to_csv`: Flat structured CSV export of experiment configurations and performance metrics.
  - `export_to_pdf_report`: Multi-page ReportLab PDF performance report with summary tables, detailed run logs, fault-tolerance recovery logs, and embedded comparison charts.

## Project Structure

```text
├── pyproject.toml
├── src/
│   ├── models.py                      # Shared ExperimentConfig, PerformanceMetrics, ExperimentRecord, etc.
│   ├── data/dataset.py                # Synthetic Gaussian dataset generator, CSV/NPY loader, chunking
│   ├── algorithms/
│   │   ├── base.py                    # BaseAlgorithm abstract interface (for Graph & Monte Carlo too)
│   │   └── kmeans/
│   │       ├── core.py                # Pure manual NumPy K-Means primitives + optional sklearn validator
│   │       ├── sequential.py          # Mode 1: Sequential
│   │       ├── multicore.py           # Mode 2: Multi-Core (multiprocessing)
│   │       ├── distributed.py         # Mode 3: Distributed (Dask Distributed)
│   │       └── runner.py              # KMeansAlgorithm & 3-mode benchmark runner
│   ├── monitoring/
│   │   ├── monitor.py                 # System CPU & RAM monitor (psutil)
│   │   └── metrics.py                 # Speedup, Efficiency, Scalability, Load Imbalance
│   ├── visualization/
│   │   └── comparison_charts.py       # Section 5: Performance Comparison charts
│   └── history/
│       ├── store.py                   # Section 6: SQLite Experiment History store
│       └── exporters.py               # Section 6: CSV & PDF Report exporters
└── tests/
    ├── conftest.py
    ├── test_dataset.py
    ├── test_kmeans_core.py
    ├── test_kmeans_engines.py
    ├── test_monitoring_and_metrics.py
    ├── test_visualization.py
    └── test_history_and_export.py
```

## Setup & Virtual Environment (Recommended: `uv`)

This project uses [`uv`](https://docs.astral.sh/uv/) and `pyproject.toml` for fast, reproducible environment management.

### 1. Install `uv` (if not already installed)

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Create the virtual environment and sync all dependencies

From the project root directory:

```powershell
# Create .venv (optional — `uv sync` also creates it automatically)
uv venv

# Install all project + dev/test dependencies (numpy, dask[distributed], psutil, matplotlib, reportlab, pytest, scikit-learn)
uv sync --extra dev
```

### 3. Activate the virtual environment (optional when using `uv run`)

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 4. Useful `uv` commands

```powershell
# Run the test suite inside .venv
uv run pytest

# Run a Python script inside .venv
uv run python your_script.py

# Add a new runtime dependency (updates pyproject.toml & uv.lock)
uv add <package-name>

# Add a dev-only dependency
uv add --optional dev <package-name>

# Re-sync environment after pulling changes to pyproject.toml
uv sync --extra dev
```

> **Alternative (standard `pip`):** If you prefer standard `venv` + `pip`:
> ```powershell
> python -m venv .venv
> .\.venv\Scripts\Activate.ps1
> python -m pip install -e ".[dev]"
> python -m pytest
> ```

## Quick Usage Example

```python
from src.algorithms.kmeans import KMeansAlgorithm
from src.history import ExperimentHistoryStore, export_to_csv, export_to_pdf_report
from src.models import ExecutionMode, ExperimentConfig, SchedulingStrategy
from src.visualization import generate_all_comparison_charts

store = ExperimentHistoryStore("data/experiments.db")
algo = KMeansAlgorithm()

config = ExperimentConfig(
    algorithm="K-Means Clustering",
    mode=ExecutionMode.SEQUENTIAL,
    dataset_size=10_000,
    n_workers=4,
    chunk_size=2_500,
    scheduling=SchedulingStrategy.DYNAMIC,
    load_balancing=True,
    random_seed=42,
    algorithm_params={"n_clusters": 5, "n_features": 4, "max_iter": 50, "tol": 1e-4},
)

# Run Sequential, Multi-Core, and Distributed on the same dataset and save to history
records = algo.benchmark_all_modes(config, history_store=store)

# Generate all Performance Comparison charts
generate_all_comparison_charts(records, output_dir="reports/charts")

# Export Experiment History to CSV and PDF Performance Report
export_to_csv(records, "reports/experiments.csv")
export_to_pdf_report(records, "reports/performance_report.pdf")
```

## Running Tests

```powershell
uv run pytest
```

To run with verbose output or filter a specific test file:

```powershell
uv run pytest tests/test_kmeans_engines.py -v
```


## Problem 2: Graph Processing

The graph module is implemented under src/algorithms/graph/ and follows the shared BaseAlgorithm and experiment-metrics interfaces.

- core.py: undirected graph creation/loading, BFS, unweighted shortest path, degree centrality, and PageRank.
- sequential.py: single-process baseline.
- multicore.py: Python multiprocessing with configurable chunk size and scheduling.
- distributed.py: Dask Distributed execution.
- runner.py: mode selection, same-graph benchmarking, and experiment-history integration.

CSV input uses an edge list with source,target columns (a header is optional). To run a small comparison of all four operations in all three modes, run: python run_graph_project.py

Each run creates a separate reports/graph_run_<timestamp>/ folder with per-operation comparison charts and PDF reports plus a combined CSV. Graph experiment history is stored separately in data/graph_experiments.db.

## Combined K-Means and Graph Launcher

Use run_combined_project.py to choose K-Means or Graph Processing from one launcher. The existing run_project.py and run_graph_project.py remain available.

Interactive use: python run_combined_project.py

Direct selection examples:
- python run_combined_project.py --algorithm kmeans
- python run_combined_project.py --algorithm graph --operation page_rank

The combined launcher stores its history separately in data/combined_experiments.db and writes each run to a new reports/combined_runs/ folder.