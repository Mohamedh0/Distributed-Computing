# Distributed Computing Benchmark Studio

A complete Python desktop application and benchmarking suite for the **Distributed Computing Final Project**, implementing **all three required computational problems** across **Sequential**, **Multi-Core (`multiprocessing`)**, and **Distributed (`Dask Distributed`)** execution modes, with real-time monitoring, interactive performance comparison charts, SQLite experiment history, and CSV/PDF reporting.

## Features

- **Three Computational Problems (All 3 Execution Modes Each)**
  - **Problem 1 — Large-Scale K-Means Clustering** (`src/algorithms/kmeans/`): 100% manual NumPy implementation (`kmeans++`/random init, vectorized distances, partial-sum aggregation, optional `scikit-learn` validation).
  - **Problem 2 — Large-Scale Graph Processing** (`src/algorithms/graph/`): BFS, Shortest Path, PageRank, and Degree Centrality.
  - **Problem 3 — Large-Scale Monte Carlo Simulation** (`src/algorithms/monte_carlo/`): Financial portfolio risk simulation (expected return, probability of loss, Value at Risk, worst-case loss).
- **Advanced Distributed Features (Section 5)**
  - **Static & Dynamic Task Scheduling**
  - **Load Balancing** (balanced chunking + per-worker load imbalance & utilization metrics)
  - **Fault Tolerance Simulation & Recovery** (simulated worker failure detection, rescheduling, and recovery logging)
  - **Chunk-Size Optimization** (`100`, `1,000`, `10,000`, `50,000`, or custom)
  - **Real-Time Performance Monitoring** (`psutil` CPU & RAM across parent and worker processes)
- **6-Screen Desktop GUI** (`gui_app.py` / `src/gui/`)
  1. **Main Dashboard** — Hardware specs (CPU cores, RAM), algorithms, execution modes, recent runs.
  2. **Algorithm Selection** — Inspect and pick K-Means, Graph Processing, or Monte Carlo.
  3. **Experiment Configuration** — Dataset generation or `.csv`/`.npy` upload, algorithm parameters, workers, chunk size, scheduling, load balancing, fault simulation.
  4. **Execution Monitoring** — Responsive background-threaded execution with Start/Stop, live progress bar, CPU/RAM, worker table, and Fault Recovery log.
  5. **Performance Comparison** — Interactive embedded Matplotlib charts comparing Sequential, Multi-Core, and Distributed modes (Execution Time, Speedup, Efficiency, Scalability, Memory, Worker Utilization, Overhead Breakdown, Task Distribution) + PNG export.
  6. **Experiment History** — SQLite history table, multi-run comparison, **Export CSV**, and **Generate PDF Performance Report**.
- **Unified Benchmark Suite** (`benchmarks/run_benchmarks.py`) — Runs `quick` or `full` PDF-scale benchmarks across all 3 problems and generates charts, CSV, PDF, and Markdown summaries.
- **Final Report** — See [FINAL_REPORT.md](FINAL_REPORT.md) for the complete architecture, methodology, fault-tolerance documentation, and performance evaluation framework.

## Project Structure

```text
├── pyproject.toml
├── gui_app.py                         # Desktop GUI launcher (6 screens)
├── run_project.py                     # Quick K-Means CLI runner
├── FINAL_REPORT.md                    # Complete Final Project Report
├── benchmarks/
│   └── run_benchmarks.py              # Unified quick/full benchmark suite
├── src/
│   ├── models.py                      # Shared config, metrics, fault & history models
│   ├── data/dataset.py                # Synthetic dataset generator, CSV/NPY loader, chunking
│   ├── algorithms/
│   │   ├── base.py                    # BaseAlgorithm abstract interface
│   │   ├── kmeans/                    # Problem 1: Manual K-Means (Seq, Multi-Core, Dask)
│   │   ├── graph/                     # Problem 2: Graph Processing (Seq, Multi-Core, Dask)
│   │   └── monte_carlo/               # Problem 3: Monte Carlo Simulation (Seq, Multi-Core, Dask)
│   ├── monitoring/
│   │   ├── monitor.py                 # System CPU & RAM monitor (psutil)
│   │   └── metrics.py                 # Speedup, Efficiency, Scalability, Load Imbalance
│   ├── visualization/
│   │   └── comparison_charts.py       # 8 Performance Comparison Matplotlib charts
│   ├── history/
│   │   ├── store.py                   # SQLite Experiment History store
│   │   └── exporters.py               # CSV & multi-page PDF Report exporters
│   └── gui/
│       ├── registry.py                # Algorithm metadata & factory registry
│       ├── theme.py                   # Modern ttk styling
│       ├── main_window.py             # Main window + sidebar navigation
│       └── screens/                   # Screens 1–6 (dashboard, select, config, monitor, charts, history)
└── tests/
    ├── conftest.py
    ├── test_dataset.py
    ├── test_kmeans_core.py
    ├── test_kmeans_engines.py
    ├── test_monitoring_and_metrics.py
    ├── test_visualization.py
    ├── test_history_and_export.py
    └── test_benchmarks_and_gui.py
```

## Setup & Virtual Environment (Recommended: `uv`)

### 1. Install `uv` (if not already installed)

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Create the virtual environment and sync dependencies

```powershell
# Creates .venv automatically and installs all runtime + dev dependencies
uv sync
```

*(Optional activation if you prefer running commands without `uv run`:)*
```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

## Running the Application

### Launch the 6-Screen Desktop GUI
```powershell
uv run python gui_app.py
```

### Run the Unified Benchmark Suite
```powershell
# Fast end-to-end verification across K-Means, Graph Processing, and Monte Carlo
uv run python benchmarks/run_benchmarks.py --profile quick

# Full PDF-scale benchmarks (K-Means 10K/100K/1M, Graph densities, Monte Carlo 100K/1M/10M)
uv run python benchmarks/run_benchmarks.py --profile full
```

All outputs are saved automatically to:
- `data/experiments.db` (SQLite Experiment History)
- `reports/charts/*.png` (All comparison charts)
- `reports/experiments.csv` (CSV export)
- `reports/performance_report.pdf` (Multi-page PDF report with embedded charts)
- `reports/benchmark_summary.md` (Markdown summary tables)

## Linting & Testing

```powershell
uv run ruff check src tests benchmarks gui_app.py
uv run pytest
```
