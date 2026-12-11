# Benchmark Results Summary (`full` profile)

- **Total Experiment Runs:** 40
- **Fastest Overall Mode:** `sequential`

## Execution Mode Overview

| Mode | Runs | Avg Time (s) | Avg Speedup | Avg Efficiency (%) | Peak RAM (MB) | Worker Util (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| sequential | 11 | 0.1609 | 1.00x | 100.0% | 150.6 | 50.4% |
| multicore | 17 | 1.6839 | 0.07x | 1.8% | 394.0 | 3.1% |
| distributed | 12 | 2.5771 | 0.05x | 1.4% | 542.4 | 1.9% |

## Detailed Runs

| ID | Algorithm | Mode | Size | Workers | Chunk | Time (s) | Speedup | OK/Fail | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `33153d766b` | K-Means Clustering | sequential | 10,000 | 1 | 1,250 | 0.0106 | 1.00x | 2/0 |  |
| `572fbf18ce` | K-Means Clustering | multicore | 10,000 | 4 | 1,250 | 1.3244 | 0.01x | 16/0 |  |
| `85c4fb0c1d` | K-Means Clustering | distributed | 10,000 | 4 | 1,250 | 2.3748 | 0.00x | 16/0 |  |
| `011a9941c8` | K-Means Clustering | sequential | 100,000 | 1 | 12,500 | 0.3553 | 1.00x | 25/0 |  |
| `8bfed45ab4` | K-Means Clustering | multicore | 100,000 | 4 | 12,500 | 1.5687 | 0.23x | 200/0 |  |
| `6065c3d5ac` | K-Means Clustering | distributed | 100,000 | 4 | 12,500 | 3.4644 | 0.10x | 200/0 |  |
| `ddda201363` | K-Means Clustering | sequential | 1,000,000 | 1 | 125,000 | 0.3602 | 1.00x | 2/0 |  |
| `e458a32136` | K-Means Clustering | multicore | 1,000,000 | 4 | 125,000 | 1.5005 | 0.24x | 16/0 |  |
| `ccbd4baf79` | K-Means Clustering | distributed | 1,000,000 | 4 | 125,000 | 2.4042 | 0.15x | 16/0 |  |
| `9c38feab5e` | K-Means Clustering | multicore | 10,000 | 4 | 100 | 1.0935 | 0.01x | 300/0 | scheduling=static |
| `77cba2f711` | K-Means Clustering | multicore | 10,000 | 4 | 100 | 1.2075 | 0.01x | 300/0 | scheduling=dynamic |
| `6788cdd28f` | K-Means Clustering | multicore | 10,000 | 4 | 100 | 1.1719 | 0.01x | 300/0 | chunk_size=100 |
| `991bbe037e` | K-Means Clustering | multicore | 10,000 | 4 | 1,000 | 1.0851 | 0.01x | 30/0 | chunk_size=1000 |
| `c2b5fc163b` | K-Means Clustering | multicore | 10,000 | 4 | 10,000 | 1.0816 | 0.01x | 12/0 | chunk_size=10000 |
| `c961772772` | K-Means Clustering | multicore | 10,000 | 4 | 50,000 | 1.0777 | 0.01x | 12/0 | chunk_size=50000 |
| `7c83b65c9c` | K-Means Clustering | distributed | 10,000 | 4 | 1,250 | 2.3650 | 0.00x | 24/1 | fault_tolerance_demo |
| `07d3b290f3` | Graph Processing - BFS | sequential | 1,000 | 1 | 125 | 0.0068 | 1.00x | 1/0 |  |
| `a3478a9a1a` | Graph Processing - BFS | multicore | 1,000 | 4 | 125 | 2.4896 | 0.00x | 14/0 |  |
| `cffdb25376` | Graph Processing - BFS | distributed | 1,000 | 4 | 125 | 2.3282 | 0.00x | 14/0 |  |
| `6810b0d230` | Graph Processing - Shortest Path | sequential | 1,000 | 1 | 125 | 0.0074 | 1.00x | 1/0 |  |
| `57459c0691` | Graph Processing - Shortest Path | multicore | 1,000 | 4 | 125 | 1.8079 | 0.00x | 5/0 |  |
| `5a19253190` | Graph Processing - Shortest Path | distributed | 1,000 | 4 | 125 | 2.3420 | 0.00x | 5/0 |  |
| `2d4416fa1e` | Graph Processing - PageRank | sequential | 1,000 | 1 | 125 | 0.0371 | 1.00x | 1/0 |  |
| `b154631d6d` | Graph Processing - PageRank | multicore | 1,000 | 4 | 125 | 3.5115 | 0.01x | 216/0 |  |
| `dc4d5e87d1` | Graph Processing - PageRank | distributed | 1,000 | 4 | 125 | 3.4966 | 0.01x | 216/0 |  |
| `663f22afb4` | Graph Processing - PageRank | sequential | 1,000 | 1 | 125 | 0.0364 | 1.00x | 1/0 |  |
| `8e23cda74c` | Graph Processing - PageRank | multicore | 1,000 | 4 | 125 | 3.4011 | 0.01x | 72/0 |  |
| `d2265a3c40` | Graph Processing - PageRank | distributed | 1,000 | 4 | 125 | 2.6347 | 0.01x | 72/0 |  |
| `771bb39e51` | Graph Processing - Degree Centrality | sequential | 1,000 | 1 | 125 | 0.0065 | 1.00x | 1/0 |  |
| `23f8ca6144` | Graph Processing - Degree Centrality | multicore | 1,000 | 4 | 125 | 2.5145 | 0.00x | 8/0 |  |
| `73e38ca928` | Graph Processing - Degree Centrality | distributed | 1,000 | 4 | 125 | 2.2041 | 0.00x | 8/0 |  |
| `f3883d6f72` | Monte Carlo Simulation | sequential | 100,000 | 1 | 6,250 | 0.0293 | 1.00x | 16/0 |  |
| `1d11bb480a` | Monte Carlo Simulation | multicore | 100,000 | 4 | 6,250 | 1.1095 | 0.03x | 16/0 |  |
| `7a526dc221` | Monte Carlo Simulation | distributed | 100,000 | 4 | 6,250 | 2.3453 | 0.01x | 16/0 |  |
| `1c8095f8c0` | Monte Carlo Simulation | sequential | 1,000,000 | 1 | 62,500 | 0.0985 | 1.00x | 16/0 |  |
| `9dc76f6168` | Monte Carlo Simulation | multicore | 1,000,000 | 4 | 62,500 | 1.1947 | 0.08x | 16/0 |  |
| `149b53f8bf` | Monte Carlo Simulation | distributed | 1,000,000 | 4 | 62,500 | 2.2239 | 0.04x | 16/0 |  |
| `295b7ca064` | Monte Carlo Simulation | sequential | 10,000,000 | 1 | 625,000 | 0.8215 | 1.00x | 16/0 |  |
| `926a357d6d` | Monte Carlo Simulation | multicore | 10,000,000 | 4 | 625,000 | 1.4868 | 0.55x | 16/0 |  |
| `bb0b4b7a37` | Monte Carlo Simulation | distributed | 10,000,000 | 4 | 625,000 | 2.7415 | 0.30x | 16/0 |  |
