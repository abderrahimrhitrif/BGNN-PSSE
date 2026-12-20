# BGNN-PSSE: A Probabilistic Factor-Graph Graph Neural Network for Power System State Estimation

**Author:** [Abderrahim Rhitrif](https://github.com/abderrahimrhitrif)  
**Email:** [rhitrif.abderrahim@gmail.com](mailto:rhitrif.abderrahim@gmail.com)  
**Repository:** <https://github.com/abderrahimrhitrif/BGNN-PSSE>  
**License:** [MIT](LICENSE)  
**Status:** Research prototype

---

## Abstract

Power System State Estimation (PSSE) is a critical process for real-time grid monitoring and control, providing operators with accurate voltage magnitudes and phase angles across the network. Classical Weighted Least Squares (WLS) solvers are mathematically sound but scale poorly as grids grow in size and sensor density. Recent advances in Graph Neural Networks (GNNs) have demonstrated compelling inference-speed gains by encoding the grid's non-Euclidean topology directly into the learning architecture. However, leading GNN-based state estimators remain deterministic: they produce point predictions with no associated confidence measures, a critical deficiency in a safety-critical domain that is highly subjected to sensor noise and operational anomalies.

This thesis proposes an Assumed Density Filtering Graph Neural Network (ADF-GNN) framework that augments message-passing GNNs with principled analytical probabilistic inference, enabling the simultaneous quantification of aleatoric uncertainty (sensor noise) and epistemic uncertainty (model ignorance). To achieve this, the architecture propagates both state means and variances concurrently through the bipartite factor graph representation using analytical moment matching. An early stochastic dropout layer enables epistemic uncertainty quantification via Monte Carlo Dropout (MCD), while a Zero-Variance Alignment training strategy ensures the analytical variance equations collapse during training, preventing uncertainty estimation from interfering with or degrading the primary state prediction task.

The framework is evaluated on the IEEE 30-bus grid system under standard SCADA and PMU measurement noise characteristics. Results demonstrate that the proposed ADF-GNN achieves an average test Mean Squared Error (MSE) of $1.72 \times 10^{-5}$, which represents an approximately 10.5-fold improvement in prediction error reduction over a comparable Deep Neural Network (DNN) baseline, proving that explicit topological graph encoding is vital for grid state estimation. Furthermore, the model produces well-calibrated uncertainty estimates, achieving a Negative Log-Likelihood (NLL) of $-3.9909$, outperforming the DNN baseline NLL of $-2.4286$. Computationally, the GNN maintains linear $O(n)$ complexity with a per-snapshot average latency of 31.84 ms under full uncertainty quantification ($T = 5$ runs), which is approximately 1.8 times faster than traditional WLS solvers (57.28 ms), and drops to just 6.37 ms in point-estimation mode ($T = 1$ run), representing a 9.0-fold speedup. These results present the ADF-GNN as a highly robust, scalable, and uncertainty-aware solution for real-time grid monitoring.

**Keywords:** Power System State Estimation (PSSE), Graph Neural Networks (GNN), Bipartite Factor Graphs, Assumed Density Filtering (ADF), Uncertainty Quantification, Monte Carlo Dropout, Real-time Grid Monitoring.

---

## 1. Overview

Power system state estimation infers bus voltage magnitudes and phase angles from noisy, redundant measurements. Classical WLS estimators solve a nonlinear least-squares problem iteratively and can become computationally expensive for large networks or real-time contingency analysis. This project investigates whether heterogeneous graph neural networks can learn a fast amortized estimator directly from measurement graphs while optionally providing predictive uncertainty.

The main contributions of this repository are:

- A synthetic IEEE 300-bus scenario generator built on `pandapower` with controlled load, generation, and measurement noise.
- A heterogeneous factor-graph representation of the SE problem using PyTorch Geometric `HeteroData`, with variable nodes, factor nodes, bipartite measurement–variable edges, and variable–variable edges.
- A deterministic heterogeneous GNN baseline (`model.py`) trained with mean squared error.
- A probabilistic PFGNN (`model_prob.py`) with separate mean and variance readout heads, a decoupled residual-regression objective, and MC dropout applied to the shared hidden representation.
- Evaluation and benchmarking utilities for point accuracy, Gaussian negative log-likelihood (NLL), predictive variance, and inference latency.

---

## 2. Repository Structure

| Path | Description |
| --- | --- |
| `generate_dataset.py` | Generates synthetic IEEE 300-bus operating scenarios and measurement datasets with `pandapower`. |
| `create_graph.py` | Converts raw CSV datasets and binary Jacobian support into heterogeneous PyTorch Geometric graphs (`PowerGridDataset`). |
| `model.py` | Deterministic heterogeneous GNN (`PowerGridGNN`). |
| `model_prob.py` | Probabilistic PFGNN (`BayesianPowerGridGNN`) with dual mean/variance heads and MC dropout. |
| `train.py` | Training script for the deterministic model; saves `best_powergrid_gnn.pth`. |
| `train_and_evai.py` | Training script for the probabilistic model; saves `best_bayesian_powergrid_gnn.pth`. |
| `predict.py` | Inference and MSE evaluation for the deterministic model. |
| `predict_prob.py` | MC-dropout inference, MSE/NLL/variance evaluation, and uncertainty plotting for the probabilistic model. |
| `benchmark_wls.py` | Benchmarks AC power flow, WLS state estimation, and GNN inference; writes `benchmark_results.json`. |
| `plot_latency_comparison.py` | Produces the latency comparison bar chart from `benchmark_results.json`. |
| `makegraphs.py` | Generates the model architecture diagram with Graphviz. |
| `processed/` | Preprocessed PyTorch Geometric datasets (`train_data.pt`, `validation_data.pt`, `test_data.pt`). |
| `IEEE300/` | Measurement metadata files (`*_NumMeasurements.txt`); generated CSV data and `Jacobian.npz` are not tracked. |
| `best_powergrid_gnn.pth` | Deterministic model checkpoint. |
| `best_bayesian_powergrid_gnn.pth` | Probabilistic model checkpoint. |
| `benchmark_results.json` | Measured benchmark results used by the plotting script. |
| `bayesian_gnn_graph_style.{png,pdf}` | Architecture diagram. |
| `latency_comparison.png` | Latency comparison figure generated from `benchmark_results.json`. |
| `pyproject.toml`, `uv.lock`, `.python-version` | Locked Python environment definition. |
| `setup.sh` | Environment setup script using `uv sync --frozen`. |
| `LICENSE` | MIT license text. |

---

## 3. Methodology

### 3.1 Synthetic Scenario Generation

`generate_dataset.py` uses `pandapower.networks.case300()` as the base network and solves the AC power flow with `pandapower.runpp`. The default generation parameters are:

| Parameter | Value |
| --- | --- |
| Number of scenarios | 10,000 |
| Train / validation / test split | 7,000 / 1,500 / 1,500 (70% / 15% / 15%) |
| Random seed | 42 |
| Load scaling | `N(1.0, 0.05)` applied to active and reactive load, clipped to `[0.5, 1.5]` |
| Generator active-power scaling | `N(1.0, 0.03)`, clipped to `[0.5, 1.5]` |
| Non-converged power flows | Rejected and resampled |

For each converged scenario, the ground-truth state vector is the rectangular voltage representation

$$
x = \begin{bmatrix} \mathrm{Re}(V) \\ \mathrm{Im}(V) \end{bmatrix}
  = \begin{bmatrix} |V|\cos\theta \\ |V|\sin\theta \end{bmatrix}
  \in \mathbb{R}^{2N_{\text{bus}}},
$$

which has dimension $2 \times 300 = 600$.

The noiseless measurement vector contains three groups:

1. Active-power flows at the from-end of all branches (lines and transformers): 411 measurements.
2. Active-power injections at all buses: 300 measurements.
3. Voltage phase angles at all non-slack buses: 299 measurements.

This yields $M = 411 + 300 + 299 = 1010$ measurements per scenario. Measurement noise is additive Gaussian with zero mean and variance

$$
\sigma_i^2 =
\begin{cases}
(0.01\,|z_i| + 10^{-4})^2, & \text{branch active-power flow or bus active-power injection},\\
(0.005 + 10^{-4})^2, & \text{bus voltage angle}.
\end{cases}
$$

A sparse topology-based covariance vector is also constructed for measurement pairs that are electrically or structurally related. Correlations are set to $\rho_{\text{line}} = 0.3$, $\rho_{\text{pinj}} = 0.25$, $\rho_{\text{angle}} = 0.2$, and $\rho_{\text{cross}} = 0.35$, with pairwise covariance

$$
\mathrm{Cov}(i,j) = \rho_{ij}\sqrt{\sigma_i^2 \sigma_j^2}.
$$

For each split, `generate_dataset.py` saves:

- `*_Estimate.csv`: ground-truth state vectors.
- `*_Measurement.csv`: noisy measurement vectors.
- `*_Variance.csv`: measurement variances.
- `*_Covariance.csv`: covariance descriptors.
- `*_NumMeasurements.txt`: five-line metadata containing the numbers of line-flow measurements, bus-injection measurements, angle measurements, graphs in the split, and buses.
- `Jacobian.npz`: sparse binary Jacobian support matrix (shared by all scenarios of the fixed topology), stored as row/column index arrays.

The generator accepts `--num-samples`, `--output-dir`, and `--seed` arguments for reproducible subset generation.

### 3.2 Heterogeneous Factor-Graph Construction

`create_graph.py` converts each scenario into a PyTorch Geometric `HeteroData` object with two node types:

- **Variable nodes (`variable`):** one node per scalar state component. Node features consist of a constant bias term and a binary encoding of the node index (for 600 nodes, 10 bits give 11 input features per variable node). The ground-truth state is stored as `data['variable'].y`.
- **Factor nodes (`factor`):** one node per measurement. Each factor node has three features: the measurement value, a scaled log-variance descriptor $\log_{10}(\sigma^2)/10$, and a scaled covariance descriptor.

Edges are constructed as follows:

- **Factor–variable edges:** Non-zero entries of the binary Jacobian support define edges from factor nodes to variable nodes, with reverse edges for the opposite direction.
- **Variable–variable edges:** The binary adjacency $A_{vv} = \mathbf{1}(J^\top J > 0)$ connects variable nodes that share at least one measurement factor.

Because the topology is fixed across scenarios, the edge indices are built once from `Jacobian.npz` and reused for every graph in the split. A legacy fallback for dense `*_Jacobian.csv` files is also supported. The resulting graph contains three edge types: `('factor', 'to', 'variable')`, `('variable', 'to', 'factor')`, and `('variable', 'to', 'variable')`.

### 3.3 Deterministic BGNN Baseline

`model.py` implements `PowerGridGNN`, a heterogeneous GNN with the following architecture:

1. **Input encoders:** Linear projections from variable and factor feature spaces to a 32-dimensional hidden space.
2. **Message passing:** Three iterations. Each iteration first updates variable nodes using `GATConv` over factor→variable and variable→variable edges with sum aggregation, followed by a Linear–ReLU update network and a residual connection. Factor nodes are then updated using `GATConv` over variable→factor edges, again with a Linear–ReLU update and residual connection.
3. **Readout:** A two-layer MLP (`32 → 16 → 1`) maps the final variable-node embeddings to scalar state estimates.

Training (`train.py`) minimizes mean squared error with AdamW (learning rate $10^{-3}$, weight decay $10^{-4}$), batch size 32, gradient clipping (norm 1.0, value 0.5), and up to 500 epochs. A `ReduceLROnPlateau` scheduler halves the learning rate after 5 epochs without validation MSE improvement (minimum learning rate $10^{-6}$), and early stopping is triggered after 30 epochs of stagnation. The best checkpoint is saved as `best_powergrid_gnn.pth`.

### 3.4 Probabilistic PFGNN

`model_prob.py` implements `BayesianPowerGridGNN`, which shares the encoder and three-stage heterogeneous message-passing backbone of the deterministic model and replaces the readout with two heads:

- A **mean head** $\mu_\theta(h)$ predicting the state estimate.
- A **variance head** producing a positive predictive variance through $\sigma^2_\theta(h) = \mathrm{softplus}(\cdot) + 10^{-6}$.

MC dropout ($p = 0.05$) is applied to the shared variable-node hidden representation before both readout heads, so repeated stochastic forward passes produce both epistemic and aleatoric uncertainty estimates.

Training (`train_and_evai.py`) uses a decoupled residual-regression objective rather than optimizing the Gaussian NLL directly:

$$
\begin{aligned}
\mathcal{L}
&= \mathrm{MSE}\!\left(\mu_\theta, y\right)
+ \lambda_{\text{var}}\,
  \mathrm{MSE}\!\left(\sigma^2_\theta,\,
  \mathrm{stopgrad}\!\left[(y-\mu_\theta)^2\right]\right),\\
\lambda_{\text{var}} &= 10^{-4}.
\end{aligned}
$$

The Gaussian NLL

$$
\mathrm{NLL} = \frac{1}{2}\left[
\log(\sigma^2 + \epsilon) + \frac{(y-\mu)^2}{\sigma^2 + \epsilon}
\right]
$$

is computed and logged during training and reported during evaluation. Optimization uses AdamW (learning rate $10^{-3}$), batch size 32, up to 300 epochs, gradient clipping with norm 1.0, a `ReduceLROnPlateau` scheduler (factor 0.5, patience 5, minimum learning rate $10^{-6}$), and early stopping after 30 epochs without validation MSE improvement. The best checkpoint is saved as `best_bayesian_powergrid_gnn.pth`.

`BayesianPowerGridGNN.predict_with_uncertainty(..., T=30)` performs $T$ stochastic forward passes and returns:

- `mu`: mean of the sampled mean predictions.
- `var_epistemic`: variance of the sampled mean predictions.
- `var_aleatoric`: mean of the sampled variance-head outputs.
- `var_total`: sum of epistemic and aleatoric variance.

`predict_prob.py` uses this method with a configurable `--mc-samples` argument (default 30) and reports MSE, Gaussian NLL, and the uncertainty decomposition on the test split.

### 3.5 Benchmark Suite

`benchmark_wls.py` measures:

- AC power flow (`pandapower.runpp`) on `case300` and `case30`.
- WLS state estimation (`pandapower.estimation.estimate`, algorithm `"wls"`, flat start) on the same observable measurement sets.
- Deterministic GNN inference on the processed test split.
- PFGNN single-pass inference and PFGNN MC-dropout inference ($T=30$) on the processed test split.

The classical benchmark creates an observable measurement set with voltage measurements at all buses and active/reactive power-flow measurements on all lines and transformers. Measurement noise is resampled for each WLS run. Results, including per-method mean/median/standard deviation/min/max latencies and environment metadata, are written to `benchmark_results.json`. `plot_latency_comparison.py` reads this JSON file and generates `latency_comparison.png`; latency values are no longer hard-coded.

---

## 4. Dataset Summary

### 4.1 IEEE 300-Bus Generator Configuration

| Property | Value |
| --- | --- |
| Test system | IEEE 300-bus (`pandapower.networks.case300`) |
| Default operating scenarios | 10,000 converged AC power-flow samples |
| Default split | 7,000 train / 1,500 validation / 1,500 test |
| State variables | 600 (real and imaginary parts of 300 bus voltages) |
| Measurements | 1,010 (411 branch active-power flows, 300 bus active-power injections, 299 non-slack bus angles) |
| Graph node types | 600 variable nodes, 1,010 factor nodes |
| Raw CSV data | Not included in the repository (`*.csv` is ignored by `.gitignore`) |

### 4.2 Committed Development Artifacts

The checked-in `processed/*.pt` files and the two committed checkpoints correspond to a compact **30-bus development split**:

| Property | Value |
| --- | --- |
| Graphs | 1,000 train / 100 validation / 100 test |
| Variable nodes per graph | 60 (30 buses × real/imaginary components) |
| Factor nodes per graph | 100 |
| Variable feature dimension | 7 (constant feature + 6-bit node-index encoding) |
| Factor feature dimension | 3 |
| Matching checkpoints | `best_powergrid_gnn.pth`, `best_bayesian_powergrid_gnn.pth` |

These artifacts enable immediate smoke tests, evaluation, and benchmarking. To run the full IEEE 300-bus configuration, regenerate the dataset with `generate_dataset.py`, remove the old `processed/*.pt` files, run `create_graph.py`, and retrain both models.

---

## 5. Requirements and Installation

The environment is pinned with `pyproject.toml` and `uv.lock` and uses Python 3.12. The locked dependencies include PyTorch 2.11.0 (CPU index), PyTorch Geometric 2.7.0, `pandapower` 3.4.0, NumPy, pandas, Matplotlib, `tqdm`, `category_encoders`, and Graphviz.

```bash
# One-step setup (requires uv on PATH)
./setup.sh

# Or manually:
uv sync --frozen
source .venv/bin/activate
```

`setup.sh` runs `uv sync --frozen`, creates `.venv`, and prints activation instructions. If `uv` is not installed, install it following <https://docs.astral.sh/uv/getting-started/installation/>. The lock targets CPU-only PyTorch; for GPU execution, adjust the PyTorch index/source in `pyproject.toml` and re-lock.

Graphviz's system `dot` executable is only required to regenerate the architecture diagram with `makegraphs.py`; the Python `graphviz` package is already included in the lock.

---

## 6. Usage

Run commands from the repository root, either after activating `.venv` or with `uv run`.

### 6.1 Data Generation and Graph Construction

```bash
# Generate the default IEEE 300-bus dataset (10,000 scenarios) into IEEE300/
uv run python generate_dataset.py

# Optional: generate a smaller reproducible subset
uv run python generate_dataset.py --num-samples 1000 --output-dir ./IEEE300 --seed 42

# Remove any previously processed graphs before rebuilding from new raw data
rm -f processed/train_data.pt processed/validation_data.pt processed/test_data.pt

# Convert raw CSVs and Jacobian.npz into processed/*.pt graphs
uv run python create_graph.py
```

### 6.2 Deterministic Baseline

```bash
# Train the deterministic model (saves best_powergrid_gnn.pth)
uv run python train.py

# Evaluate on the test set and generate a prediction plot under data/test/
uv run python predict.py
```

### 6.3 Probabilistic PFGNN

```bash
# Train the probabilistic model (saves best_bayesian_powergrid_gnn.pth)
uv run python train_and_evai.py

# Evaluate MSE, Gaussian NLL, and uncertainty decomposition (default T=30)
uv run python predict_prob.py

# Optional: choose the number of MC dropout samples
uv run python predict_prob.py --mc-samples 10
```

### 6.4 Benchmarks and Figures

```bash
# Measure classical solvers and GNN inference latency; writes benchmark_results.json
uv run python benchmark_wls.py

# Optional: include the larger PEGASE 1354-bus classical benchmark
uv run python benchmark_wls.py --include-large

# Regenerate the latency figure from benchmark_results.json
uv run python plot_latency_comparison.py

# Regenerate the architecture diagram (requires Graphviz dot)
uv run python makegraphs.py
```

---

## 7. Evaluation Metrics and Results

The evaluation scripts report:

- **Mean squared error (MSE):** average squared error between predicted and true state components.
- **Gaussian negative log-likelihood (NLL):** proper scoring rule combining mean accuracy and predictive variance calibration.
- **Predictive variance statistics:** mean, minimum, and maximum total variance, plus epistemic and aleatoric components.
- **Inference latency:** mean/median/standard deviation/min/max per-graph runtime for GNN inference and average solve times for WLS/AC power flow.

### 7.1 Architecture

![Probabilistic factor-graph GNN architecture](bayesian_gnn_graph_style.png)

### 7.2 Measured Latency Results

The following values are read from `benchmark_results.json` (CPU-only environment: Python 3.12.15, PyTorch 2.11.0+cpu, `pandapower` 3.4.0, Linux x86_64; 20 classical samples per case and 100 GNN test graphs):

| Case / Model | Mean Latency |
| --- | --- |
| IEEE 300-bus AC power flow | 67.66 ms |
| IEEE 300-bus WLS | 120.63 ms |
| IEEE 30-bus AC power flow | 36.90 ms |
| IEEE 30-bus WLS | 51.20 ms |
| Deterministic GNN (committed 30-bus test split) | 3.73 ms |
| PFGNN single pass (committed 30-bus test split) | 4.27 ms |
| PFGNN MC dropout, $T=30$ (committed 30-bus test split) | 125.65 ms |

Because the committed GNN checkpoints and processed test split are 30-bus artifacts, the like-for-like latency comparison is on the IEEE 30-bus case: **WLS 51.20 ms vs. PFGNN single-pass 4.27 ms (≈12.0× speedup)** on this CPU. MC-dropout inference with $T=30$ passes costs 125.65 ms and is slower than WLS on this hardware. The IEEE 300-bus GNN latency must be re-measured after regenerating the 300-bus dataset and retraining the models.

![Measured latency comparison](latency_comparison.png)

### 7.3 Smoke-Test Evaluation on Committed 30-Bus Artifacts

Running `predict.py` and `predict_prob.py` against the committed 30-bus test split gives:

| Model | Metric | Value |
| --- | --- | --- |
| Deterministic GNN | Average test MSE | $7.53 \times 10^{-6}$ |
| PFGNN ($T=30$) | Average test MSE | $1.15 \times 10^{-3}$ |
| PFGNN ($T=30$) | Average test NLL | $-1.742$ |
| PFGNN ($T=30$) | Mean total predictive variance | $0.0317$ |
| PFGNN ($T=30$) | Mean epistemic / aleatoric variance | $0.0286$ / $0.00318$ |

These numbers characterize the committed 30-bus artifacts only and should not be interpreted as IEEE 300-bus results. MC-dropout metrics vary across runs because dropout remains stochastic during inference.

---

## 8. Limitations and Scope

- **Simulated data only:** All scenarios are generated with `pandapower`. The repository has not been validated on physical SCADA/PMU telemetry or utility grid data.
- **Single topology:** The graph structure is derived from one fixed topology per test case. Topology changes, switching operations, contingencies, and bad-data attacks are not modeled.
- **Approximate uncertainty:** Predictive uncertainty is produced by a heteroscedastic variance head and MC dropout. The decomposition is approximate and depends on the dropout configuration and number of MC samples.
- **Development artifacts:** The committed processed datasets and checkpoints are 30-bus artifacts. Reproducing the full IEEE 300-bus results requires regenerating the dataset and retraining the models with the provided scripts.
- **Hardware-dependent latency:** Benchmark timings are measured on CPU and depend on hardware, software versions, batch size, and warm-up behavior.

---

## 9. Reproducibility

- The Python environment is pinned by `pyproject.toml`, `uv.lock`, and `.python-version`; `setup.sh` performs a frozen sync.
- Dataset generation uses a fixed default seed (42) and supports `--seed`, `--num-samples`, and `--output-dir`.
- Graph construction is deterministic for a fixed dataset and topology.
- Benchmark results, including environment metadata, are saved to `benchmark_results.json` and the latency figure is regenerated directly from that file.
- Checkpoint names are standardized: `best_powergrid_gnn.pth` for the deterministic model and `best_bayesian_powergrid_gnn.pth` for the probabilistic model.

---

## 10. Citation

If this repository contributes to academic work, please cite it as software. No associated paper or DOI is included in the repository; if a publication exists, cite that as well.

```bibtex
@misc{rhitrif_bgnn_psse,
  author       = {Rhitrif, Abderrahim},
  title        = {{BGNN-PSSE}: A Probabilistic Factor-Graph Graph Neural Network for Power System State Estimation},
  howpublished = {\url{https://github.com/abderrahimrhitrif/BGNN-PSSE}},
  note         = {GitHub repository},
  year         = {2026}
}
```

---

## 11. License

This project is released under the [MIT License](LICENSE). Copyright (c) 2026 Abderrahim Rhitrif.

---

## 12. Contact

**Abderrahim Rhitrif**  
Email: [rhitrif.abderrahim@gmail.com](mailto:rhitrif.abderrahim@gmail.com)  
GitHub: [@abderrahimrhitrif](https://github.com/abderrahimrhitrif)  
Repository: <https://github.com/abderrahimrhitrif/BGNN-PSSE>

---

## Acknowledgements

This project builds on `pandapower` for power-system modeling and on PyTorch and PyTorch Geometric for graph representation learning and message passing.
