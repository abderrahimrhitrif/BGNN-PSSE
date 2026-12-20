"""Benchmark classical WLS state estimation and GNN inference latency.

The classical benchmark solves AC power flow and WLS state estimation on
pandapower networks. The GNN benchmark times the committed deterministic and
probabilistic checkpoints on the processed test split. Results are written to
``benchmark_results.json`` for plotting with ``plot_latency_comparison.py``.
"""

import argparse
import json
import os
import platform
import time
import warnings

import numpy as np
import pandapower as pp
import pandapower.networks as pn
import torch
from torch_geometric.loader import DataLoader

from create_graph import PowerGridDataset
from model import PowerGridGNN
from model_prob import BayesianPowerGridGNN


def _load_case(case_name):
    if case_name == "case30":
        return pn.case30()
    if case_name == "case300":
        return pn.case300()
    if case_name == "case1354pegase":
        return pn.case1354pegase()
    raise ValueError(f"Unknown case: {case_name}")


def setup_observable_measurements(net):
    """Create an observable measurement set: V at all buses, P/Q on all branches."""
    net.measurement = net.measurement.iloc[0:0]

    for bus in net.bus.index:
        pp.create_measurement(
            net, "v", "bus", net.res_bus.at[bus, "vm_pu"], 0.01, bus
        )

    for line in net.line.index:
        pp.create_measurement(
            net,
            "p",
            "line",
            net.res_line.at[line, "p_from_mw"],
            1.0,
            line,
            side="from",
        )
        pp.create_measurement(
            net,
            "q",
            "line",
            net.res_line.at[line, "q_from_mvar"],
            1.0,
            line,
            side="from",
        )

    for trafo in net.trafo.index:
        pp.create_measurement(
            net,
            "p",
            "trafo",
            net.res_trafo.at[trafo, "p_hv_mw"],
            1.0,
            trafo,
            side="hv",
        )
        pp.create_measurement(
            net,
            "q",
            "trafo",
            net.res_trafo.at[trafo, "q_hv_mvar"],
            1.0,
            trafo,
            side="hv",
        )


def benchmark_classical(case_name, num_samples=20, noise_std=0.001):
    net = _load_case(case_name)
    pp.runpp(net, numba=False, verbose=False)
    if not net.converged:
        raise RuntimeError(f"Base power flow did not converge for {case_name}")

    setup_observable_measurements(net)
    base_meas = net.measurement["value"].values.copy()

    # Warm-up
    pp.runpp(net, numba=False, verbose=False)
    net.measurement["value"] = base_meas
    pp.estimation.estimate(net, algorithm="wls", init="flat")

    pf_times = []
    for _ in range(num_samples):
        start = time.perf_counter()
        pp.runpp(net, numba=False, verbose=False)
        pf_times.append(time.perf_counter() - start)

    wls_times = []
    wls_iterations = []
    rng = np.random.default_rng(0)
    for _ in range(num_samples):
        net.measurement["value"] = base_meas + rng.normal(
            0, noise_std, size=len(base_meas)
        )
        start = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = pp.estimation.estimate(
                    net,
                    algorithm="wls",
                    init="flat",
                    maximum_iterations=50,
                )
            elapsed = time.perf_counter() - start
            if result.get("success", False):
                wls_times.append(elapsed)
                wls_iterations.append(result.get("num_iterations"))
        except Exception:
            continue
    net.measurement["value"] = base_meas

    def _summary(times):
        if not times:
            return None
        arr = np.asarray(times)
        return {
            "mean_ms": float(arr.mean() * 1000.0),
            "median_ms": float(np.median(arr) * 1000.0),
            "std_ms": float(arr.std() * 1000.0),
            "min_ms": float(arr.min() * 1000.0),
            "max_ms": float(arr.max() * 1000.0),
            "samples": int(len(arr)),
        }

    return {
        "case": case_name,
        "buses": int(len(net.bus)),
        "branches": int(len(net.line) + len(net.trafo)),
        "ac_power_flow": _summary(pf_times),
        "wls": _summary(wls_times),
        "wls_mean_iterations": (
            float(np.mean(wls_iterations)) if wls_iterations else None
        ),
    }


def _timed_forward(fn, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0, out


def benchmark_gnn(
    root="./",
    gnn_samples=100,
    mc_samples=30,
    deterministic_ckpt="best_powergrid_gnn.pth",
    probabilistic_ckpt="best_bayesian_powergrid_gnn.pth",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dataset = PowerGridDataset(root=root, dataset_type="test")
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    sample = test_dataset[0]
    var_in_dim = sample["variable"].x.shape[1]
    factor_in_dim = sample["factor"].x.shape[1]
    num_variable_nodes = sample["variable"].x.shape[0]
    num_factor_nodes = sample["factor"].x.shape[0]

    det_model = None
    if os.path.exists(deterministic_ckpt):
        det_model = PowerGridGNN(
            var_in_dim=var_in_dim,
            factor_in_dim=factor_in_dim,
            hidden_dim=32,
            readout_units=16,
            output_units=1,
            num_iterations=3,
        ).to(device)
        det_model.load_state_dict(
            torch.load(deterministic_ckpt, map_location=device, weights_only=True)
        )
        det_model.eval()

    prob_model = None
    if os.path.exists(probabilistic_ckpt):
        prob_model = BayesianPowerGridGNN(
            var_in_dim=var_in_dim,
            factor_in_dim=factor_in_dim,
            hidden_dim=32,
            readout_units=16,
            output_units=1,
            num_iterations=3,
        ).to(device)
        prob_model.load_state_dict(
            torch.load(probabilistic_ckpt, map_location=device, weights_only=True)
        )
        prob_model.eval()

    n_eval = min(gnn_samples, len(test_dataset))
    batches = []
    for i, batch in enumerate(test_loader):
        if i >= n_eval:
            break
        batches.append(batch.to(device))

    results = {
        "dataset": {
            "root": root,
            "split": "test",
            "num_graphs_total": int(len(test_dataset)),
            "num_graphs_timed": int(n_eval),
            "variable_nodes_per_graph": int(num_variable_nodes),
            "factor_nodes_per_graph": int(num_factor_nodes),
            "variable_feature_dim": int(var_in_dim),
            "factor_feature_dim": int(factor_in_dim),
        },
        "device": str(device),
    }

    if det_model is not None:
        with torch.no_grad():
            for batch in batches[: min(5, n_eval)]:
                det_model(batch.x_dict, batch.edge_index_dict)
            times = []
            for batch in batches:
                elapsed, _ = _timed_forward(
                    lambda b=batch: det_model(b.x_dict, b.edge_index_dict),
                    device,
                )
                times.append(elapsed)
        arr = np.asarray(times)
        results["deterministic_gnn"] = {
            "checkpoint": deterministic_ckpt,
            "mean_ms": float(arr.mean()),
            "median_ms": float(np.median(arr)),
            "std_ms": float(arr.std()),
            "min_ms": float(arr.min()),
            "max_ms": float(arr.max()),
        }

    if prob_model is not None:
        with torch.no_grad():
            for batch in batches[: min(5, n_eval)]:
                prob_model(batch.x_dict, batch.edge_index_dict)

            single_times = []
            for batch in batches:
                elapsed, _ = _timed_forward(
                    lambda b=batch: prob_model(b.x_dict, b.edge_index_dict),
                    device,
                )
                single_times.append(elapsed)
            arr_single = np.asarray(single_times)

            mc_times = []
            for batch in batches:
                elapsed, _ = _timed_forward(
                    lambda b=batch: prob_model.predict_with_uncertainty(
                        b.x_dict, b.edge_index_dict, T=mc_samples
                    ),
                    device,
                )
                mc_times.append(elapsed)
            arr_mc = np.asarray(mc_times)

        results["pfgnn"] = {
            "checkpoint": probabilistic_ckpt,
            "single_pass": {
                "mean_ms": float(arr_single.mean()),
                "median_ms": float(np.median(arr_single)),
                "std_ms": float(arr_single.std()),
                "min_ms": float(arr_single.min()),
                "max_ms": float(arr_single.max()),
            },
            "mc_dropout": {
                "T": int(mc_samples),
                "mean_ms": float(arr_mc.mean()),
                "median_ms": float(np.median(arr_mc)),
                "std_ms": float(arr_mc.std()),
                "min_ms": float(arr_mc.min()),
                "max_ms": float(arr_mc.max()),
            },
        }

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark WLS and GNN state estimation.")
    parser.add_argument("--classical-samples", type=int, default=20)
    parser.add_argument("--gnn-samples", type=int, default=100)
    parser.add_argument("--mc-samples", type=int, default=30)
    parser.add_argument("--output", type=str, default="benchmark_results.json")
    parser.add_argument(
        "--include-large",
        action="store_true",
        help="Also benchmark the PEGASE 1354-bus case (slower).",
    )
    args = parser.parse_args()

    results = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "pandapower": pp.__version__,
        },
        "classical": {},
    }

    for case_name in ["case300", "case30"]:
        print(f"Benchmarking classical solvers on {case_name}...")
        results["classical"][case_name] = benchmark_classical(
            case_name, num_samples=args.classical_samples
        )
    if args.include_large:
        print("Benchmarking classical solvers on case1354pegase...")
        results["classical"]["case1354pegase"] = benchmark_classical(
            "case1354pegase", num_samples=max(1, args.classical_samples // 2)
        )

    print("Benchmarking GNN inference on processed test split...")
    results["gnn"] = benchmark_gnn(
        root="./",
        gnn_samples=args.gnn_samples,
        mc_samples=args.mc_samples,
    )

    # Select the matching classical case for the WLS vs PFGNN comparison.
    gnn_nodes = results["gnn"]["dataset"]["variable_nodes_per_graph"]
    case_for_comparison = "case300" if gnn_nodes == 600 else "case30" if gnn_nodes == 60 else None
    if (
        case_for_comparison is not None
        and case_for_comparison in results["classical"]
        and "pfgnn" in results["gnn"]
    ):
        wls = results["classical"][case_for_comparison]["wls"]
        pfgnn = results["gnn"]["pfgnn"]["single_pass"]
        if wls is not None:
            results["comparison"] = {
                "case": case_for_comparison,
                "wls_mean_ms": wls["mean_ms"],
                "pfgnn_mean_ms": pfgnn["mean_ms"],
                "speedup": wls["mean_ms"] / pfgnn["mean_ms"],
            }

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved benchmark results to {args.output}")
    for case_name, case_res in results["classical"].items():
        pf = case_res["ac_power_flow"]
        wls = case_res["wls"]
        print(f"\n{case_name}:")
        print(f"  AC power flow: {pf['mean_ms']:.2f} ms" if pf else "  AC power flow: failed")
        print(f"  WLS:           {wls['mean_ms']:.2f} ms" if wls else "  WLS: failed")
    if "deterministic_gnn" in results["gnn"]:
        print(f"\nDeterministic GNN: {results['gnn']['deterministic_gnn']['mean_ms']:.2f} ms")
    if "pfgnn" in results["gnn"]:
        print(f"PFGNN single pass: {results['gnn']['pfgnn']['single_pass']['mean_ms']:.2f} ms")
        print(
            f"PFGNN MC (T={args.mc_samples}): "
            f"{results['gnn']['pfgnn']['mc_dropout']['mean_ms']:.2f} ms"
        )
    if "comparison" in results:
        comp = results["comparison"]
        print(
            f"\nComparison on {comp['case']}: WLS {comp['wls_mean_ms']:.2f} ms vs "
            f"PFGNN {comp['pfgnn_mean_ms']:.2f} ms ({comp['speedup']:.2f}x)"
        )


if __name__ == "__main__":
    main()
