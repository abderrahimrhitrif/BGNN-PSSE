import argparse
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch_geometric.loader import DataLoader

from create_graph import PowerGridDataset
from model_prob import BayesianPowerGridGNN


def calculate_test_set_results(
    predictions_mu_list,
    predictions_var_total_list,
    predictions_var_epi_list,
    predictions_var_alea_list,
    true_values_list,
):
    MSEs = []
    NLLs = []
    eps = 1e-6

    for i in range(len(predictions_mu_list)):
        mu = predictions_mu_list[i]
        var = predictions_var_total_list[i]
        trues = true_values_list[i]

        mse = np.mean(np.square(trues - mu))
        MSEs.append(mse)

        var_safe = var + eps
        nll = 0.5 * np.mean(
            np.log(var_safe) + np.square(trues - mu) / var_safe
        )
        NLLs.append(nll)

    all_var_total = np.concatenate(predictions_var_total_list)
    all_var_epi = np.concatenate(predictions_var_epi_list)
    all_var_alea = np.concatenate(predictions_var_alea_list)

    print("\n--- TEST SET METRICS ---")
    print(f"Average MSE:              {np.mean(MSEs):.9f}")
    print(f"Average NLL:              {np.mean(NLLs):.9f}")
    print(f"Average Total Variance:   {np.mean(all_var_total):.9f}")
    print(f"Average Epistemic Var:    {np.mean(all_var_epi):.9f}")
    print(f"Average Aleatoric Var:    {np.mean(all_var_alea):.9f}")
    print(f"Max Total Variance:       {np.max(all_var_total):.9f}")
    print(f"Min Total Variance:       {np.min(all_var_total):.9f}")
    print("------------------------\n")


def plot_results_for_one_test_example(
    predictions_mu_list,
    predictions_var_total_list,
    true_values_list,
    example_id,
):
    mu = predictions_mu_list[example_id]
    var = predictions_var_total_list[example_id]
    trues = true_values_list[example_id]

    std = np.sqrt(var)
    upper_bound = mu + 2 * std
    lower_bound = mu - 2 * std

    mse = np.mean(np.square(trues - mu))
    print(f"MSE first example ({example_id}): {mse:.9f}")

    linewidth = 1
    plt.figure(figsize=(10, 5))
    plt.plot(range(len(trues)), trues, color="blue", label="True Values", linewidth=linewidth)
    plt.plot(range(len(mu)), mu, color="red", label="Predicted Mean (mu)", linewidth=linewidth)
    plt.fill_between(
        range(len(mu)),
        lower_bound,
        upper_bound,
        color="red",
        alpha=0.2,
        label="95% Predictive Interval (± 2σ)",
    )
    plt.legend()
    plt.title(f"Test Example {example_id} - Probabilistic Predictions")
    plt.xlabel("Node Index")
    plt.ylabel("Target Value")

    os.makedirs("data/test", exist_ok=True)
    save_path = os.path.join("data/test", "singleTestSampleSetRezPerNodeID.png")
    plt.savefig(save_path)
    print(f"Plot saved successfully to: {save_path}")
    plt.clf()


def predict(mc_samples=30):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running predictions on device: {device}")
    print(f"MC dropout samples per graph: {mc_samples}")

    print("Loading test dataset...")
    test_dataset = PowerGridDataset(root="./", dataset_type="test")
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    sample_data = test_dataset[0]
    var_in_dim = sample_data["variable"].x.shape[1]
    factor_in_dim = sample_data["factor"].x.shape[1]

    model = BayesianPowerGridGNN(
        var_in_dim=var_in_dim,
        factor_in_dim=factor_in_dim,
        hidden_dim=32,
        readout_units=16,
        output_units=1,
    ).to(device)

    model_path = "best_bayesian_powergrid_gnn.pth"
    if not os.path.exists(model_path):
        print(
            f"[!] Error: {model_path} not found. You must run train_and_evai.py first."
        )
        return

    print("Loading trained weights...")
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    model.eval()

    predictions_mu_whole_test_set = []
    predictions_var_total_whole_test_set = []
    predictions_var_epi_whole_test_set = []
    predictions_var_alea_whole_test_set = []
    true_values_whole_test_set = []
    snapshot_times = []

    print("Running inference...")
    total_start = time.time()

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            snapshot_start = time.time()

            out = model.predict_with_uncertainty(
                batch.x_dict, batch.edge_index_dict, T=mc_samples
            )

            if device.type == "cuda":
                torch.cuda.synchronize()
            snapshot_end = time.time()
            snapshot_times.append(snapshot_end - snapshot_start)

            mu = out["mu"].cpu().squeeze().numpy()
            var_total = out["var_total"].cpu().squeeze().numpy()
            var_epi = out["var_epistemic"].cpu().squeeze().numpy()
            var_alea = out["var_aleatoric"].cpu().squeeze().numpy()
            trues = batch["variable"].y.cpu().squeeze().numpy()

            predictions_mu_whole_test_set.append(mu)
            predictions_var_total_whole_test_set.append(var_total)
            predictions_var_epi_whole_test_set.append(var_epi)
            predictions_var_alea_whole_test_set.append(var_alea)
            true_values_whole_test_set.append(trues)

    total_end = time.time()

    print("\n--- TIMING METRICS (MC inference) ---")
    print(f"Total Test Set Time: {total_end - total_start:.4f} seconds")
    print(f"Per-Snapshot Average: {np.mean(snapshot_times):.6f} seconds")
    print(f"Per-Snapshot Min:     {np.min(snapshot_times):.6f} seconds")
    print(f"Per-Snapshot Max:     {np.max(snapshot_times):.6f} seconds")
    print("-------------------------------------\n")

    calculate_test_set_results(
        predictions_mu_whole_test_set,
        predictions_var_total_whole_test_set,
        predictions_var_epi_whole_test_set,
        predictions_var_alea_whole_test_set,
        true_values_whole_test_set,
    )

    plot_results_for_one_test_example(
        predictions_mu_whole_test_set,
        predictions_var_total_whole_test_set,
        true_values_whole_test_set,
        example_id=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mc-samples", type=int, default=30)
    args = parser.parse_args()
    predict(mc_samples=args.mc_samples)
