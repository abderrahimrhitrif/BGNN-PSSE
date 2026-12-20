import os
from csv import reader

import category_encoders as ce
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData, InMemoryDataset
from tqdm import tqdm


# ==========================================
# 1. HELPER FUNCTIONS
# ==========================================
def encode_variable_node_indices(numVariableNodes):
    """Binary-encode variable node indices as additional node features."""
    data = pd.DataFrame({"nodeIdx": [i for i in range(numVariableNodes)]})
    encoder = ce.BaseNEncoder(cols=["nodeIdx"], return_df=False, base=2)
    return encoder.fit_transform(data)


def _split_prefix(datasetType):
    if datasetType == "test":
        return "Test"
    if datasetType == "validation":
        return "Validation"
    return "Training"


def _load_jacobian_support(data_dir, prefix, numMeasurements, numVariableNodes):
    """Return (rows, cols) of nonzero entries in the binary Jacobian support.

    New datasets store a single topology support matrix in ``Jacobian.npz``
    because the measurement-to-variable connectivity is shared by all graphs
    of a fixed network. Legacy datasets stored one dense ``*_Jacobian.csv``
    block per graph; that format is still supported as a fallback.
    """
    npz_path = os.path.join(data_dir, "Jacobian.npz")
    if os.path.exists(npz_path):
        with np.load(npz_path) as jac:
            rows = jac["rows"].astype(np.int64)
            cols = jac["cols"].astype(np.int64)
        return rows, cols

    csv_path = os.path.join(data_dir, f"{prefix}_Jacobian.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Neither {npz_path} nor {csv_path} was found. "
            "Run generate_dataset.py before create_graph.py."
        )

    rows, cols = [], []
    with open(csv_path, "r") as read_obj:
        csv_reader = reader(read_obj)
        for r, line in enumerate(csv_reader):
            if r >= numMeasurements:
                break
            for c, element in enumerate(line):
                if abs(float(element)) > 0.0001:
                    rows.append(r)
                    cols.append(c)
    return np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)


def read_from_wls_se_files(datasetType, data_dir):
    prefix = _split_prefix(datasetType)

    with open(os.path.join(data_dir, f"{prefix}_Estimate.csv"), "r") as read_obj:
        estimate_rows = list(reader(read_obj))

    with open(os.path.join(data_dir, f"{prefix}_Measurement.csv"), "r") as read_obj:
        measurement_rows = list(reader(read_obj))

    with open(os.path.join(data_dir, f"{prefix}_Variance.csv"), "r") as read_obj:
        variance_rows = list(reader(read_obj))

    with open(os.path.join(data_dir, f"{prefix}_Covariance.csv"), "r") as read_obj:
        covariance_rows = list(reader(read_obj))

    with open(os.path.join(data_dir, f"{prefix}_NumMeasurements.txt"), "r") as file1:
        lines = [line.strip() for line in file1.readlines() if line.strip()]

    if len(lines) < 5:
        raise ValueError(
            f"{prefix}_NumMeasurements.txt must contain 5 lines: "
            "numLineP, numPInj, numTheta, numGraphs, numBuses."
        )

    numLinePMeasurements = int(lines[0])
    numPInjMeasurements = int(lines[1])
    numThetaMeasurements = int(lines[2])
    numGraphs = int(lines[3])
    numVariableNodes = int(lines[4]) * 2  # Vreal and Vimag
    numMeasurements = (
        numLinePMeasurements + numPInjMeasurements + numThetaMeasurements
    )

    return (
        numGraphs,
        numVariableNodes,
        numMeasurements,
        estimate_rows,
        measurement_rows,
        variance_rows,
        covariance_rows,
    )


# ==========================================
# 2. DATASET CLASS
# ==========================================
class PowerGridDataset(InMemoryDataset):
    def __init__(self, root, dataset_type, transform=None, pre_transform=None):
        self.dataset_type = dataset_type
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(
            self.processed_paths[0], weights_only=False
        )

    @property
    def raw_dir(self):
        return os.path.join(self.root, "IEEE300")

    @property
    def processed_file_names(self):
        return [f"{self.dataset_type}_data.pt"]

    def process(self):
        data_list = []

        print(f"Loading {self.dataset_type} CSVs into memory...")
        (
            numGraphs,
            numVariableNodes,
            numMeasurements,
            estimate_rows,
            measurement_rows,
            variance_rows,
            covariance_rows,
        ) = read_from_wls_se_files(self.dataset_type, self.raw_dir)

        jac_rows, jac_cols = _load_jacobian_support(
            self.raw_dir,
            _split_prefix(self.dataset_type),
            numMeasurements,
            numVariableNodes,
        )
        edge_index_fv = torch.tensor(
            np.vstack([jac_rows, jac_cols]), dtype=torch.long
        ).contiguous()
        edge_index_vf = edge_index_fv.flip(0).contiguous()

        binary_jacob = torch.zeros(
            (numMeasurements, numVariableNodes), dtype=torch.float
        )
        if edge_index_fv.numel() > 0:
            binary_jacob[edge_index_fv[0], edge_index_fv[1]] = 1.0
        adj_vv = torch.matmul(binary_jacob.t(), binary_jacob)
        edge_index_vv = torch.nonzero(adj_vv > 0).t().contiguous()

        flat_start = torch.ones((numVariableNodes, 1), dtype=torch.float)
        encoded_indices = torch.tensor(
            encode_variable_node_indices(numVariableNodes), dtype=torch.float
        )
        variable_features = torch.cat([flat_start, encoded_indices], dim=-1)

        print(
            f"Vectorizing {numGraphs} graphs into HeteroData objects "
            f"({self.dataset_type})..."
        )
        for iGraph in tqdm(range(numGraphs), desc=f"Processing {self.dataset_type}"):
            data = HeteroData()

            # Variables
            est_row = [float(x) for x in estimate_rows[iGraph]]
            x_vars = torch.tensor(est_row, dtype=torch.float).view(-1, 1)
            data["variable"].x = variable_features
            data["variable"].y = x_vars

            # Factors
            meas = torch.tensor(
                [float(x) for x in measurement_rows[iGraph]], dtype=torch.float
            )
            var = (
                torch.log10(
                    torch.tensor(
                        [float(x) for x in variance_rows[iGraph]], dtype=torch.float
                    )
                )
                / 10.0
            )
            cov_temp = torch.tensor(
                [float(x) for x in covariance_rows[iGraph]], dtype=torch.float
            )
            cov = torch.repeat_interleave(cov_temp, 2) * 10.0
            data["factor"].x = torch.stack([meas, var, cov], dim=-1)

            # Bipartite and augmented edges
            data["factor", "to", "variable"].edge_index = edge_index_fv.clone()
            data["variable", "to", "factor"].edge_index = edge_index_vf.clone()
            data["variable", "to", "variable"].edge_index = edge_index_vv.clone()

            data_list.append(data)

        print("Saving compiled dataset to disk...")
        torch.save(self.collate(data_list), self.processed_paths[0])


if __name__ == "__main__":
    print("Starting PyG Dataset generation...")

    train_dataset = PowerGridDataset(root="./", dataset_type="train")
    val_dataset = PowerGridDataset(root="./", dataset_type="validation")
    test_dataset = PowerGridDataset(root="./", dataset_type="test")

    print(f"Success! Train graphs: {len(train_dataset)}")
    print(f"Success! Validation graphs: {len(val_dataset)}")
    print(f"Success! Test graphs: {len(test_dataset)}")
