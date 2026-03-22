import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# file paths
BASE = "/content/drive/MyDrive/t1d_dataset"
TRAIN_CSV = f"{BASE}/train_dataset.csv"
VAL_CSV = f"{BASE}/val_dataset.csv"

# trajectory settings
DT = 3.0
SUBSAMPLE = 4
BG_CLIP_MIN = 30.0
BG_CLIP_MAX = 400.0

# X0 is not observed, so start it at zero
X0_INIT = 0.0


# clean the dataframe first
def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["BG"] = df["BG"].clip(lower=BG_CLIP_MIN, upper=BG_CLIP_MAX)
    df["insulin"] = df["insulin"].fillna(0.0)
    df["CHO"] = df["CHO"].fillna(0.0)
    return df


# pull out one full trajectory per patient and scenario
def extract_trajectories(df: pd.DataFrame) -> dict:
    groups = df.groupby(["patient_id", "scenario"], sort=False)

    G_list = []
    I_list = []
    D_list = []
    s0_list = []
    ids = []

    for (pid, scen), grp in groups:
        grp = grp.sort_values("Time").reset_index(drop=True)

        grp = grp.iloc[::SUBSAMPLE].reset_index(drop=True)

        G = grp["BG"].values.astype(np.float32)
        I = grp["insulin"].values.astype(np.float32)
        D = grp["CHO"].values.astype(np.float32)

        G0 = float(G[0])
        I0 = float(I[0])
        s0 = np.array([G0, X0_INIT, I0], dtype=np.float32)

        G_list.append(G)
        I_list.append(I)
        D_list.append(D)
        s0_list.append(s0)
        ids.append(f"{pid}_{scen}")

    T = min(len(g) for g in G_list)

    G_all = np.stack([g[:T] for g in G_list], axis=0)
    I_all = np.stack([i[:T] for i in I_list], axis=0)
    D_all = np.stack([d[:T] for d in D_list], axis=0)
    s0_all = np.stack(s0_list, axis=0)

    t_all = np.arange(T, dtype=np.float32) * DT * SUBSAMPLE

    return {
        "G": G_all,
        "I": I_all,
        "D": D_all,
        "s0": s0_all,
        "t": t_all,
        "ids": ids,
        "T": T,
    }


# each dataset item is one full trajectory
class DPTrajectoryDataset(Dataset):
    def __init__(self, data: dict):
        self.s0 = torch.tensor(data["s0"], dtype=torch.float32)
        self.D = torch.tensor(data["D"], dtype=torch.float32)
        self.I = torch.tensor(data["I"], dtype=torch.float32)
        self.G = torch.tensor(data["G"], dtype=torch.float32)
        self.t_span = torch.tensor(data["t"], dtype=torch.float32)
        self.ids = data["ids"]

    def __len__(self):
        return len(self.s0)

    def __getitem__(self, idx):
        return (
            self.s0[idx],
            self.D[idx],
            self.I[idx],
            self.G[idx],
            self.t_span
        )


# full pipeline for loading DP data
def load_dp_data(
    train_csv: str = TRAIN_CSV,
    val_csv: str = VAL_CSV,
    batch_size: int = 16,
    num_workers: int = 2
) -> tuple:
    print("Loading CSVs...")
    df_tr = pd.read_csv(train_csv)
    df_va = pd.read_csv(val_csv)
    print(f"Train: {df_tr.shape} | Val: {df_va.shape}")

    df_tr = _clean(df_tr)
    df_va = _clean(df_va)

    print("Extracting trajectories...")
    data_tr = extract_trajectories(df_tr)
    data_va = extract_trajectories(df_va)

    train_ds = DPTrajectoryDataset(data_tr)
    val_ds = DPTrajectoryDataset(data_va)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=DEVICE.type == "cuda"
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=DEVICE.type == "cuda"
    )

    meta = {
        "t_span": data_tr["t"],
        "T": data_tr["T"],
        "BG_mean": float(df_tr["BG"].mean()),
        "BG_std": float(df_tr["BG"].std()),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "DT_eff": DT * SUBSAMPLE,
    }

    print("\nDP Data Summary")
    print(f"Train trajectories: {meta['n_train']}")
    print(f"Val trajectories: {meta['n_val']}")
    print(f"Timesteps per traj: {meta['T']} ({meta['T'] * meta['DT_eff'] / 60:.1f} hours)")
    print(f"Effective dt: {meta['DT_eff']:.0f} min")
    print(f"BG mean/std: {meta['BG_mean']:.1f} / {meta['BG_std']:.1f} mg/dL")

    return train_loader, val_loader, meta


if __name__ == "__main__":
    train_loader, val_loader, meta = load_dp_data(batch_size=4)
    s0, D, u, G_true, t = next(iter(train_loader))

    print("\nBatch shapes:")
    print(f"s0: {s0.shape}")
    print(f"D: {D.shape}")
    print(f"u: {u.shape}")
    print(f"G_true: {G_true.shape} range [{G_true.min():.1f}, {G_true.max():.1f}] mg/dL")
    print(f"t: {t.shape} [{t[0]:.0f}, {t[-1]:.0f}] min")
    print(f"\ns0[0] = G0={s0[0,0]:.1f} X0={s0[0,1]:.3f} I0={s0[0,2]:.4f}")