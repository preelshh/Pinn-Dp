import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# file paths
BASE = "/content/drive/MyDrive/t1d_dataset"
TRAIN_CSV = f"{BASE}/train_dataset.csv"
VAL_CSV = f"{BASE}/val_dataset.csv"

# window sizes
INPUT_WINDOW = 60
OUTPUT_HORIZON = 5
FEATURES = ["BG", "insulin", "CHO"]
N_FEATURES = len(FEATURES)

# clipping range for BG
BG_CLIP_MIN = 30.0
BG_CLIP_MAX = 400.0


# clean the dataframe before training
def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["BG"] = df["BG"].clip(lower=BG_CLIP_MIN, upper=BG_CLIP_MAX)
    df["insulin"] = df["insulin"].fillna(0.0)
    df["CHO"] = df["CHO"].fillna(0.0)
    return df


# get normalization values from training data only
def compute_norm_stats(df: pd.DataFrame) -> dict:
    stats = {}
    for col in FEATURES:
        stats[f"{col}_mean"] = float(df[col].mean())
        stats[f"{col}_std"] = float(df[col].std()) + 1e-8
    return stats


# apply z-score normalization
def apply_norm(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    df = df.copy()
    for col in FEATURES:
        df[col] = (df[col] - stats[f"{col}_mean"]) / stats[f"{col}_std"]
    return df


# turn normalized BG back into mg/dL
def inverse_norm_BG(arr: np.ndarray, stats: dict) -> np.ndarray:
    return arr * stats["BG_std"] + stats["BG_mean"]


# build sliding windows for each trajectory
def extract_windows(
    df: pd.DataFrame,
    input_window: int = INPUT_WINDOW,
    output_horizon: int = OUTPUT_HORIZON
) -> tuple:
    X_list = []
    y_list = []

    grouped = df.groupby(["patient_id", "scenario"], sort=False)

    for _, grp in grouped:
        vals = grp[FEATURES].values.astype(np.float32)
        bg_idx = FEATURES.index("BG")

        n_steps = len(vals)
        max_start = n_steps - input_window - output_horizon

        for start in range(max_start + 1):
            end = start + input_window
            fut_end = end + output_horizon

            X_list.append(vals[start:end])
            y_list.append(vals[end:fut_end, bg_idx])

    X = np.stack(X_list, axis=0)
    y = np.stack(y_list, axis=0)

    return X, y


# dataset wrapper for pytorch
class GlucoseWindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# full data loading pipeline
def load_pinn_data(
    train_csv: str = TRAIN_CSV,
    val_csv: str = VAL_CSV,
    batch_size: int = 512,
    num_workers: int = 2
) -> tuple:
    print("Loading CSVs...")
    df_tr = pd.read_csv(train_csv)
    df_va = pd.read_csv(val_csv)
    print(f"Train raw: {df_tr.shape} | Val raw: {df_va.shape}")

    df_tr = _clean(df_tr)
    df_va = _clean(df_va)

    stats = compute_norm_stats(df_tr)

    df_tr_n = apply_norm(df_tr, stats)
    df_va_n = apply_norm(df_va, stats)

    print("Extracting windows...")
    X_tr, y_tr = extract_windows(df_tr_n)
    X_va, y_va = extract_windows(df_va_n)
    print(f"Train windows: {X_tr.shape} | Val windows: {X_va.shape}")

    train_ds = GlucoseWindowDataset(X_tr, y_tr)
    val_ds = GlucoseWindowDataset(X_va, y_va)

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

    tir_raw = ((df_tr["BG"] >= 70) & (df_tr["BG"] <= 180)).mean() * 100

    print("\nIngestion summary")
    print(f"Train windows: {len(train_ds):,}")
    print(f"Val windows: {len(val_ds):,}")
    print(f"Input shape: (batch, {INPUT_WINDOW}, {N_FEATURES})")
    print(f"Output shape: (batch, {OUTPUT_HORIZON})")
    print(f"BG mean/std: {stats['BG_mean']:.1f} / {stats['BG_std']:.1f} mg/dL")
    print(f"Insulin mean/std: {stats['insulin_mean']:.4f} / {stats['insulin_std']:.4f}")
    print(f"TIR train raw: {tir_raw:.1f}%")

    return train_loader, val_loader, stats


if __name__ == "__main__":
    train_loader, val_loader, stats = load_pinn_data()
    X_batch, y_batch = next(iter(train_loader))
    print("\nSample batch:")
    print(f"X: {X_batch.shape} dtype={X_batch.dtype}")
    print(f"y: {y_batch.shape} dtype={y_batch.dtype}")
    print(f"Normalization stats: {stats}")