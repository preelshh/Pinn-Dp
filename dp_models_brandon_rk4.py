
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torchdiffeq import odeint

from dp_data_ingestion import load_dp_data, DEVICE, DT, SUBSAMPLE

torch.manual_seed(42)
np.random.seed(42)


H_THRESH = 80.0    # glucose secretion threshold [mg/dL]
GB       = 80.0    # basal glucose [mg/dL]


LIT_PARAMS = {
    "p1":    0.028,
    "p2":    0.025,
    "p3":    5e-5,
    "n":     0.090,
    "gamma": 0.006,
}


THETA_MIN = torch.tensor([1e-4, 1e-4, 1e-8, 1e-4, 1e-4])
THETA_MAX = torch.tensor([0.10, 0.10, 1e-3, 0.50, 0.05])

class AugmentationMLP(nn.Module):
    
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        # Initialise to near-zero so ODE starts close to pure Bergman
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, G, X, I, t_norm):
        inp = torch.stack([G, X, I, t_norm.expand_as(G)], dim=-1)
        return self.net(inp).squeeze(-1)


class NeuralODEFunc(nn.Module):
    
    def __init__(self, theta_raw: nn.Parameter,
                 augment_mlp:  nn.Module,
                 D_seq:        torch.Tensor,
                 u_seq:        torch.Tensor,
                 t_seq:        torch.Tensor):
        super().__init__()
        self.theta_raw   = theta_raw    # (5,) unconstrained
        self.augment_mlp = augment_mlp
        self.D_seq       = D_seq        # (B, T) or (T,)
        self.u_seq       = u_seq
        self.t_seq       = t_seq        # (T,) time points [min]
        self.T_max       = float(t_seq[-1])

    def _interp(self, seq: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        
        t_clamped = t.clamp(0.0, self.T_max)
        idx_f     = t_clamped / self.T_max * (len(self.t_seq) - 1)
        idx_lo    = idx_f.long().clamp(0, len(self.t_seq) - 2)
        idx_hi    = (idx_lo + 1).clamp(0, len(self.t_seq) - 1)
        w         = (idx_f - idx_lo.float()).unsqueeze(-1)   # (1, 1)

        if seq.dim() == 2:   # (B, T)
            lo = seq[:, idx_lo]
            hi = seq[:, idx_hi]
        else:                 # (T,)
            lo = seq[idx_lo].expand(self.D_seq.shape[0])
            hi = seq[idx_hi].expand(self.D_seq.shape[0])

        return lo + w.squeeze(-1) * (hi - lo)

    def forward(self, t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        G = s[:, 0]; X = s[:, 1]; I = s[:, 2]

        # Constrain θ to positive physiological range
        theta = torch.nn.functional.softplus(self.theta_raw)
        t_min = THETA_MIN.to(s.device)
        t_max = THETA_MAX.to(s.device)
        theta = torch.clamp(theta, t_min, t_max)

        p1    = theta[0]; p2 = theta[1]; p3 = theta[2]
        n     = theta[3]; gamma = theta[4]

        D = self._interp(self.D_seq, t)
        u = self._interp(self.u_seq, t)

        # Normalised time for MLP input (in [0, 1])
        t_norm = (t / self.T_max).expand(G.shape[0])

        # Augmented Bergman equations
        f_aug = self.augment_mlp(G, X, I, t_norm)

        dGdt = -(p1 + X) * G + p1 * GB + D + f_aug
        dXdt = -p2 * X + p3 * I
        dIdt = -n * I + gamma * torch.relu(G - H_THRESH) + u

        return torch.stack([dGdt, dXdt, dIdt], dim=-1)


class NeuralODE(nn.Module):

    def __init__(self, augment_hidden: int = 32):
        super().__init__()

        # Global learnable parameters — initialised from literature values
        # Stored as unconstrained values; softplus applied in ODE func
        # softplus^{-1}(x) = log(exp(x) - 1) ≈ log(x) for small x
        init_raw = torch.tensor([
            np.log(np.exp(LIT_PARAMS["p1"])    - 1),
            np.log(np.exp(LIT_PARAMS["p2"])    - 1),
            np.log(np.exp(LIT_PARAMS["p3"])    - 1),
            np.log(np.exp(LIT_PARAMS["n"])     - 1),
            np.log(np.exp(LIT_PARAMS["gamma"]) - 1),
        ], dtype=torch.float32)
        self.theta_raw   = nn.Parameter(init_raw)
        self.augment_mlp = AugmentationMLP(hidden=augment_hidden)

    def forward(self, s0: torch.Tensor,
                D_seq: torch.Tensor,
                u_seq: torch.Tensor,
                t_span: torch.Tensor) -> tuple:
        
        ode_func = NeuralODEFunc(
            theta_raw   = self.theta_raw,
            augment_mlp = self.augment_mlp,
            D_seq       = D_seq,
            u_seq       = u_seq,
            t_seq       = t_span,
        )

        # traj shape: (T, B, 3)
        traj = odeint(
            ode_func,
            s0,
            t_span,
            method         = "rk4",
        )

        G_pred = traj[:, :, 0].permute(1, 0)   # (B, T)

        theta = torch.clamp(
            torch.nn.functional.softplus(self.theta_raw),
            THETA_MIN.to(s0.device),
            THETA_MAX.to(s0.device),
        )
        return G_pred, theta

    def get_params(self) -> dict:
        """Return current learned parameter values as a dict."""
        theta = torch.clamp(
            torch.nn.functional.softplus(self.theta_raw),
            THETA_MIN.to(self.theta_raw.device),
            THETA_MAX.to(self.theta_raw.device),
        ).detach().cpu().numpy()
        return {k: float(v) for k, v in
                zip(["p1", "p2", "p3", "n", "gamma"], theta)}



class FlowMatchingNet(nn.Module):
   
    def __init__(self, traj_len: int, cond_dim: int = 4,
                 hidden: int = 256, n_layers: int = 4):
        super().__init__()
        self.traj_len = traj_len

        # Input: [z (traj_len), τ (1), cond (cond_dim)]
        in_dim = traj_len + 1 + cond_dim

        layers = [nn.Linear(in_dim, hidden), nn.SiLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Linear(hidden, traj_len)]

        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, tau: torch.Tensor,
                cond: torch.Tensor) -> torch.Tensor:
        
        inp = torch.cat([z, tau, cond], dim=-1)
        return self.net(inp)

    def build_cond(self, s0: torch.Tensor,
                   D_seq: torch.Tensor,
                   u_seq: torch.Tensor) -> torch.Tensor:
        
        G0     = s0[:, 0:1]
        I0     = s0[:, 2:3]
        D_mean = D_seq.mean(dim=1, keepdim=True)
        u_mean = u_seq.mean(dim=1, keepdim=True)
        return torch.cat([G0, I0, D_mean, u_mean], dim=-1)   # (B, 4)

    def sample(self, cond: torch.Tensor,
               n_steps: int = 100,
               n_samples: int = 1) -> torch.Tensor:
        
        B = cond.shape[0]
        all_samples = []

        for _ in range(n_samples):
            z = torch.randn(B, self.traj_len, device=cond.device)
            dtau = 1.0 / n_steps

            for step in range(n_steps):
                tau = torch.full((B, 1), step * dtau, device=cond.device)
                v   = self(z, tau, cond)
                z   = z + dtau * v

            all_samples.append(z)

        return torch.stack(all_samples, dim=0)   # (n_samples, B, T)



def train_neural_ode(model:        NeuralODE,
                     train_loader,
                     val_loader,
                     meta:         dict,
                     n_epochs:     int   = 25,
                     lr:           float = 1e-3,
                     save_dir:     str   = None) -> list:
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=1e-5)

    t_span = torch.tensor(meta["t_span"], dtype=torch.float32,
                           device=DEVICE)
    history   = []
    nan_count = 0

    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches  = 0

        for s0_b, D_b, u_b, G_b, _ in train_loader:
            s0_b = s0_b.to(DEVICE); D_b = D_b.to(DEVICE)
            u_b  = u_b.to(DEVICE);  G_b = G_b.to(DEVICE)

            # Debug on very first batch
            if epoch == 1 and n_batches == 0:
                print(f"\n── NeuralODE debug (epoch 1, batch 0) ──")
                print(f"  s0[0]   = {s0_b[0].cpu().tolist()}")
                print(f"  G_true  : min={G_b.min():.1f}  max={G_b.max():.1f}")
                params = model.get_params()
                print(f"  θ init  : {params}")

            G_pred, theta = model(s0_b, D_b, u_b, t_span)

            if epoch == 1 and n_batches == 0:
                print(f"  G_pred  : min={G_pred.min():.2f}  max={G_pred.max():.2f}  "
                      f"nan={G_pred.isnan().any().item()}")

            loss = torch.mean((G_pred - G_b) ** 2)

            if torch.isnan(loss) or torch.isinf(loss):
                nan_count += 1
                if nan_count <= 3:
                    print(f"  NaN loss epoch={epoch}  "
                          f"G_pred range=[{G_pred.min():.1f},{G_pred.max():.1f}]")
                optimizer.zero_grad()
                n_batches += 1
                continue

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.detach().item()
            n_batches  += 1

        scheduler.step()

        avg_loss = total_loss / max(n_batches, 1)
        val_rmse = evaluate_neural_ode_rmse(model, val_loader, t_span)
        params   = model.get_params()
        history.append({"loss": avg_loss, "val_rmse": val_rmse, **params})

        if epoch % 5 == 0 or epoch <= 3:
            nan_s = f"  [{nan_count} NaN]" if nan_count > 0 else ""
            print(f"Epoch {epoch:3d} | loss={avg_loss:.4e} | "
                  f"val_RMSE={val_rmse:.2f} mg/dL | "
                  f"p1={params['p1']:.4f} n={params['n']:.4f}{nan_s}")
            nan_count = 0

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "neural_ode.pt")
        torch.save(model.state_dict(), path)
        print(f"Saved → {path}")

    return history


def evaluate_neural_ode_rmse(model, val_loader, t_span: torch.Tensor) -> float:
    model.eval()
    sq_errors, n = 0.0, 0

    with torch.no_grad():
        for s0_b, D_b, u_b, G_b, _ in val_loader:
            s0_b = s0_b.to(DEVICE); D_b = D_b.to(DEVICE)
            u_b  = u_b.to(DEVICE);  G_b = G_b.to(DEVICE)

            G_pred, _ = model(s0_b, D_b, u_b, t_span)

            if G_pred.isnan().any():
                continue

            sq_errors += float(((G_pred - G_b) ** 2).sum().detach())
            n         += G_pred.numel()

    model.train()
    return float(np.sqrt(sq_errors / n)) if n > 0 else float("nan")



def train_flow_matching(model:        FlowMatchingNet,
                        train_loader,
                        val_loader,
                        meta:         dict,
                        n_epochs:     int   = 25,
                        lr:           float = 1e-3,
                        save_dir:     str   = None) -> list:
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=1e-5)

    history = []

    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches  = 0

        for s0_b, D_b, u_b, G_b, _ in train_loader:
            s0_b = s0_b.to(DEVICE); D_b = D_b.to(DEVICE)
            u_b  = u_b.to(DEVICE);  G_b = G_b.to(DEVICE)

            B, T = G_b.shape

            # Build conditioning context
            cond = model.build_cond(s0_b, D_b, u_b)   # (B, 4)

            # Sample noise and flow time
            z_0 = torch.randn_like(G_b)
            tau = torch.rand(B, 1, device=DEVICE)

            # Linear interpolation path
            z_tau = (1 - tau) * z_0 + tau * G_b

            # Target vector field
            u_t = G_b - z_0

            # Predicted vector field
            v = model(z_tau, tau, cond)

            loss = torch.mean((v - u_t) ** 2)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.detach().item()
            n_batches  += 1

        scheduler.step()

        avg_loss = total_loss / max(n_batches, 1)

        # Validation: sample one trajectory per val sample and compute RMSE
        val_rmse = evaluate_flow_matching_rmse(model, val_loader)
        history.append({"loss": avg_loss, "val_rmse": val_rmse})

        if epoch % 5 == 0 or epoch <= 3:
            print(f"Epoch {epoch:3d} | FM loss={avg_loss:.4e} | "
                  f"val_RMSE={val_rmse:.2f} mg/dL")

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "flow_matching.pt")
        torch.save(model.state_dict(), path)
        print(f"Saved → {path}")

    return history


def evaluate_flow_matching_rmse(model, val_loader, n_samples: int = 5) -> float:
    
    model.eval()
    sq_errors, n = 0.0, 0

    with torch.no_grad():
        for s0_b, D_b, u_b, G_b, _ in val_loader:
            s0_b = s0_b.to(DEVICE); D_b = D_b.to(DEVICE)
            u_b  = u_b.to(DEVICE);  G_b = G_b.to(DEVICE)

            cond    = model.build_cond(s0_b, D_b, u_b)
            samples = model.sample(cond, n_samples=n_samples)  # (n_s, B, T)
            G_pred  = samples.mean(dim=0)                       # (B, T) mean

            sq_errors += float(((G_pred - G_b) ** 2).sum().detach())
            n         += G_b.numel()

    model.train()
    return float(np.sqrt(sq_errors / n)) if n > 0 else float("nan")



def plot_neural_ode_history(history: list, save_dir: str):
    epochs   = range(1, len(history) + 1)
    loss     = [h["loss"]     for h in history]
    val_rmse = [h["val_rmse"] for h in history]
    p1_vals  = [h["p1"]       for h in history]
    n_vals   = [h["n"]        for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    fig.suptitle("Neural ODE Training", fontweight="bold")

    axes[0].semilogy(epochs, loss, color="steelblue")
    axes[0].set_title("MSE Loss"); axes[0].set_xlabel("Epoch")

    axes[1].plot(epochs, val_rmse, color="darkorange")
    axes[1].set_title("Val RMSE (mg/dL)"); axes[1].set_xlabel("Epoch")
    valid = [v for v in val_rmse if not np.isnan(v)]
    if valid:
        axes[1].set_title(f"Val RMSE — best {min(valid):.3f} mg/dL")

    axes[2].plot(epochs, p1_vals, label="p1", color="green")
    axes[2].plot(epochs, n_vals,  label="n",  color="red")
    axes[2].axhline(LIT_PARAMS["p1"], linestyle="--", color="green", alpha=0.4)
    axes[2].axhline(LIT_PARAMS["n"],  linestyle="--", color="red",   alpha=0.4)
    axes[2].set_title("Parameter Convergence"); axes[2].set_xlabel("Epoch")
    axes[2].legend()

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "neural_ode_history.png")
    plt.savefig(path, dpi=120); plt.show()
    print(f"Saved → {path}")


def plot_trajectory(model: NeuralODE, val_loader,
                    t_span: torch.Tensor, save_dir: str,
                    n_plots: int = 3):
    """Plot predicted vs true BG trajectory for n_plots val samples."""
    model.eval()
    s0_b, D_b, u_b, G_b, _ = next(iter(val_loader))
    s0_b = s0_b.to(DEVICE); D_b = D_b.to(DEVICE)
    u_b  = u_b.to(DEVICE);  G_b = G_b.to(DEVICE)

    with torch.no_grad():
        G_pred, _ = model(s0_b, D_b, u_b, t_span)

    t_hr = t_span.cpu().numpy() / 60.0

    fig, axes = plt.subplots(1, min(n_plots, len(s0_b)),
                              figsize=(5 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.plot(t_hr, G_b[i].cpu().numpy(),     label="True",    color="black")
        ax.plot(t_hr, G_pred[i].cpu().numpy(),  label="Predicted", color="steelblue",
                linestyle="--")
        ax.axhline(70,  color="green", linestyle=":", alpha=0.5)
        ax.axhline(180, color="red",   linestyle=":", alpha=0.5)
        ax.set_xlabel("Time (hours)"); ax.set_ylabel("BG (mg/dL)")
        ax.set_title(f"Patient {i+1}"); ax.legend()

    plt.tight_layout()
    path = os.path.join(save_dir, "neural_ode_trajectories.png")
    plt.savefig(path, dpi=120); plt.show()
    print(f"Saved → {path}")
    model.train()


## QUICK TEST

if __name__ == "__main__":
    train_loader, val_loader, meta = load_dp_data(batch_size=4)
    t_span = torch.tensor(meta["t_span"], device=DEVICE)
    T      = meta["T"]

    print("=== Neural ODE smoke test ===")
    node = NeuralODE(augment_hidden=32).to(DEVICE)
    print(f"  Parameters: {sum(p.numel() for p in node.parameters()):,}")
    print(f"  θ init: {node.get_params()}")

    s0, D, u, G, _ = next(iter(train_loader))
    s0 = s0.to(DEVICE); D = D.to(DEVICE); u = u.to(DEVICE)

    with torch.no_grad():
        G_pred, theta = node(s0, D, u, t_span)
    print(f"  G_pred: {G_pred.shape}  range=[{G_pred.min():.1f},{G_pred.max():.1f}]  "
          f"nan={G_pred.isnan().any().item()}")

    print("\n=== Flow Matching smoke test ===")
    fm = FlowMatchingNet(traj_len=T, cond_dim=4, hidden=256).to(DEVICE)
    print(f"  Parameters: {sum(p.numel() for p in fm.parameters()):,}")

    s0, D, u, G, _ = next(iter(train_loader))
    s0 = s0.to(DEVICE); D = D.to(DEVICE)
    u  = u.to(DEVICE);  G = G.to(DEVICE)

    cond    = fm.build_cond(s0, D, u)
    samples = fm.sample(cond, n_samples=3)
    print(f"  Samples: {samples.shape}  range=[{samples.min():.1f},{samples.max():.1f}]")
