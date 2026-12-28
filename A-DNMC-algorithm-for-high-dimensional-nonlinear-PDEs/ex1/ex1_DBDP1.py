
import argparse
import statistics
import math
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from torch.optim import Adam
import time


# ==========================================
# 1. 网络定义
# ==========================================
class FBSDE_Net_Final(nn.Module):
    def __init__(self, state_dim, noise_dim, hidden_layers=2, hidden_dim_offset=110, output_dim=1):
        super().__init__()
        self.input_dim = 1 + state_dim + noise_dim
        hidden_dim = state_dim + hidden_dim_offset

        layers = []
        layers.append(nn.Linear(self.input_dim, hidden_dim))
        layers.append(nn.Tanh())
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.network = nn.Sequential(*layers)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, t, x, dw_prev):
        if isinstance(t, float) or (isinstance(t, torch.Tensor) and t.ndim == 0):
            t = torch.ones(x.shape[0], 1, device=x.device) * t
        elif t.dim() == 1:
            t = t.unsqueeze(1)
        # Only the spatial coordinates are normalized. Keep the original noise channel.
        inputs = torch.cat([t, x / x.shape[-1], dw_prev], dim=1)
        return self.network(inputs)


# ==========================================
# 2. 物理方程
# ==========================================
def analytic_solution(t, X, d):
    return torch.sigmoid(t + X.mean(dim=-1, keepdim=True))


def get_generator_f(t, X, Y, Z, d):
    sum_z = torch.sum(Z, dim=-1, keepdim=True)
    return (Y - (d + 2) / (2.0 * d)) * sum_z


# ==========================================
# 3. 训练流程
# ==========================================
def train_fbsde_dynamic_with_plot(config, output=None):
    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])

    d = config["d"]
    T = config["T"]
    N = config["N"]
    K_batch = config["K_batch"]  # M independent samples, not conditional branches
    dt = T / N
    sigma = float(d)
    true_val = 0.5  # Example 1 真实解
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        metadata = dict(config, M=K_batch, sigma=sigma, x0=0.0, spatial_input="x/d",
                        driver="(y-(d+2)/(2*d))*sum(z)", exact=true_val,
                        current_dw="zero", continuation_dw="dW_i", device=str(device),
                        torch_version=str(torch.__version__))
        (output / "config.json").write_text(json.dumps(metadata, indent=2))
        losses = torch.empty((N, config["train_steps"]), device=device)
        y0_trace = []

    models_Y = [FBSDE_Net_Final(d, d, config["hidden_layers"], config["hidden_dim_offset"], 1).to(device) for _ in
                range(N)]
    models_Z = [FBSDE_Net_Final(d, d, config["hidden_layers"], config["hidden_dim_offset"], d).to(device) for _ in
                range(N)]

    t_grid = torch.linspace(0, T, N + 1, device=device)

    # 记录 Step 0 的详细数据
    loss_history = {
        "step_0": {"loss_y": [], "rel_err": []}
    }

    t0_val = torch.zeros(1, 1, device=device)
    x0_val = torch.zeros(1, d, device=device)
    dw0_val = torch.zeros(1, d, device=device)

    # 倒向训练
    for i in reversed(range(N)):
        t_curr = t_grid[i].item()
        t_next = t_grid[i + 1].item()
        t_prev = t_grid[i - 1].item() if i > 0 else 0.0

        # 联合优化当前时间层的 Y 和 Z 网络。
        all_params = list(models_Y[i].parameters()) + list(models_Z[i].parameters())
        optimizer = Adam(all_params, lr=config["lr"])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(config["train_steps"] * 0.6), gamma=0.5)

        print(f"  Step {i} Training...", end="\r")

        for step in range(config["train_steps"]):
            optimizer.zero_grad()

            # 1. 采样当前状态 X_k 和下一步的增量 dW
            if i == 0:
                X_k = torch.zeros(K_batch, d, device=device)
            else:
                X_prev_sim = sigma * np.sqrt(t_prev) * torch.randn(K_batch, d, device=device)
                X_k = X_prev_sim + sigma * np.sqrt(dt) * torch.randn(K_batch, d, device=device)

            # 采样当前步的纯随机布朗增量
            dW_i = np.sqrt(dt) * torch.randn(K_batch, d, device=device)
            X_next = X_k + sigma * dW_i

            # 2. 获取下一时刻的目标值 Y_{next}
            if i == N - 1:
                Y_next_target = analytic_solution(T, X_next, d)
            else:
                with torch.no_grad():
                    Y_next_target = models_Y[i + 1](t_next, X_next, dW_i)

            # 3. 预测当前时刻的 Y 和 Z
            dummy_dw = torch.zeros(K_batch, d, device=device)
            Y_pred = models_Y[i](t_curr, X_k, dummy_dw)
            Z_pred = models_Z[i](t_curr, X_k, dummy_dw)

            # 4. 计算生成器 f
            f_val = get_generator_f(t_curr, X_k, Y_pred, Z_pred, d)

            # 5. DBDP1 联合损失
            # Y_{t+dt} 逼近 Y_t - f*dt + Z*dW
            Z_dW = torch.sum(Z_pred * dW_i, dim=-1, keepdim=True)
            Y_forward_step = Y_pred - f_val * dt + Z_dW

            # DBDP1 均方误差 (同时惩罚 Y 和 Z)
            loss = torch.mean((Y_next_target - Y_forward_step) ** 2)
            if output is not None:
                losses[i, step] = loss.detach()

            # 6. 反向传播更新
            loss.backward()
            optimizer.step()
            scheduler.step()

            # --- 仅在 Step 0 记录数据 ---
            if i == 0:
                loss_history["step_0"]["loss_y"].append(loss.item())
                with torch.no_grad():
                    y0_pred = models_Y[0](t0_val, x0_val, dw0_val).item()
                    if output is not None:
                        y0_trace.append(y0_pred)
                    rel_error = abs(y0_pred - true_val) / true_val
                    loss_history["step_0"]["rel_err"].append(rel_error)

        if output is not None and not torch.isfinite(losses[i]).all():
            raise FloatingPointError(f"Nonfinite DBDP1 loss at i={i}")
        print(f"  Step {i} Done. Final DBDP1 Loss={loss.item():.2e}    ", flush=True)

    if output is not None:
        torch.save({"config": metadata, "models_y": [m.state_dict() for m in models_Y],
                    "models_z": [m.state_dict() for m in models_Z]}, output / "networks.pt")
        with (output / "history.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["i", "iteration", "loss_joint", "y0", "relative_error"])
            values = losses.cpu().tolist()
            for i in reversed(range(N)):
                for j, val in enumerate(values[i]):
                    writer.writerow([i, j + 1, val, y0_trace[j] if i == 0 else None,
                                     loss_history["step_0"]["rel_err"][j] if i == 0 else None])

    return models_Y[0], loss_history


# Table 5.1: 训练参数与独立运行入口
METHOD = "DBDP1"
M = 12800
N, T, STEPS, LR = 10, 0.1, 6000, 5e-4


def run_seed(d, seed, folder, device):
    torch.set_num_threads(2)
    # K_batch 是原程序中批量大小 M 的参数名，每批为 M 个独立样本。
    cfg = dict(d=d, T=T, N=N, K_batch=M, hidden_layers=2, device=device,
               hidden_dim_offset=110, train_steps=STEPS, lr=LR, seed=seed)
    model, history = train_fbsde_dynamic_with_plot(cfg, output=folder)
    with torch.no_grad():
        x = torch.zeros(1, d, device=device)
        y0 = model(0.0, x, x).item()
    if not math.isclose(history["step_0"]["rel_err"][-1], abs(y0 - 0.5) / 0.5):
        raise ValueError("DBDP1 final inference mismatch")
    return y0


def main():
    parser = argparse.ArgumentParser(description="Example 1 / Table 5.1: " + METHOD)
    parser.add_argument("--d", type=int, nargs="+", choices=[50, 80, 100, 200], default=[50])
    parser.add_argument("--seed", type=int, default=2, help="First random seed")
    parser.add_argument("--runs", type=int, default=10, help="Runs per dimension")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", type=Path, help="A new output directory")
    args = parser.parse_args()
    if args.runs < 1 or args.seed < 0 or len(set(args.d)) != len(args.d):
        parser.error("Use positive runs, a nonnegative seed and distinct dimensions.")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is not available.")
        device = "cuda:0"
    root = args.out or Path(time.strftime("table51_" + METHOD + "_%Y%m%d_%H%M%S"))
    root.mkdir(parents=True, exist_ok=False)
    print("Output:", root.resolve(), "| Device:", device, flush=True)
    exact = 0.5
    with (root / "runs.csv").open("x", newline="") as runs, \
            (root / "summary.csv").open("x", newline="") as summary:
        records, table = csv.writer(runs), csv.writer(summary)
        records.writerow(["method", "d", "seed", "y0", "abs_error", "relative_error_percent",
                          "elapsed_seconds_including_io"])
        table.writerow(["method", "d", "runs", "exact", "mean", "sample_sd", "mae",
                        "relative_error_percent"])
        for d in args.d:
            values = []
            for seed in range(args.seed, args.seed + args.runs):
                print(f"{METHOD} d={d} seed={seed}", flush=True)
                start = time.perf_counter()
                y0 = run_seed(d, seed, root / f"d{d}_seed{seed}", device)
                if not math.isfinite(y0):
                    raise ValueError(f"Non-finite estimate for d={d}, seed={seed}")
                error = abs(y0 - exact)
                records.writerow([METHOD, d, seed, y0, error, 100 * error / exact,
                                  time.perf_counter() - start])
                runs.flush()
                values.append(y0)
                print(f"Y0={y0:.8f}", flush=True)
            mean = statistics.mean(values)
            sd = statistics.stdev(values) if len(values) > 1 else None
            mae = statistics.mean(abs(y - exact) for y in values)
            rel = 100 * abs(mean - exact) / exact
            table.writerow([METHOD, d, len(values), exact, mean, sd, mae, rel])
            summary.flush()
            sd_text = f"{sd:.6f}" if sd is not None else "N/A"
            print(f"d={d} mean={mean:.6f} SD={sd_text} MAE={mae:.6f} Rel.err.={rel:.4f}%",
                  flush=True)


if __name__ == "__main__":
    main()
