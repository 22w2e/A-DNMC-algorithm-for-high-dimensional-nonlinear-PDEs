import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

import torch
from torch import nn
from torch.optim import Adam


class FBSDE_Net_Final(nn.Module):
    """每个时刻一对网络，内部输入均为 (t_i, X_i/d)，Y 输出 1 维，Z 输出 d 维。"""

    def __init__(self, d, output_dim):
        super().__init__()
        width = d + 110
        self.network = nn.Sequential(
            nn.Linear(1 + d, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, output_dim),
        )
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, t, x):
        # 仅对网络的空间输入做归一化。时间、物理状态、布朗增量和 Z 输出不缩放。
        x_normalized = x / x.shape[-1]  # 本例 sigma = d
        return self.network(torch.cat((x.new_full((len(x), 1), t), x_normalized), dim=1))


def analytic_solution(t, x):
    return torch.sigmoid(t + x.mean(dim=-1, keepdim=True))


def get_generator_f(t, x, y, z):
    d = x.shape[-1]
    return (y - (d + 2) / (2.0 * d)) * z.sum(dim=-1, keepdim=True)


@torch.no_grad()
def sample_batch(i, cfg, next_y):
    """X_i = d W_{t_i}，可直接按边际分布采样；每次更新使用新样本。"""
    d, M, K = cfg.d, cfg.M, cfg.K
    h = cfg.T / cfg.N
    sigma = float(d)
    if i == 0:
        x = torch.zeros(M, d, device=cfg.device)
    else:
        x = sigma * math.sqrt(i * h) * torch.randn(M, d, device=cfg.device)
    dw = math.sqrt(h) * torch.randn(M, K, d, device=cfg.device)
    x_next = (x[:, None, :] + sigma * dw).reshape(M * K, d)
    if i == cfg.N - 1:
        y_next = analytic_solution(cfg.T, x_next)  # 只在终端调用精确解
    else:
        y_next = next_y((i + 1) * h, x_next)
    return x, dw, y_next.reshape(M, K, 1)


@torch.no_grad()
def centered_z_target(y_next, dw, h):
    """同一外层状态的 K 个后继值减去各自的样本均值；K=1 时保留原始估计。"""
    if y_next.size(1) > 1:
        y_mean = y_next.mean(dim=1, keepdim=True)
        y_next = y_next - y_mean
    return (y_next * dw).mean(dim=1) / h


def implicit_y_loss(t, x, pred_y, fixed_z, y_next, h):
    # 仅冻结后继值和 Z_i。不能对 f 或整个 target_y 调用 detach()。
    mean_next = y_next.detach().mean(dim=1)
    target_y = mean_next + h * get_generator_f(t, x, pred_y, fixed_z.detach())
    return (pred_y - target_y).square().mean()


def freeze(net):
    net.zero_grad(set_to_none=True)  # 清除最后一次更新留下的梯度
    net.requires_grad_(False)
    net.eval()


def update(optimizer, loss, step, steps):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if step == math.ceil(0.6 * steps):
        for group in optimizer.param_groups:
            group["lr"] *= 0.5


def train_dbr(cfg, seed):
    torch.manual_seed(seed)
    d, N, h = cfg.d, cfg.N, cfg.T / cfg.N
    models_y = nn.ModuleList(FBSDE_Net_Final(d, 1) for _ in range(N)).to(cfg.device)
    models_z = nn.ModuleList(FBSDE_Net_Final(d, d) for _ in range(N)).to(cfg.device)
    loss_z = torch.empty(N, cfg.steps_z, device=cfg.device)
    loss_y = torch.empty(N, cfg.steps_y, device=cfg.device)
    y0 = torch.empty(cfg.steps_y, device=cfg.device)
    min_factor = torch.empty_like(loss_y)
    signed_min = torch.empty_like(loss_y)

    for i in reversed(range(N)):
        t = i * h
        next_y = None if i == N - 1 else models_y[i + 1]
        net_z, net_y = models_z[i], models_y[i]

        # 第一阶段：只训练 Z_i，完成全部迭代后再进入第二阶段。
        opt_z = Adam(net_z.parameters(), lr=cfg.lr)
        for step in range(1, cfg.steps_z + 1):
            x, dw, y_next = sample_batch(i, cfg, next_y)
            target_z = centered_z_target(y_next, dw, h)
            loss = (net_z(t, x) - target_z).square().sum(dim=1).mean()
            loss_z[i, step - 1] = loss.detach()
            update(opt_z, loss, step, cfg.steps_z)
        freeze(net_z)
        if not torch.isfinite(loss_z[i]).all():
            raise FloatingPointError(f"seed={seed}, i={i}: non-finite Z loss")

        # 第二阶段：在新状态上调用已冻结的 Z_i，只更新 Y_i。
        opt_y = Adam(net_y.parameters(), lr=cfg.lr)
        for step in range(1, cfg.steps_y + 1):
            x, _, y_next = sample_batch(i, cfg, next_y)
            with torch.no_grad():
                fixed_z = net_z(t, x)
                # 记录隐式残差对 Y_i 的系数，接近零时该回归可能病态。
                factor = 1 - h * fixed_z.sum(dim=1)
                min_factor[i, step - 1] = factor.abs().min()
                signed_min[i, step - 1] = factor.min()
            pred_y = net_y(t, x)
            loss = implicit_y_loss(t, x, pred_y, fixed_z, y_next, h)
            loss_y[i, step - 1] = loss.detach()
            update(opt_y, loss, step, cfg.steps_y)
            if i == 0:
                with torch.no_grad():
                    y0[step - 1] = net_y(t, x[:1])[0, 0]
        freeze(net_y)
        if not torch.isfinite(loss_y[i]).all():
            raise FloatingPointError(f"seed={seed}, i={i}: non-finite Y loss")
        if any(p.grad is not None for p in net_z.parameters()):
            raise RuntimeError("Unexpected gradient in the frozen Z network")
        print(f"seed={seed} i={i}  loss_Z={loss_z[i,-1].item():.5g}  "
              f"loss_Y={loss_y[i,-1].item():.5g}  "
              f"min|1-h sum Z|={min_factor[i].min().item():.4g}", flush=True)

    if not torch.isfinite(y0).all():
        raise FloatingPointError(f"seed={seed}: non-finite Y_0")
    history = dict(loss_z=loss_z.cpu(), loss_y=loss_y.cpu(), y0=y0.cpu(),
                   min_abs_factor=min_factor.cpu(), min_signed_factor=signed_min.cpu())
    return models_y, models_z, history


def save_run(folder, cfg, seed, models_y, models_z, history):
    # CSV 的同一行对应两个阶段各自的第 r 次更新，不表示交替训练。
    # loss 是更新前的值，y0 是 Y 阶段更新后的估计。
    torch.save({"config": dict(vars(cfg), seed=seed),
                "models_y": models_y.state_dict(), "models_z": models_z.state_dict()},
               folder / "networks.pt")
    with (folder / "history.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["i", "stage_iteration", "loss_z", "loss_y", "min_abs_factor",
                         "y0", "relative_error", "min_signed_factor"])
        for i in reversed(range(cfg.N)):
            for j in range(max(cfg.steps_z, cfg.steps_y)):
                y0 = history["y0"][j].item() if i == 0 and j < cfg.steps_y else None
                def value(key):
                    return history[key][i, j].item() if j < history[key].size(1) else None
                writer.writerow([i, j + 1, value("loss_z"), value("loss_y"),
                                 value("min_abs_factor"), y0,
                                 abs(y0 - 0.5) / 0.5 if y0 is not None else None,
                                 value("min_signed_factor")])


# Table 5.1: 训练参数与独立运行入口
METHOD = "DBR"
M, K = 200, 64
N, T, STEPS, LR = 10, 0.1, 6000, 5e-4


def run_seed(d, seed, folder, device):
    cfg = SimpleNamespace(d=d, N=N, T=T, M=M, K=K, steps_z=STEPS, steps_y=STEPS,
                          lr=LR, seed=seed, runs=1, device=device, out=str(folder))
    folder.mkdir()
    metadata = dict(vars(cfg), sigma=d, spatial_input="x/d", z_target="sample_centered",
                    y_loss="implicit", torch_version=str(torch.__version__))
    with (folder / "config.json").open("x", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    models_y, models_z, history = train_dbr(cfg, seed)
    save_run(folder, cfg, seed, models_y, models_z, history)
    return history["y0"][-1].item()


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
