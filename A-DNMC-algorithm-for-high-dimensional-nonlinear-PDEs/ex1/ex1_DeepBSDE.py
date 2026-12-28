
import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import time

import numpy as np
import torch
from torch import nn


AUTHOR_COMMIT = "e76fed80b1995daf4a0dd6d3e2cf64a0931dabda"

# ==========================================
# 1. 神经网络定义
# ==========================================
class ZNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.dimension
        width = d + cfg.hidden_dim_offset
        layers = []
        if cfg.architecture == "hje2018":
            layers.append(nn.BatchNorm1d(d, eps=1e-6, momentum=0.01))
        current = d
        for _ in range(cfg.hidden_layers):
            linear = nn.Linear(current, width, bias=cfg.architecture != "hje2018")
            layers.append(linear)
            if cfg.architecture == "hje2018":
                layers.extend([nn.BatchNorm1d(width, eps=1e-6, momentum=0.01), nn.ReLU()])
            else:
                layers.append(nn.Tanh())
            current = width
        layers.append(nn.Linear(current, d))
        if cfg.architecture == "hje2018":
            layers.append(nn.BatchNorm1d(d, eps=1e-6, momentum=0.01))
        self.layers = nn.Sequential(*layers)
        self.output_scale = 1 / d if cfg.architecture == "hje2018" else 1.0
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.BatchNorm1d):
                nn.init.uniform_(layer.weight, 0.1, 0.5)
                nn.init.normal_(layer.bias, 0, 0.1)

    def forward(self, x):
        return self.output_scale * self.layers(x)


class DeepBSDE(nn.Module):
    """A single terminal objective trains Y0, Z0 and N-1 nonshared Z networks."""

    def __init__(self, cfg, problem):
        super().__init__()
        self.problem = problem
        self.y0 = nn.Parameter(torch.empty(1, 1).uniform_(cfg.y0_low, cfg.y0_high))
        self.z0 = nn.Parameter(torch.empty(1, cfg.dimension).uniform_(-0.1, 0.1))
        self.z_nets = nn.ModuleList([ZNet(cfg) for _ in range(cfg.time_steps - 1)])

    def forward(self, dw):
        if dw.ndim != 3 or dw.shape[1:] != (self.problem.n, self.problem.d):
            raise ValueError("dw must have shape [batch, time_steps, dimension]")
        batch = dw.shape[0]
        x = dw.new_full((batch, self.problem.d), self.problem.x0)
        y = self.y0.expand(batch, 1)
        for i in range(self.problem.n):
            z = self.z0.expand(batch, -1) if i == 0 else self.z_nets[i - 1](x / self.problem.d)
            f = self.problem.driver(i * self.problem.h, x, y, z)
            y = y - self.problem.h * f + (z * dw[:, i, :]).sum(dim=-1, keepdim=True)
            x = x + self.problem.sigma * dw[:, i, :]
        return y, x


# ==========================================
# 2. 方程、终端条件与初值
# ==========================================
class Example1:
    """Logistic example with a dimension-dependent diffusion."""

    def __init__(self, dimension, time_steps, T=0.1):
        self.d = dimension
        self.n = time_steps
        self.T = T
        self.h = self.T / self.n
        self.sigma = float(self.d)
        self.x0 = 0.0

    def reported_solution(self, t, x):
        return torch.sigmoid(t + x.mean(dim=-1, keepdim=True))

    def terminal(self, x):
        return self.reported_solution(self.T, x)

    def driver(self, t, x, y, z):
        return (y - (self.d + 2) / (2 * self.d)) * z.sum(dim=-1, keepdim=True)

    def metadata(self):
        return {
            "problem_mode": "ex1_corrected", "example": 1,
            "dimension": self.d, "time_steps": self.n, "spatial_input": "x/d",
            "terminal_time": self.T, "sigma_scalar": self.sigma, "x0_scalar": self.x0,
            "driver": "(y-(d+2)/(2*d))*sum(z)",
            "reported_reference_y0": 0.5, "reference_is_exact_for_implemented_problem": True,
            "reference_note": "u(t,x)=sigmoid(t+mean(x)); u(0,0)=0.5.",
        }


# ==========================================
# 3. 配置封装与训练辅助函数
# ==========================================
# 表 5.1 的参数由下方的 Config 和 run_seed 指定。
@dataclass(frozen=True)
class Config:
    example: int
    dimension: int
    time_steps: int
    iterations: int
    batch_size: int = 12800
    T: float = 0.1
    micro_batch_size: int = 0
    valid_size: int = 512
    valid_chunk: int = 128
    learning_rate: float = 5e-4
    decay_fraction: float = 0.6
    decay_gamma: float = 0.5
    hidden_layers: int = 2
    hidden_dim_offset: int = 110
    architecture: str = "matched"
    objective: str = "mse"
    log_every: int = 100
    checkpoint_every: int = 0
    torch_threads: int = 2
    device: str = "auto"
    dtype: str = "float32"
    max_train_seconds: float = 0.0
    y0_low: float = 0.0
    y0_high: float = 1.0

    def validate(self):
        if self.example != 1 or not math.isfinite(self.T) or self.T <= 0:
            raise ValueError("Expected Example 1 with positive finite T")
        for field in ("dimension", "time_steps", "iterations", "batch_size",
                      "valid_size", "valid_chunk", "hidden_layers", "log_every",
                      "torch_threads"):
            if getattr(self, field) < 1:
                raise ValueError(field + " must be positive")
        if self.dimension + self.hidden_dim_offset < 1:
            raise ValueError("hidden width must be positive")
        if self.learning_rate <= 0 or not 0 < self.decay_fraction < 1:
            raise ValueError("invalid learning-rate settings")
        if not 0 < self.decay_gamma <= 1 or self.max_train_seconds < 0:
            raise ValueError("invalid decay gamma or time budget")
        if self.architecture not in ("matched", "hje2018"):
            raise ValueError("unsupported architecture")
        if self.architecture == "hje2018" and self.batch_size < 2:
            raise ValueError("batch normalization needs batch_size >= 2")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("unsupported dtype")
        if self.objective not in ("mse", "huber50"):
            raise ValueError("unsupported objective")
        if self.y0_low >= self.y0_high or self.checkpoint_every < 0:
            raise ValueError("invalid initialization or checkpoint interval")
        if self.micro_batch_size < 0:
            raise ValueError("micro_batch_size must be nonnegative")
        if self.architecture == "hje2018" and 0 < self.micro_batch_size < self.batch_size:
            raise ValueError("Gradient accumulation would change BatchNorm statistics")


def terminal_objective(delta, kind):
    if kind == "mse":
        return delta.square().mean()
    a = delta.abs()
    return torch.where(a < 50, delta.square(), 100 * a - 2500).mean()


def accumulate_terminal_gradients(model, increments, objective, micro_batch_size=0):
    """One B-path objective/gradient, evaluated in memory-bounded chunks.

    The optimizer is NOT called here. Each chunk mean is weighted by its
    fraction of the full batch, including a shorter last chunk. This is
    equivalent to the full-batch objective for the matched (no-BatchNorm)
    architecture, up to floating-point summation order.
    """
    batch = len(increments)
    chunk_size = micro_batch_size or batch
    value = 0.0
    for dw in increments.split(chunk_size):
        y, x = model(dw)
        loss = terminal_objective(y - model.problem.terminal(x), objective)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite training loss")
        weight = len(dw) / batch
        (loss * weight).backward()
        value += loss.detach().item() * weight
    return value


def sample_dw(problem, batch_size, generator, device, dtype):
    return math.sqrt(problem.h) * torch.randn(
        batch_size, problem.n, problem.d, generator=generator, device=device, dtype=dtype)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_json(path, data):
    with Path(path).open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


@torch.no_grad()
def validate_terminal(model, increments, cfg, device):
    was_training = model.training
    model.eval()
    mse_sum = objective_sum = 0.0
    for dw in increments.split(cfg.valid_chunk):
        y, x = model(dw.to(device))
        delta = y - model.problem.terminal(x)
        if not bool(torch.isfinite(delta).all()):
            raise FloatingPointError("Nonfinite validation residual")
        mse_sum += delta.square().sum().item()
        objective_sum += terminal_objective(delta, cfg.objective).item() * len(dw)
    model.train(was_training)
    return mse_sum / len(increments), objective_sum / len(increments)


TRACE_FIELDS = [
    "iteration", "train_loss", "valid_terminal_mse", "valid_objective", "y0",
    "relative_error", "relative_error_reported", "reference_is_exact", "learning_rate",
    "train_seconds", "wall_seconds", "diagnostic_seconds", "optimizer_updates",
    "train_paths", "train_transition_evaluations", "valid_paths", "gradient_norm",
]


# ==========================================
# 4. 单次 Deep BSDE 训练
# ==========================================
def train_one(cfg, seed, directory):
    wall_start = time.perf_counter()
    cfg.validate()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use CPU or CUDA for the benchmark")
    dtype = getattr(torch, cfg.dtype)
    torch.set_num_threads(cfg.torch_threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.init()
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cudnn.benchmark = False
    problem = Example1(cfg.dimension, cfg.time_steps, cfg.T)
    metadata = problem.metadata()
    model = DeepBSDE(cfg, problem).to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-8)
    decay_at = max(1, int(cfg.iterations * cfg.decay_fraction))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=decay_at, gamma=cfg.decay_gamma)
    # Separate validation randomness; diagnostics never consume the training stream.
    train_rng = torch.Generator(device=device).manual_seed(seed + 100003)
    valid_rng = torch.Generator(device="cpu").manual_seed(seed + 200003)
    valid_dw = sample_dw(problem, cfg.valid_size, valid_rng, torch.device("cpu"), dtype)
    configuration = {
        "config": asdict(cfg), "seed": seed, "problem": metadata,
        "method": "DeepBSDE", "source_reference_commit": AUTHOR_COMMIT,
        "python": platform.python_version(), "torch": torch.__version__,
        "device": str(device), "parameter_count": sum(p.numel() for p in model.parameters()),
        "architecture_note": "state-only Z networks; scalar Y0/vector Z0; all trained jointly",
        "stop_rule": "fixed iterations or declared training-time cap; never select by reference error",
        "sampling_budget": {
            "effective_batch_size": cfg.batch_size,
            "micro_batch_size": cfg.micro_batch_size or cfg.batch_size,
            "optimizer_steps_per_global_iteration": 1,
            "planned_train_paths": cfg.iterations * cfg.batch_size,
            "planned_transition_evaluations": cfg.iterations * cfg.batch_size * cfg.time_steps,
        },
    }
    if os.environ.get("DEEPBSDE_BUDGET_RECEIPT"):
        configuration["budget_revision"] = json.loads(os.environ["DEEPBSDE_BUDGET_RECEIPT"])
    if device.type == "cuda":
        configuration["gpu_name"] = torch.cuda.get_device_name(device)
    write_json(directory / "config.json", configuration)
    print(metadata["reference_note"], flush=True)
    trace_path = directory / "history.csv"
    train_seconds = diagnostic_seconds = 0.0
    completed = 0
    status = "completed"
    reference = metadata["reported_reference_y0"]
    valid_total = 0

    def checkpoint(step):
        torch.save({"state_dict": model.state_dict(), "config": asdict(cfg),
                    "problem": metadata, "seed": seed, "iteration": step},
                   directory / ("checkpoint_%07d.pt" % step))

    def result_at(step, result_status):
        y0 = model.y0.detach().item()
        return {
            "status": result_status, "method": "DeepBSDE", "example": cfg.example,
            "dimension": cfg.dimension, "time_steps": cfg.time_steps, "seed": seed,
            "y0": y0, "reported_reference_y0": reference,
            "reference_is_exact": metadata["reference_is_exact_for_implemented_problem"],
            "absolute_error_reported": abs(y0 - reference),
            "relative_error_reported": abs(y0 - reference) / abs(reference) if reference else None,
            "train_seconds": train_seconds, "wall_seconds": time.perf_counter() - wall_start,
            "diagnostic_seconds": diagnostic_seconds, "iterations": step,
            "batch_size": cfg.batch_size, "micro_batch_size": cfg.micro_batch_size,
            "train_paths": step * cfg.batch_size,
            "train_transition_evaluations": step * cfg.batch_size * cfg.time_steps,
            "valid_terminal_mse": vmse, "valid_objective": vobjective,
            "budget_revision": configuration.get("budget_revision"),
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        }

    with trace_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=TRACE_FIELDS)
        writer.writeheader()
        try:
            # Initial validation is included in wall time, excluded from training time.
            synchronize(device)
            initial_start = time.perf_counter()
            vmse, vobjective = validate_terminal(model, valid_dw, cfg, device)
            synchronize(device)
            diagnostic_seconds += time.perf_counter() - initial_start
            valid_total += cfg.valid_size
            for iteration in range(cfg.iterations + 1):
                used_lr = optimizer.param_groups[0]["lr"]
                if iteration == 0:
                    loss_value = grad_norm = ""
                else:
                    synchronize(device)
                    step_start = time.perf_counter()
                    model.train()
                    dw = sample_dw(problem, cfg.batch_size, train_rng, device, dtype)
                    optimizer.zero_grad(set_to_none=True)
                    loss_value = accumulate_terminal_gradients(
                        model, dw, cfg.objective, cfg.micro_batch_size)
                    grads = [p.grad for p in model.parameters() if p.grad is not None]
                    grad_squared = torch.stack([g.detach().square().sum() for g in grads]).sum()
                    if not bool(torch.isfinite(grad_squared)):
                        raise FloatingPointError("Nonfinite gradient")
                    grad_norm = math.sqrt(grad_squared.item())
                    if cfg.max_train_seconds:
                        # A declared time-budget run decays at a fraction of TIME,
                        # not at a potentially unreachable iteration threshold.
                        multiplier = cfg.decay_gamma if train_seconds >= cfg.decay_fraction * cfg.max_train_seconds else 1.0
                        for group in optimizer.param_groups:
                            group["lr"] = cfg.learning_rate * multiplier
                    used_lr = optimizer.param_groups[0]["lr"]
                    optimizer.step()
                    if not cfg.max_train_seconds:
                        scheduler.step()
                    synchronize(device)
                    train_seconds += time.perf_counter() - step_start
                    completed = iteration
                timed_out = cfg.max_train_seconds > 0 and train_seconds >= cfg.max_train_seconds
                budget_point = bool(cfg.checkpoint_every and iteration > 0
                                    and iteration % cfg.checkpoint_every == 0)
                checked = (iteration == 0 or iteration % cfg.log_every == 0
                           or iteration == cfg.iterations or timed_out or budget_point)
                if checked and iteration > 0:
                    synchronize(device)
                    diagnostic_start = time.perf_counter()
                    vmse, vobjective = validate_terminal(model, valid_dw, cfg, device)
                    synchronize(device)
                    diagnostic_seconds += time.perf_counter() - diagnostic_start
                    valid_total += cfg.valid_size
                y0 = model.y0.detach().item()
                if not math.isfinite(y0):
                    raise FloatingPointError("Nonfinite Y0")
                relative = abs(y0 - reference) / abs(reference) if reference else None
                writer.writerow({
                    "iteration": iteration, "train_loss": loss_value,
                    "valid_terminal_mse": vmse if checked else "",
                    "valid_objective": vobjective if checked else "", "y0": y0,
                    "relative_error": relative if metadata["reference_is_exact_for_implemented_problem"] else "",
                    "relative_error_reported": relative,
                    "reference_is_exact": metadata["reference_is_exact_for_implemented_problem"],
                    "learning_rate": used_lr,
                    "train_seconds": train_seconds, "wall_seconds": time.perf_counter() - wall_start,
                    "diagnostic_seconds": diagnostic_seconds, "optimizer_updates": completed,
                    "train_paths": completed * cfg.batch_size,
                    "train_transition_evaluations": completed * cfg.batch_size * cfg.time_steps,
                    "valid_paths": valid_total, "gradient_norm": grad_norm,
                })
                if checked:
                    stream.flush()
                    print("seed=%d step=%d Y0=%.7g valMSE=%.4g train=%.1fs" %
                          (seed, iteration, y0, vmse, train_seconds), flush=True)
                if budget_point:
                    checkpoint(iteration)
                    if iteration < cfg.iterations and not timed_out:
                        budget_folder = directory / "budget_points"
                        budget_folder.mkdir(exist_ok=True)
                        write_json(budget_folder / ("iteration_%07d.json" % iteration),
                                   result_at(iteration, "completed_budget_point"))
                if timed_out:
                    status = "completed_time_cap"
                    break
            checkpoint(completed)
        except BaseException as error:
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            write_json(directory / "failure.json", {
                "status": status, "exception": type(error).__name__, "message": str(error),
                "completed_iterations": completed, "seed": seed,
            })
            raise
    result = result_at(completed, status)
    write_json(directory / "result.json", result)
    return result


# Table 5.1: 训练参数与独立运行入口
METHOD = "DeepBSDE"
M = 12800
N, T, STEPS, LR = 10, 0.1, 6000, 5e-4


def run_seed(d, seed, folder, device):
    cfg = Config(example=1, dimension=d, time_steps=N, T=T, iterations=STEPS,
                 batch_size=M, learning_rate=LR, log_every=100, device=device,
                 architecture="matched", y0_low=0.0, y0_high=1.0)
    cfg.validate()
    result = train_one(cfg, seed, folder)
    if result["status"] != "completed" or result["iterations"] != cfg.iterations:
        raise RuntimeError("Incomplete Deep BSDE training")
    return result["y0"]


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
