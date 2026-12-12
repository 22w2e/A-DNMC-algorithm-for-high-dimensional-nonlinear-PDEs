#!/usr/bin/env python3
"""Independent PyTorch Deep BSDE baseline; importing never starts training.

Method: Han, Jentzen, E (PNAS 2018), doi:10.1073/pnas.1718942115.
Reference implementation: https://github.com/frankhan91/DeepBSDE
Reference commit: e76fed80b1995daf4a0dd6d3e2cf64a0931dabda.
This is a new implementation, not an exact TensorFlow reproduction.

Problem coefficients deliberately match the user's archived public scripts at
b2e6b095dd1074673c2f546ba075484928528702. No existing solver is changed.
In particular Ex1's reported 0.5 is NOT certified for those coefficients.
Ex2 matches the uploaded y,z-independent generator, not the nonlinear generator
currently printed in the manuscript. Metadata records this distinction.
"""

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


BASELINE_COMMIT = "b2e6b095dd1074673c2f546ba075484928528702"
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
            z = self.z0.expand(batch, -1) if i == 0 else self.z_nets[i - 1](x)
            f = self.problem.driver(i * self.problem.h, x, y, z)
            y = y - self.problem.h * f + (z * dw[:, i, :]).sum(dim=-1, keepdim=True)
            x = x + self.problem.sigma * dw[:, i, :]
        return y, x


# ==========================================
# 2. 方程、终端条件与初值
# ==========================================
class LegacyProblem:
    """Same coefficients as the archived experiments; terminal time is 1."""

    def __init__(self, example, dimension, time_steps):
        self.example = example
        self.d = dimension
        self.n = time_steps
        self.T = 1.0
        self.h = self.T / self.n
        self.sigma = self.d / math.sqrt(2) if example == 1 else 1 / math.sqrt(self.d)
        self.x0 = 0.0 if example == 1 else 0.5

    def reported_solution(self, t, x):
        if self.example == 1:
            a = torch.clamp(t + x.sum(dim=-1, keepdim=True) / self.d, -30, 30)
            e = torch.exp(a)
            return e / (1 + e)
        a = (torch.sin(x) * (x < 0)).sum(dim=-1, keepdim=True) / self.d
        b = (x * (x >= 0)).sum(dim=-1, keepdim=True) / self.d
        weights = torch.arange(1, self.d + 1, device=x.device, dtype=x.dtype)
        return (1 - t) * (a + b) + torch.cos((weights * x).sum(dim=-1, keepdim=True))

    def terminal(self, x):
        return self.reported_solution(self.T, x)

    def driver(self, t, x, y, z):
        if self.example == 1:
            return (y - (self.d + 2) / (2 * self.d)) * z.sum(dim=-1, keepdim=True) / self.sigma
        a = (torch.sin(x) * (x < 0)).sum(dim=-1, keepdim=True) / self.d
        b = (x * (x >= 0)).sum(dim=-1, keepdim=True) / self.d
        weights = torch.arange(1, self.d + 1, device=x.device, dtype=x.dtype)
        c = (self.d + 1) * (2 * self.d + 1) / 12
        return (1 + (1 - t) / (2 * self.d)) * a + b + c * torch.cos((weights * x).sum(dim=-1, keepdim=True))

    def metadata(self):
        reference = 0.5 if self.example == 1 else 0.5 + math.cos(self.d * (self.d + 1) / 4)
        return {
            "problem_mode": "archived_public_code",
            "source_commit": BASELINE_COMMIT,
            "example": self.example, "dimension": self.d, "time_steps": self.n,
            "terminal_time": self.T, "sigma_scalar": self.sigma, "x0_scalar": self.x0,
            "reported_reference_y0": reference,
            "reference_is_exact_for_implemented_problem": self.example == 2,
            "reference_note": (
                "Ex1: the archived logistic function does not solve the implemented PDE; "
                "the residual at (0,0) is (1-1/d)/4. Reported-reference curves are diagnostics only."
                if self.example == 1 else
                "Ex2: analytic for the archived y,z-independent driver, NOT the manuscript's nonlinear driver."
            ),
        }


# ==========================================
# 3. 配置封装与训练辅助函数
# ==========================================
# 实际实验参数统一写在文件末尾的 config 字典中。
@dataclass(frozen=True)
class Config:
    example: int
    dimension: int
    time_steps: int
    iterations: int
    batch_size: int = 64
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
    log_every: int = 250
    checkpoint_every: int = 0
    torch_threads: int = 2
    device: str = "auto"
    dtype: str = "float32"
    max_train_seconds: float = 0.0
    y0_low: float = -0.5
    y0_high: float = 0.5

    def validate(self):
        if self.example not in (1, 2):
            raise ValueError("example must be 1 or 2")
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
# 4. 单次 Deep BSDE 训练（原训练核心不变）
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
    problem = LegacyProblem(cfg.example, cfg.dimension, cfg.time_steps)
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
                    "learning_rate": optimizer.param_groups[0]["lr"],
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


# ==========================================
# 5. 重复实验与统计
# ==========================================
def summarize(results):
    values = [r["y0"] for r in results]
    ref = results[0]["reported_reference_y0"]
    times = [r["train_seconds"] for r in results]
    return {
        "method": "DeepBSDE", "runs": len(values), "seeds": [r["seed"] for r in results],
        "reference_is_exact": results[0]["reference_is_exact"], "reported_reference_y0": ref,
        "mean_y0": statistics.mean(values), "sample_std_y0": statistics.stdev(values) if len(values) > 1 else None,
        "mae_reported": statistics.mean(abs(v - ref) for v in values),
        "rmse_reported": math.sqrt(statistics.mean((v - ref) ** 2 for v in values)),
        "mean_relative_absolute_error_reported": statistics.mean(abs(v - ref) for v in values) / abs(ref) if ref else None,
        "relative_bias_of_mean_reported": abs(statistics.mean(values) - ref) / abs(ref) if ref else None,
        "mean_train_seconds": statistics.mean(times),
        "sample_std_train_seconds": statistics.stdev(times) if len(times) > 1 else None,
        "mean_wall_seconds": statistics.mean(r["wall_seconds"] for r in results),
    }


def run_experiment(config, run=True):
    """按文件末尾的 config 运行重复实验；run=False 时仅显示配置。"""
    cfg = Config(
        example=config["example"],
        dimension=config["d"],
        time_steps=config["N"],
        iterations=config["train_steps"],
        batch_size=config["M"],
        micro_batch_size=config["micro_batch_size"],
        valid_size=config["valid_size"],
        valid_chunk=config["valid_chunk"],
        learning_rate=config["lr"],
        decay_fraction=config["decay_fraction"],
        decay_gamma=config["decay_gamma"],
        hidden_layers=config["hidden_layers"],
        hidden_dim_offset=config["hidden_dim_offset"],
        architecture=config["architecture"],
        objective=config["objective"],
        log_every=config["log_every"],
        checkpoint_every=config["checkpoint_every"],
        torch_threads=config["torch_threads"],
        device=config["device"],
        dtype=config["dtype"],
        max_train_seconds=config["max_train_seconds"],
        y0_low=config["y0_low"],
        y0_high=config["y0_high"],
    )
    cfg.validate()
    if not isinstance(config["n_runs"], int) or config["n_runs"] < 1:
        raise ValueError("n_runs must be a positive integer")
    seeds = list(range(config["seed"], config["seed"] + config["n_runs"]))
    if any(s < 0 or s >= 2**32 - 200003 for s in seeds):
        raise ValueError("seeds must be nonnegative 32-bit values with room for RNG offsets")
    description = {
        "config": asdict(cfg),
        "seeds": seeds,
        "problem": LegacyProblem(cfg.example, cfg.dimension, cfg.time_steps).metadata(),
        "training_authorized": run,
    }
    if not run:
        print(json.dumps(description, ensure_ascii=False, indent=2))
        return description

    output = Path(config["output_dir"])
    # 原有输出保护：目录已存在时停止，不覆盖已有结果。
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "experiment.json", description)
    results = []

    # 各次独立实验依次运行；每次仍由原 train_one 完成全部全局更新。
    for seed in seeds:
        try:
            results.append(train_one(cfg, seed, output / ("seed_%d" % seed)))
        except BaseException as error:
            write_json(output / "failure.json", {
                "seed": seed, "completed_seeds": [r["seed"] for r in results],
                "exception": type(error).__name__, "message": str(error),
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            })
            raise
        write_json(output / "summary.json", summarize(results))

    with (output / "runs.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    return results, summarize(results)


# ==========================================
# 6. 主程序：在这里设置实验参数
# ==========================================
if __name__ == "__main__":
    # T=1.0；方程、扩散系数和终端条件由上面的 LegacyProblem 给出。
    # M 为单批完整路径数，没有内层条件分支。
    config = {
        "example": 2,
        "d": 15,
        "N": 100,
        "M": 25600,
        "train_steps": 3000,
        "lr": 5e-4,
        "decay_fraction": 0.6,  # 完成 60% 的更新后，学习率减半
        "decay_gamma": 0.5,

        "hidden_layers": 2,
        "hidden_dim_offset": 110,  # 隐藏层宽度 = d + 110
        "architecture": "matched",  # tanh，与原实验相同
        "objective": "mse",

        "seed": 1029,
        "n_runs": 10,  # 从 seed 起，依次使用 10 个独立种子

        "device": "auto",  # 有 CUDA 时使用 CUDA，否则使用 CPU
        "dtype": "float32",
        "torch_threads": 2,
        "micro_batch_size": 0,  # 保留原有整批计算
        "valid_size": 512,
        "valid_chunk": 128,
        "log_every": 100,
        "checkpoint_every": 0,  # 仍保存最终检查点
        "max_train_seconds": 0.0,  # 按固定更新次数结束
        "y0_low": -0.5,
        "y0_high": 0.5,

        "output_dir": "ex2deepB_results",  # 需为尚不存在的新目录
    }

    # 不使用旧实验的环境变量覆盖上面的参数。
    os.environ.pop("DEEPBSDE_BUDGET_RECEIPT", None)
    run_experiment(config)
