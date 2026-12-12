import os

# 解决 OpenMP Error #15
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.nn as nn
import numpy as np
from torch.optim import Adam
import matplotlib.pyplot as plt
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 1. 网络定义 (保持不变)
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
        inputs = torch.cat([t, x, dw_prev], dim=1)
        return self.network(inputs)


# ==========================================
# 2. 物理方程 (移除了 LRV 模块)
# ==========================================
def analytic_solution(t, X, d):
    sum_x = torch.sum(X, dim=-1, keepdim=True)
    exponent = torch.clamp(t + sum_x / d, -30.0, 30.0)
    return torch.exp(exponent) / (1.0 + torch.exp(exponent))


def get_generator_f(t, X, Y, Z, d, sigma):
    sum_z = torch.sum(Z, dim=-1, keepdim=True)
    val = (Y - (d + 2) / (2.0 * d)) * (sum_z / sigma)
    return val


# ==========================================
# 3. 训练流程 (替换为 DBDP1 逻辑)
# ==========================================
def train_fbsde_dynamic_with_plot(config):
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])

    d = config["d"]
    T = config["T"]
    N = config["N"]
    K_batch = config["K_batch"]
    dt = T / N
    sigma = d / np.sqrt(2)
    true_val = 0.5  # Example 1 真实解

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

        # ★ 区别 1：优化器中不再包含 lrv_layer，只优化当前的 Y 和 Z 网络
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
                Y_next_target = analytic_solution(t_next, X_next, d)
            else:
                with torch.no_grad():
                    Y_next_target = models_Y[i + 1](t_next, X_next, dW_i)

            # 3. 预测当前时刻的 Y 和 Z
            dummy_dw = torch.zeros(K_batch, d, device=device)
            Y_pred = models_Y[i](t_curr, X_k, dummy_dw)
            Z_pred = models_Z[i](t_curr, X_k, dummy_dw)

            # 4. 计算生成器 f
            f_val = get_generator_f(t_curr, X_k, Y_pred, Z_pred, d, sigma)

            # 5. ★ 区别 2：DBDP1 的核心损失函数 ★
            # Y_{t+dt} 逼近 Y_t - f*dt + Z*dW
            Z_dW = torch.sum(Z_pred * dW_i, dim=-1, keepdim=True)
            Y_forward_step = Y_pred - f_val * dt + Z_dW

            # DBDP1 均方误差 (同时惩罚 Y 和 Z)
            loss = torch.mean((Y_next_target - Y_forward_step) ** 2)

            # 6. 反向传播更新
            loss.backward()
            optimizer.step()
            scheduler.step()

            # --- 仅在 Step 0 记录数据 ---
            if i == 0:
                loss_history["step_0"]["loss_y"].append(loss.item())
                with torch.no_grad():
                    y0_pred = models_Y[0](t0_val, x0_val, dw0_val).item()
                    rel_error = abs(y0_pred - true_val) / true_val
                    loss_history["step_0"]["rel_err"].append(rel_error)

        print(f"  Step {i} Done. Final DBDP1 Loss={loss.item():.2e}    ")

    return models_Y[0], loss_history


# ==========================================
# 4. 主程序
# ==========================================
if __name__ == "__main__":
    config = {
        "d": 80, "T": 1.0, "N": 10,
        "K_batch": 12800,
        # "M_branch": 200, <- DBDP1 不再需要分支数
        "hidden_layers": 2, "hidden_dim_offset": 110,
        "train_steps": 6000, "lr": 5e-4,
        "seed": 2, "n_runs": 10
    }

    print(f">>> Running DBDP1 Experiment: d={config['d']}, Runs={config['n_runs']} <<<")

    results = []
    first_run_history = None
    true_val = 0.5

    start_time = time.time()

    for run in range(config["n_runs"]):
        current_config = config.copy()
        current_config["seed"] = config["seed"] + run
        print(f"\n--- Run {run + 1}/{config['n_runs']} (Seed={current_config['seed']}) ---")

        model_Y0, history = train_fbsde_dynamic_with_plot(current_config)

        if run == 0:
            first_run_history = history

        with torch.no_grad():
            x0 = torch.zeros(1, config["d"], device=device)
            t0 = torch.zeros(1, 1, device=device)
            dw0 = torch.zeros(1, config["d"], device=device)
            y0_val = model_Y0(t0, x0, dw0).item()
            print(f"Result: {y0_val:.6f}")
            results.append(y0_val)

       