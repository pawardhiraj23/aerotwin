# ============================================================
# AeroTwin - WEEK 3 : INVERSE PROBLEM SOLVING (PRO VERSION)
# Project : Physics-Informed Neural Network - Turbine Blade
# Module  : Inverse Discovery of Thermal Diffusivity (alpha)
# Company Standard : Config + Dataset + Trainer + Logger + Export
# Author : AeroTwin Team
# ============================================================

import os
import json
import time
import math
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import dataclass, field, asdict
from typing import Dict, List

# ============================================================
# 1. CONFIG - Sagla setting ekach thikani
# ============================================================
@dataclass
class Week3Config:
    # Physics - Ground Truth (Real World madhe mahit nasto)
    alpha_true: float = 0.10          # Steel Thermal Diffusivity
    # Training
    epochs: int = 10000
    lr: float = 0.01
    hidden_dim: int = 64
    hidden_layers: int = 4
    # Data
    n_sensor: int = 200           # Mock Sensor Points
    n_collocation: int = 2000         # Physics Points
    n_boundary: int = 500
    noise_level: float = 0.01       # Sensor Noise - Realistic
    seed: int = 42
    # Loss Weights
    w_data: float = 1.0
    w_physics: float = 10.0
    w_bc: float = 1.0
    # Paths
    out_dir: str = "outputs/week3"
    model_name: str = "pinn_week3_pro.pt"
    log_every: int = 500

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

# ============================================================
# 2. LOGGER - Professional Logging
# ============================================================
class Logger:
    def __init__(self):
        self.history: List[Dict] = []
    def log(self, epoch, loss, loss_data, loss_phys, alpha_pred, alpha_true):
        err = abs(alpha_pred - alpha_true) / alpha_true * 100
        self.history.append({
            "epoch": epoch, "total_loss": loss,
            "data_loss": loss_data, "physics_loss": loss_phys,
            "alpha_pred": alpha_pred, "alpha_true": alpha_true,
            "error_pct": err
        })
        print(f"[{epoch:05d}] Loss={loss:.6f} | Data={loss_data:.6f} | Phys={loss_phys:.6f} | "
              f"alpha_pred={alpha_pred:.5f} | True={alpha_true:.5f} | Error={err:.2f}%")
    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)

# ============================================================
# 3. DATASET - Mock Sensor + Collocation + Boundary
# ============================================================
class InverseDataset:
    """Analytical Solution: T(x,t) = sin(pi*x) * exp(-alpha*pi^2*t)"""
    def __init__(self, cfg: Week3Config):
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.cfg = cfg
        self._build_sensor()
        self._build_collocation()
        self._build_boundary()

    def _solution(self, x, t, alpha):
        return torch.sin(math.pi * x) * torch.exp(-alpha * (math.pi ** 2) * t)

    def _build_sensor(self):
        cfg = self.cfg
        x = torch.rand(cfg.n_sensor, 1)
        t = torch.rand(cfg.n_sensor, 1)
        T_clean = self._solution(x, t, cfg.alpha_true)
        noise = torch.randn_like(T_clean) * cfg.noise_level
        T_noisy = T_clean + noise  # Real sensor sarkha noise
        y = torch.full_like(x, 0.5)
        z = torch.full_like(x, 0.5)
        self.X_sensor = torch.cat([x, y, z, t], dim=1)
        self.T_sensor = T_noisy
        print(f"[Dataset] Sensor Points: {cfg.n_sensor} | Noise: {cfg.noise_level}")

    def _build_collocation(self):
        cfg = self.cfg
        self.X_col = torch.rand(cfg.n_collocation, 4, requires_grad=True)
        print(f"[Dataset] Collocation Points: {cfg.n_collocation}")

    def _build_boundary(self):
        cfg = self.cfg
        # x=0 aani x=1 la T=0 (Boundary Condition)
        x0 = torch.zeros(cfg.n_boundary, 1)
        x1 = torch.ones(cfg.n_boundary, 1)
        t = torch.rand(cfg.n_boundary * 2, 1)
        y = torch.full_like(t, 0.5)
        z = torch.full_like(t, 0.5)
        x = torch.cat([x0, x1], dim=0)
        self.X_bc = torch.cat([x, y, z, t], dim=1)
        self.T_bc = torch.zeros_like(t)

# ============================================================
# 4. MODEL - PINN + Learnable Alpha
# ============================================================
class InversePINN(nn.Module):
    def __init__(self, cfg: Week3Config):
        super().__init__()
        layers = []
        layers.append(nn.Linear(4, cfg.hidden_dim))
        layers.append(nn.Tanh())
        for _ in range(cfg.hidden_layers - 1):
            layers.append(nn.Linear(cfg.hidden_dim, cfg.hidden_dim))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(cfg.hidden_dim, 1))
        self.net = nn.Sequential(*layers)
        # WEEK 3 CORE: alpha trainable - log space madhe (positive rahil)
        # Init 0.02 pasun - khara 0.10 pasun lamb - model ne shodhaycha
        self.log_alpha = nn.Parameter(torch.tensor([math.log(0.02)]))
        # Xavier Init - Professional
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)

    @property
    def alpha(self):
        return torch.exp(self.log_alpha)

# ============================================================
# 5. TRAINER - Physics Loss + Training Loop
# ============================================================
class InverseTrainer:
    def __init__(self, cfg: Week3Config):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Trainer] Device: {self.device}")
        self.model = InversePINN(cfg).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.opt, step_size=2000, gamma=0.5)
        self.logger = Logger()
        self.dataset = InverseDataset(cfg)

    def physics_loss(self, X_col):
        X = X_col.clone().detach().requires_grad_(True).to(self.device)
        T = self.model(X)
        grads = torch.autograd.grad(T, X, torch.ones_like(T), create_graph=True)[0]
        T_t = grads[:, 3:4]
        second = []
        for i in range(3):  # x, y, z
            g = torch.autograd.grad(grads[:, i:i+1], X, torch.ones_like(grads[:, i:i+1]), create_graph=True)[0][:, i:i+1]
            second.append(g)
        laplacian = sum(second)
        residual = T_t - self.model.alpha * laplacian
        return torch.mean(residual ** 2)

    def train(self):
        cfg = self.cfg
        os.makedirs(cfg.out_dir, exist_ok=True)
        X_s = self.dataset.X_sensor.to(self.device)
        T_s = self.dataset.T_sensor.to(self.device)
        X_bc = self.dataset.X_bc.to(self.device)
        T_bc = self.dataset.T_bc.to(self.device)
        X_col = self.dataset.X_col.to(self.device)

        print("\n========== WEEK 3 TRAINING STARTED ==========")
        print(f"Target: Discover alpha (True = {cfg.alpha_true}) from Sensor Data Only")
        start = time.time()

        for epoch in range(cfg.epochs + 1):
            self.opt.zero_grad()
            # 1. Data Loss
            loss_data = torch.mean((self.model(X_s) - T_s) ** 2)
            # 2. Physics Loss
            loss_phys = self.physics_loss(X_col)
            # 3. Boundary Loss
            loss_bc = torch.mean((self.model(X_bc) - T_bc) ** 2)
            # Total
            loss = cfg.w_data * loss_data + cfg.w_physics * loss_phys + cfg.w_bc * loss_bc
            loss.backward()
            # Gradient Clipping - Stable Training
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
            self.scheduler.step()

            if epoch % cfg.log_every == 0:
                self.logger.log(epoch, loss.item(), loss_data.item(), loss_phys.item(),
                                self.model.alpha.item(), cfg.alpha_true)

        elapsed = time.time() - start
        alpha_pred = self.model.alpha.item()
        error = abs(alpha_pred - cfg.alpha_true) / cfg.alpha_true * 100
        print(f"\n========== TRAINING DONE in {elapsed:.1f}s ==========")
        print(f"FINAL: alpha_pred = {alpha_pred:.5f} | alpha_true = {cfg.alpha_true} | Error = {error:.2f}%")
        if error < 5:
            print("✅ SUCCESS: Inverse Discovery - Model ne alpha barobar shodhla!")
        elif error < 15:
            print("⚠️  GOOD: Javajaval aala - Epochs vadhav.")
        else:
            print("❌ NEED MORE TRAINING: Epochs / Sensor points vadhav.")
        self._save_all(alpha_pred, error, elapsed)
        self._plot()
        return alpha_pred

    def _save_all(self, alpha_pred, error, elapsed):
        cfg = self.cfg
        torch.save({
            "model_state": self.model.state_dict(),
            "config": asdict(cfg),
            "alpha_pred": alpha_pred,
            "alpha_true": cfg.alpha_true,
            "error_pct": error,
            "training_time_sec": elapsed
        }, os.path.join(cfg.out_dir, cfg.model_name))
        cfg.save(os.path.join(cfg.out_dir, "config.json"))
        self.logger.save(os.path.join(cfg.out_dir, "training_log.json"))
        # Frontend sathi - Time Slider UI la lagel
        with open(os.path.join(cfg.out_dir, "week3_result.json"), "w") as f:
            json.dump({
                "project": "AeroTwin", "week": 3,
                "alpha_true": cfg.alpha_true, "alpha_pred": alpha_pred,
                "error_pct": round(error, 2),
                "status": "SUCCESS" if error < 5 else "NEEDS_TUNING",
                "training_time_sec": round(elapsed, 1)
            }, f, indent=2)
        print(f"Saved: {cfg.out_dir}/")

    def _plot(self):
        cfg = self.cfg
        hist = self.logger.history
        epochs = [h["epoch"] for h in hist]
        alphas = [h["alpha_pred"] for h in hist]
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(epochs, alphas, marker="o", color="#0f2a5a", label="Predicted alpha")
        plt.axhline(cfg.alpha_true, color="#00d68f", linestyle="--", label=f"True alpha={cfg.alpha_true}")
        plt.xlabel("Epoch"); plt.ylabel("Alpha"); plt.legend(); plt.title("Inverse Discovery: Alpha")
        plt.grid(True, alpha=0.3)
        plt.subplot(1, 2, 2)
        plt.plot(epochs, [h["total_loss"] for h in hist], color="#ef4444")
        plt.yscale("log"); plt.xlabel("Epoch"); plt.ylabel("Loss (log)"); plt.title("Training Loss")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(cfg.out_dir, "week3_plot.png"), dpi=150)
        print(f"Plot Saved: {cfg.out_dir}/week3_plot.png")

# ============================================================
# 6. MAIN
# ============================================================
if __name__ == "__main__":
    cfg = Week3Config()
    trainer = InverseTrainer(cfg)
    trainer.train()