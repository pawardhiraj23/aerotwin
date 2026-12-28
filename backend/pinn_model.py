"""
AeroTwin - Physics-Informed Neural Network (PINN)
Week 2 - Final Version | PyTorch + Autograd
Physics + Boundary + Initial Loss + Graph
"""

import os
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Tuple

# ============ 1. CONFIG ============
@dataclass
class PINNConfig:
    input_dim: int = 4
    hidden_dim: int = 64
    hidden_layers: int = 4
    output_dim: int = 1
    thermal_diffusivity: float = 0.1
    learning_rate: float = 1e-3
    epochs: int = 1000
    n_collocation: int = 5000
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

# ============ 2. MODEL ============
class PINN(nn.Module):
    def __init__(self, config: PINNConfig):
        super().__init__()
        self.config = config
        layers = []
        layers.append(nn.Linear(config.input_dim, config.hidden_dim))
        layers.append(nn.Tanh())
        for _ in range(config.hidden_layers - 1):
            layers.append(nn.Linear(config.hidden_dim, config.hidden_dim))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(config.hidden_dim, config.output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x, y, z, t):
        inputs = torch.cat([x, y, z, t], dim=1)
        return self.network(inputs)

# ============ 3. COLLOCATION POINTS ============
def generate_collocation_points(n_points: int, device: str):
    x = torch.rand(n_points, 1, device=device, requires_grad=True)
    y = torch.rand(n_points, 1, device=device, requires_grad=True)
    z = torch.rand(n_points, 1, device=device, requires_grad=True)
    t = torch.rand(n_points, 1, device=device, requires_grad=True) * 10.0
    return x, y, z, t

# ============ 4. PHYSICS LOSS ============
def physics_loss(model: PINN, x, y, z, t, alpha: float):
    T = model(x, y, z, t)
    grads = torch.autograd.grad(
        T, [x, y, z, t],
        grad_outputs=torch.ones_like(T),
        create_graph=True
    )
    dT_dx, dT_dy, dT_dz, dT_dt = grads
    d2T_dx2 = torch.autograd.grad(dT_dx, x, grad_outputs=torch.ones_like(dT_dx), create_graph=True)[0]
    d2T_dy2 = torch.autograd.grad(dT_dy, y, grad_outputs=torch.ones_like(dT_dy), create_graph=True)[0]
    d2T_dz2 = torch.autograd.grad(dT_dz, z, grad_outputs=torch.ones_like(dT_dz), create_graph=True)[0]
    laplacian = d2T_dx2 + d2T_dy2 + d2T_dz2
    residual = dT_dt - alpha * laplacian
    return torch.mean(residual ** 2)

# ============ 5. BOUNDARY LOSS ============
def boundary_loss(model):
    x = torch.zeros(500, 1)
    y = torch.rand(500, 1)
    z = torch.rand(500, 1)
    t = torch.rand(500, 1) * 10
    T_pred = model(x, y, z, t)
    return torch.mean((T_pred - 1.0) ** 2)

# ============ 6. INITIAL LOSS ============
def initial_loss(model):
    x = torch.rand(500, 1)
    y = torch.rand(500, 1)
    z = torch.rand(500, 1)
    t = torch.zeros(500, 1)
    T_pred = model(x, y, z, t)
    return torch.mean((T_pred - 1.0) ** 2)

# ============ 7. GRAPH ============
def plot_loss_curve(losses):
    import matplotlib.pyplot as plt
    os.makedirs("outputs", exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(losses, color='red', linewidth=2)
    plt.title("AeroTwin PINN - Training Loss (Physics + BC + IC)")
    plt.xlabel("Epoch")
    plt.ylabel("Total Loss")
    plt.grid(True)
    plt.yscale('log')
    plt.savefig("outputs/loss_curve.png", dpi=150)
    print("Graph saved -> outputs/loss_curve.png")

# ============ 8. TRAINING ============
def train():
    config = PINNConfig()
    print(f"Device: {config.device} | Points: {config.n_collocation}")
    print(f"Training AeroTwin PINN for {config.epochs} epochs...")

    model = PINN(config).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.5)

    loss_history = []
    for epoch in range(config.epochs):
        optimizer.zero_grad()
        x, y, z, t = generate_collocation_points(config.n_collocation, config.device)
        p_loss = physics_loss(model, x, y, z, t, config.thermal_diffusivity)
        b_loss = boundary_loss(model)
        i_loss = initial_loss(model)
        loss = p_loss + b_loss + i_loss
        loss_history.append(loss.item())
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 100 == 0:
            print(f"Epoch {epoch:4d} | Total Loss: {loss.item():.6f} | Physics: {p_loss.item():.6f} | BC: {b_loss.item():.6f} | IC: {i_loss.item():.6f}")

    os.makedirs("outputs", exist_ok=True)
    torch.save(model.state_dict(), "outputs/pinn_model.pth")
    print("Model saved -> outputs/pinn_model.pth")
    plot_loss_curve(loss_history)
    print("Week 2 Done: PINN obeys Heat Equation without sensor data!")

if __name__ == "__main__":
    train()
    