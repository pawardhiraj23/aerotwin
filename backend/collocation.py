"""

 AeroTwin - Week 2 | Collocation Points Generator
 Project 1: Physics-Informed Neural Networks (PINNs)

 PURPOSE:
    Generate 5000+ Collocation Points, Boundary Points & Initial Points
    for solving the 3D Heat Equation on a Turbine Blade.

 PDE:
    dT/dt = alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2)

 WHY COLLOCATION POINTS?
    - In PINN, we don't have labels for every point.
    - We generate random points inside the blade.
    - At those points, we enforce PHYSICS LOSS = PDE Residual = 0
    - This is how model learns physics without big dataset.

 OUTPUTS:
    - data/collocation.csv  (5000 points)
    - data/boundary.csv     (1000 points)
    - data/initial.csv      (500 points)
    - data/sensor.csv       (50 mock sensor points)
    - data/collocation_plot.png
    - data/collocation_3d.png
    - data/summary.json

 AUTHOR: AeroTwin Team
 VERSION: 3.0 - Professional / Production Grade

"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - Required for 3D plot
from dataclasses import dataclass, asdict
from typing import Dict, Tuple, List
from pathlib import Path


@dataclass
class CollocationConfig:
    """All hyperparameters for Week 2 - Centralized Config"""

    # Domain - Turbine Blade Geometry (Normalized 0-1)
    x_min: float = 0.0
    x_max: float = 1.0   # Blade Length
    y_min: float = 0.0
    y_max: float = 1.0   # Blade Width
    z_min: float = 0.0
    z_max: float = 0.2   # Blade Thickness
    t_min: float = 0.0
    t_max: float = 10.0  # 10-Second Window - PDF Week 3

    # Physics Constants
    alpha: float = 0.01       # Thermal Diffusivity - Steel (m^2/s)
    T_hot: float = 100.0      # Hot Gas Side Temp (C)
    T_cool: float = 30.0      # Coolant Side Temp (C)
    T_initial: float = 25.0   # Room Temp (C)

    # Sampling Counts - PDF Requirement: "Thousands of points"
    n_collocation: int = 5000
    n_boundary: int = 1000
    n_initial: int = 500
    n_sensor: int = 50

    # Sampling Strategy
    sampling_method: str = "uniform"  # uniform | latin_hypercube | sobol
    seed: int = 42

    # Output
    output_dir: str = "data"
    save_csv: bool = True
    save_plot: bool = True
    save_json: bool = True

    def validate(self):
        assert self.n_collocation > 0, "n_collocation must be > 0"
        assert self.x_max > self.x_min, "Invalid X bounds"
        assert self.t_max > self.t_min, "Invalid Time bounds"
        assert self.sampling_method in ["uniform", "latin_hypercube", "sobol"]
        print("[CONFIG] Validation Passed")


class Sampler:
    """Advanced Sampling Strategies for PINN"""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        np.random.seed(seed)

    def uniform(self, low: float, high: float, n: int) -> np.ndarray:
        return self.rng.uniform(low, high, size=(n, 1))

    def latin_hypercube(self, low: float, high: float, n: int) -> np.ndarray:
        """Better coverage than random - Stratified Sampling"""
        cut = np.linspace(0, 1, n + 1)
        u = self.rng.random(n)
        points = cut[:-1] + u * (cut[1:] - cut[:-1])
        self.rng.shuffle(points)
        return (low + points * (high - low)).reshape(-1, 1)

    def sample(self, low: float, high: float, n: int, method: str) -> np.ndarray:
        if method == "latin_hypercube":
            return self.latin_hypercube(low, high, n)
        return self.uniform(low, high, n)


class CollocationGenerator:
    """
    Professional Generator for PINN Training Points.
    Handles: Interior, Boundary, Initial, Sensor points.
    """

    def __init__(self, config: CollocationConfig):
        self.cfg = config
        self.cfg.validate()
        self.sampler = Sampler(seed=config.seed)
        self.output_path = Path(config.output_dir)
        self.output_path.mkdir(parents=True, exist_ok=True)
        print(f"[INIT] Generator Ready | Method={config.sampling_method} | Seed={config.seed}")
        print(f"[INIT] Output Dir: {self.output_path.resolve()}")


    def generate_collocation_points(self) -> np.ndarray:
        """
        Interior points - PDE will be enforced here.
        Shape: (5000, 4) -> [x, y, z, t]
        """
        cfg = self.cfg
        m = cfg.sampling_method
        x = self.sampler.sample(cfg.x_min, cfg.x_max, cfg.n_collocation, m)
        y = self.sampler.sample(cfg.y_min, cfg.y_max, cfg.n_collocation, m)
        z = self.sampler.sample(cfg.z_min, cfg.z_max, cfg.n_collocation, m)
        t = self.sampler.sample(cfg.t_min, cfg.t_max, cfg.n_collocation, m)
        points = np.hstack([x, y, z, t])
        print(f"[OK] Collocation : {points.shape} | X:[{points[:,0].min():.2f}-{points[:,0].max():.2f}] T:[{points[:,3].min():.2f}-{points[:,3].max():.2f}]")
        return points


    def generate_boundary_points(self) -> np.ndarray:
        """
        Blade Surface Points.
        - Hot Side (z = max) -> 100C
        - Cool Side (z = min) -> 30C
        - Tip / Root Faces
        """
        cfg = self.cfg
        m = cfg.sampling_method
        n = cfg.n_boundary
        # Split: 40% Hot, 40% Cool, 20% Side Walls
        n_hot = int(n * 0.4)
        n_cool = int(n * 0.4)
        n_side = n - n_hot - n_cool

        def make_block(count, z_value):
            return np.hstack([
                self.sampler.sample(cfg.x_min, cfg.x_max, count, m),
                self.sampler.sample(cfg.y_min, cfg.y_max, count, m),
                np.full((count, 1), z_value),
                self.sampler.sample(cfg.t_min, cfg.t_max, count, m),
            ])

        hot = make_block(n_hot, cfg.z_max)
        cool = make_block(n_cool, cfg.z_min)
        # Side walls: x = 0 or x = 1
        side = np.hstack([
            self.rng_choice([cfg.x_min, cfg.x_max], n_side),
            self.sampler.sample(cfg.y_min, cfg.y_max, n_side, m),
            self.sampler.sample(cfg.z_min, cfg.z_max, n_side, m),
            self.sampler.sample(cfg.t_min, cfg.t_max, n_side, m),
        ])

        points = np.vstack([hot, cool, side])
        print(f"[OK] Boundary    : {points.shape} | Hot:{n_hot} Cool:{n_cool} Side:{n_side}")
        return points

    def rng_choice(self, values, n):
        return np.random.choice(values, size=(n, 1))

    
    def generate_initial_points(self) -> np.ndarray:
        """t = 0, T = 25C everywhere"""
        cfg = self.cfg
        m = cfg.sampling_method
        points = np.hstack([
            self.sampler.sample(cfg.x_min, cfg.x_max, cfg.n_initial, m),
            self.sampler.sample(cfg.y_min, cfg.y_max, cfg.n_initial, m),
            self.sampler.sample(cfg.z_min, cfg.z_max, cfg.n_initial, m),
            np.zeros((cfg.n_initial, 1)),
        ])
        print(f"[OK] Initial     : {points.shape} | All t=0")
        return points


    def generate_sensor_points(self) -> np.ndarray:
        """
        Week 3 Prep - Mock Sensor Data.
        50 sensors placed on blade with synthetic temperature.
        Formula: T = T_initial + (T_hot - T_initial) * (x * t / t_max) + noise
        """
        cfg = self.cfg
        m = cfg.sampling_method
        x = self.sampler.sample(cfg.x_min, cfg.x_max, cfg.n_sensor, m)
        y = self.sampler.sample(cfg.y_min, cfg.y_max, cfg.n_sensor, m)
        z = self.sampler.sample(cfg.z_min, cfg.z_max, cfg.n_sensor, m)
        t = self.sampler.sample(cfg.t_min, cfg.t_max, cfg.n_sensor, m)
        # Synthetic Physics-Based Temperature
        noise = np.random.normal(0, 1.5, size=(cfg.n_sensor, 1))
        temp = cfg.T_initial + (cfg.T_hot - cfg.T_initial) * (x * 0.6 + t / cfg.t_max * 0.4) + noise
        temp = np.clip(temp, cfg.T_initial, cfg.T_hot)
        points = np.hstack([x, y, z, t, temp])
        print(f"[OK] Sensor      : {points.shape} | Temp Range: {temp.min():.1f}C - {temp.max():.1f}C")
        return points


    def save_csv(self, points: np.ndarray, filename: str, columns: List[str]):
        if not self.cfg.save_csv:
            return
        path = self.output_path / filename
        df = pd.DataFrame(points, columns=columns)
        df.to_csv(path, index=False)
        print(f"[SAVED] {filename} | Rows: {len(df)} | Cols: {list(df.columns)}")

    def save_summary(self, stats: Dict):
        if not self.cfg.save_json:
            return
        path = self.output_path / "summary.json"
        with open(path, "w") as f:
            json.dump(stats, f, indent=4)
        print(f"[SAVED] summary.json")

    def plot_2d(self, collocation: np.ndarray):
        if not self.cfg.save_plot:
            return
        plt.figure(figsize=(10, 6))
        sc = plt.scatter(
            collocation[:, 0], collocation[:, 1],
            c=collocation[:, 3], cmap="hot", s=8, alpha=0.8, edgecolors="none"
        )
        plt.colorbar(sc, label="Time (s)")
        plt.xlabel("X - Blade Length (normalized)", fontsize=11)
        plt.ylabel("Y - Blade Width (normalized)", fontsize=11)
        plt.title("AeroTwin - 5000 Collocation Points | Heat Equation Domain", fontsize=13, weight="bold")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.output_path / "collocation_plot.png", dpi=200)
        plt.close()
        print("[SAVED] collocation_plot.png")

    def plot_3d(self, collocation: np.ndarray):
        if not self.cfg.save_plot:
            return
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(
            collocation[:, 0], collocation[:, 1], collocation[:, 2],
            c=collocation[:, 3], cmap="plasma", s=5, alpha=0.7
        )
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z - Thickness")
        ax.set_title("AeroTwin - 3D Collocation Points on Turbine Blade", weight="bold")
        plt.tight_layout()
        plt.savefig(self.output_path / "collocation_3d.png", dpi=200)
        plt.close()
        print("[SAVED] collocation_3d.png")

    def plot_histogram(self, collocation: np.ndarray):
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.hist(collocation[:, 0], bins=30, color="skyblue", edgecolor="black")
        plt.title("X Distribution")
        plt.subplot(1, 2, 2)
        plt.hist(collocation[:, 3], bins=30, color="orange", edgecolor="black")
        plt.title("Time Distribution")
        plt.tight_layout()
        plt.savefig(self.output_path / "distribution.png", dpi=150)
        plt.close()
        print("[SAVED] distribution.png")


    def get_statistics(self, data: Dict[str, np.ndarray]) -> Dict:
        total = sum(len(v) for v in data.values())
        stats = {
            "project": "AeroTwin",
            "week": 2,
            "task": "Collocation Points Generation",
            "config": asdict(self.cfg),
            "counts": {k: int(len(v)) for k, v in data.items()},
            "total_points": int(total),
            "collocation_mean": data["Collocation"].mean(axis=0).tolist(),
            "collocation_std": data["Collocation"].std(axis=0).tolist(),
            "collocation_min": data["Collocation"].min(axis=0).tolist(),
            "collocation_max": data["Collocation"].max(axis=0).tolist(),
        }
        print("\n" + "="*60)
        print(" SUMMARY")
        print("="*60)
        for k, v in stats["counts"].items():
            print(f" {k:15} : {v}")
        print(f" {'TOTAL':15} : {total}")
        print("="*60 + "\n")
        return stats


def main():
    parser = argparse.ArgumentParser(
        description="AeroTwin - Week 2 Collocation Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example: python collocation.py --n 5000 --method latin_hypercube"
    )
    parser.add_argument("--n", type=int, default=5000, help="Number of collocation points (default 5000)")
    parser.add_argument("--method", type=str, default="uniform", choices=["uniform", "latin_hypercube"], help="Sampling method")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=str, default="data", help="Output folder")
    args = parser.parse_args()

    print("\n" + "="*60)
    print(" AeroTwin | Week 2 - Collocation Points Generator")
    print("="*60 + "\n")

    cfg = CollocationConfig(
        n_collocation=args.n,
        sampling_method=args.method,
        seed=args.seed,
        output_dir=args.output
    )

    gen = CollocationGenerator(cfg)

    collocation = gen.generate_collocation_points()
    boundary = gen.generate_boundary_points()
    initial = gen.generate_initial_points()
    sensor = gen.generate_sensor_points()

    
    gen.save_csv(collocation, "collocation.csv", ["x", "y", "z", "t"])
    gen.save_csv(boundary, "boundary.csv", ["x", "y", "z", "t"])
    gen.save_csv(initial, "initial.csv", ["x", "y", "z", "t"])
    gen.save_csv(sensor, "sensor.csv", ["x", "y", "z", "t", "temperature"])

    
    gen.plot_2d(collocation)
    gen.plot_3d(collocation)
    gen.plot_histogram(collocation)

    # Summary
    stats = gen.get_statistics({
        "Collocation": collocation,
        "Boundary": boundary,
        "Initial": initial,
        "Sensor": sensor,
    })
    gen.save_summary(stats)


    print("Preview - First 5 Collocation Points:")
    print(pd.DataFrame(collocation[:5], columns=["x", "y", "z", "t"]).to_string(index=False))

if __name__ == "__main__":
    main()
    # Week 1 Update: Added final summary print for AeroTwin collocation analysis - Week 1 and Week 2 tracking
print("AeroTwin Week 1: Collocation analysis completed successfully!")
print("Outputs saved in outputs folder - ready for GitHub commit")
print("Day 5 update - AeroTwin collocation analysis continues")