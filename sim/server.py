"""
Authoritative server simulation with simple FPS-like physics.
Simulates a player moving in 2D space with WASD-style controls.
"""

import numpy as np
import json
import os
from pathlib import Path


class ServerSimulation:
    def __init__(self, tick_rate=60, duration=60):
        """
        Initialize server simulation.

        Args:
            tick_rate: Simulation ticks per second
            duration: Simulation duration in seconds
        """
        self.tick_rate = tick_rate
        self.dt = 1.0 / tick_rate
        self.duration = duration
        self.total_ticks = int(duration * tick_rate)

        # Player state
        self.position = np.array([0.0, 0.0])
        self.velocity = np.array([0.0, 0.0])

        # Physics constants
        self.max_speed = 5.0
        self.acceleration = 20.0
        self.friction = 10.0

        # Movement log
        self.position_log = []
        self.velocity_log = []
        self.input_log = []
        self.tick_log = []

    def generate_input(self, tick):
        """
        Generate simulated player input (WASD movement).
        Creates realistic movement patterns.
        """
        t = tick * self.dt

        # Create varied movement patterns
        if t < 10:
            # Forward movement
            return np.array([1.0, 0.0])
        elif t < 20:
            # Circular movement
            angle = (t - 10) * 0.5
            return np.array([np.cos(angle), np.sin(angle)])
        elif t < 30:
            # Strafing
            return np.array([0.0, np.sin(t * 2)])
        elif t < 40:
            # Random direction changes
            if tick % 30 == 0:
                return np.random.randn(2)
            return self.input_log[-1] if self.input_log else np.array([0.0, 0.0])
        else:
            # Zigzag pattern
            return np.array([1.0, np.sin(t * 4)])

    def update_physics(self, input_vector):
        """
        Update player physics based on input.

        Args:
            input_vector: 2D input direction (will be normalized)
        """
        # Normalize input
        input_mag = np.linalg.norm(input_vector)
        if input_mag > 0:
            input_vector = input_vector / input_mag

        # Apply acceleration
        target_velocity = input_vector * self.max_speed

        # Apply friction and acceleration
        velocity_diff = target_velocity - self.velocity
        acceleration = velocity_diff * self.acceleration * self.dt

        # Apply friction when no input
        if input_mag < 0.01:
            friction_force = -self.velocity * self.friction * self.dt
            self.velocity += friction_force
        else:
            self.velocity += acceleration

        # Clamp velocity
        vel_mag = np.linalg.norm(self.velocity)
        if vel_mag > self.max_speed:
            self.velocity = self.velocity / vel_mag * self.max_speed

        # Update position
        self.position += self.velocity * self.dt

    def tick(self, tick_num):
        """Execute one simulation tick."""
        # Generate and apply input
        input_vec = self.generate_input(tick_num)
        self.update_physics(input_vec)

        # Log state
        self.tick_log.append(tick_num)
        self.position_log.append(self.position.copy())
        self.velocity_log.append(self.velocity.copy())
        self.input_log.append(input_vec.copy())

    def run(self):
        """Run the full simulation."""
        print(f"Running server simulation: {self.total_ticks} ticks @ {self.tick_rate}Hz")

        for tick in range(self.total_ticks):
            self.tick(tick)

            if tick % 600 == 0:
                print(f"  Progress: {tick}/{self.total_ticks} ticks")

        print("Simulation complete!")

    def save_logs(self, output_dir="data/raw"):
        """Save simulation logs to disk."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        data = {
            'tick_rate': self.tick_rate,
            'dt': self.dt,
            'ticks': self.tick_log,
            'positions': [pos.tolist() for pos in self.position_log],
            'velocities': [vel.tolist() for vel in self.velocity_log],
            'inputs': [inp.tolist() for inp in self.input_log]
        }

        output_path = os.path.join(output_dir, 'server_log.json')
        with open(output_path, 'w') as f:
            json.dump(data, f)

        print(f"Logs saved to {output_path}")
        print(f"Total samples: {len(self.tick_log)}")


def main():
    """Run server simulation and save logs."""
    sim = ServerSimulation(tick_rate=60, duration=60)
    sim.run()
    sim.save_logs()


if __name__ == "__main__":
    main()
