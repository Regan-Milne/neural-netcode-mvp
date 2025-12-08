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
        Generate REALISTIC player input with:
        - Acceleration/deceleration phases
        - Random turn noise
        - Zig-zag segments
        - Stop-and-go sequences
        - Small jitter to velocity vector
        """
        t = tick * self.dt

        # Base movement pattern
        base_input = np.array([0.0, 0.0])

        # 1. Varied movement phases
        if t < 8:
            # Gradual acceleration (realistic start)
            accel_factor = min(1.0, t / 3.0)
            base_input = np.array([accel_factor, 0.0])

        elif t < 12:
            # Sharp turn with deceleration
            turn_progress = (t - 8) / 4.0
            base_input = np.array([
                np.cos(turn_progress * np.pi),
                np.sin(turn_progress * np.pi)
            ]) * (1.0 - turn_progress * 0.4)  # Slow down during turn

        elif t < 20:
            # Zig-zag pattern (rapid direction changes)
            if int(t * 4) % 2 == 0:
                base_input = np.array([1.0, 0.8])
            else:
                base_input = np.array([1.0, -0.8])

        elif t < 26:
            # Stop-and-go (unpredictable momentum)
            phase = int((t - 20) * 3) % 4
            if phase == 0:
                base_input = np.array([1.0, 0.0])  # Go
            elif phase == 1:
                base_input = np.array([0.0, 0.0])  # Stop
            elif phase == 2:
                base_input = np.array([0.5, 1.0])  # Different direction
            else:
                base_input = np.array([0.0, 0.0])  # Stop again

        elif t < 35:
            # Spiral with varying speed
            angle = (t - 26) * 1.5
            speed_var = 0.7 + 0.3 * np.sin((t - 26) * 2.0)
            base_input = np.array([np.cos(angle), np.sin(angle)]) * speed_var

        elif t < 45:
            # Random bursts (simulates combat movement)
            if tick % 20 == 0:
                # New random direction
                angle = np.random.random() * 2 * np.pi
                magnitude = 0.5 + np.random.random() * 0.5
                base_input = np.array([np.cos(angle), np.sin(angle)]) * magnitude
            else:
                # Hold previous input with decay
                if self.input_log:
                    base_input = self.input_log[-1] * 0.95
                else:
                    base_input = np.array([0.0, 0.0])

        else:
            # Complex unpredictable mix
            wobble_x = np.sin(t * 2.5) * 0.4
            wobble_y = np.cos(t * 3.2) * 0.4
            base_angle = t * 0.4
            base_input = np.array([
                np.cos(base_angle) + wobble_x,
                np.sin(base_angle) + wobble_y
            ])

        # 2. Add random turn noise (realistic human input jitter)
        turn_noise = np.random.randn(2) * 0.15

        # 3. Add small jitter to velocity vector (simulates micro-adjustments)
        velocity_jitter = np.random.randn(2) * 0.08

        # Combine all
        final_input = base_input + turn_noise + velocity_jitter

        return final_input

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
    import sys
    duration = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    sim = ServerSimulation(tick_rate=60, duration=duration)
    sim.run()
    sim.save_logs()
    print(f"Total samples: {sim.total_ticks}")


if __name__ == "__main__":
    main()
