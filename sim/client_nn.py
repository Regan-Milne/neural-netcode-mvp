"""
Neural network-based client prediction.
Uses a trained MLP to predict player positions under latency.
"""

import numpy as np
import json
from pathlib import Path


class NeuralNetClient:
    def __init__(self, model_weights_path='model/weights.json', tick_rate=60):
        """
        Initialize neural network client.

        Args:
            model_weights_path: Path to exported model weights
            tick_rate: Client tick rate (Hz)
        """
        self.tick_rate = tick_rate
        self.dt = 1.0 / tick_rate

        # Load model weights
        self.weights = self._load_weights(model_weights_path)

        # Server update buffer
        self.server_updates = []

    def _load_weights(self, path):
        """Load exported model weights."""
        if not Path(path).exists():
            print(f"Warning: Model weights not found at {path}")
            print("Using random initialization (train model first!)")
            return self._init_random_weights()

        with open(path, 'r') as f:
            weights = json.load(f)

        print(f"Loaded model weights from {path}")
        return weights

    def _init_random_weights(self):
        """Initialize random weights for testing before training."""
        # Match architecture in model.py
        return {
            'layer1_weight': np.random.randn(64, 32).tolist(),
            'layer1_bias': np.random.randn(64).tolist(),
            'layer2_weight': np.random.randn(64, 64).tolist(),
            'layer2_bias': np.random.randn(64).tolist(),
            'layer3_weight': np.random.randn(2, 64).tolist(),
            'layer3_bias': np.random.randn(2).tolist()
        }

    def receive_update(self, tick, position, velocity):
        """Receive server update."""
        self.server_updates.append({
            'tick': tick,
            'position': np.array(position),
            'velocity': np.array(velocity)
        })

        # Keep only recent updates
        max_age = self.tick_rate * 2
        cutoff_tick = tick - max_age
        self.server_updates = [
            u for u in self.server_updates if u['tick'] >= cutoff_tick
        ]

    def get_features(self, current_tick):
        """
        Extract features for neural network inference.
        Must match the feature extraction in client_baseline.py
        """
        if len(self.server_updates) < 2:
            return None

        updates = sorted(self.server_updates, key=lambda u: u['tick'])
        latest = updates[-1]

        # Time since last update
        delta_ticks = current_tick - latest['tick']

        # Latest position (NO SERVER VELOCITY - that's cheating!)
        pos = latest['position']

        # Estimate velocity from position history (realistic!)
        if len(updates) >= 2:
            prev_pos = updates[-2]['position']
            prev_tick = updates[-2]['tick']
            tick_delta = latest['tick'] - prev_tick
            if tick_delta > 0:
                estimated_vel = (pos - prev_pos) / (tick_delta * self.dt)
            else:
                estimated_vel = np.array([0.0, 0.0])
        else:
            estimated_vel = np.array([0.0, 0.0])

        # Historical positions (last 5 updates) - NO VELOCITIES
        history_len = 5
        history_pos = []
        history_ticks = []

        for i in range(history_len):
            idx = -(i+1)
            if abs(idx) <= len(updates):
                history_pos.extend(updates[idx]['position'])
                history_ticks.append(updates[idx]['tick'])
            else:
                history_pos.extend([0.0, 0.0])
                history_ticks.append(0)

        # Combine features: [delta_t, pos, estimated_vel, history_pos, history_ticks]
        features = [delta_ticks, pos[0], pos[1], estimated_vel[0], estimated_vel[1]]
        features.extend(history_pos)
        features.extend(history_ticks)

        return np.array(features, dtype=np.float32)

    def _relu(self, x):
        """ReLU activation."""
        return np.maximum(0, x)

    def _forward(self, x):
        """
        Forward pass through the neural network.
        Simple numpy implementation of the MLP.
        """
        # Layer 1
        w1 = np.array(self.weights['layer1_weight'])
        b1 = np.array(self.weights['layer1_bias'])
        x = self._relu(np.dot(w1, x) + b1)

        # Layer 2
        w2 = np.array(self.weights['layer2_weight'])
        b2 = np.array(self.weights['layer2_bias'])
        x = self._relu(np.dot(w2, x) + b2)

        # Layer 3 (output)
        w3 = np.array(self.weights['layer3_weight'])
        b3 = np.array(self.weights['layer3_bias'])
        x = np.dot(w3, x) + b3

        return x

    def predict_position(self, target_tick):
        """
        Predict position using neural network.

        Args:
            target_tick: Tick to predict position for

        Returns:
            Predicted position [x, y] or None if insufficient data
        """
        features = self.get_features(target_tick)

        if features is None:
            # Fallback to last known position
            if len(self.server_updates) > 0:
                return self.server_updates[-1]['position'].copy()
            return np.array([0.0, 0.0])

        # Run inference
        prediction = self._forward(features)

        return prediction


def test_nn_client():
    """Test the neural network client."""
    print("Testing Neural Network Client")
    print("-" * 50)

    client = NeuralNetClient()

    # Simulate receiving updates
    for tick in range(100):
        pos = np.array([tick * 0.1, np.sin(tick * 0.1)])
        vel = np.array([0.1, 0.1 * np.cos(tick * 0.1)])
        client.receive_update(tick, pos, vel)

        # Make predictions occasionally
        if tick % 10 == 0:
            pred = client.predict_position(tick + 5)
            print(f"Tick {tick}: Predicted position at {tick+5}: {pred}")


if __name__ == "__main__":
    test_nn_client()
