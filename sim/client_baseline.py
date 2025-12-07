"""
Classical client-side prediction using interpolation and extrapolation.
This serves as the baseline to compare against the neural network approach.
"""

import numpy as np
import json
from pathlib import Path
from sim.network import NetworkConditionPreset


class BaselineClient:
    def __init__(self, tick_rate=60):
        """
        Initialize baseline client with classical prediction.

        Args:
            tick_rate: Client tick rate (Hz)
        """
        self.tick_rate = tick_rate
        self.dt = 1.0 / tick_rate

        # Received server updates
        self.server_updates = []  # (tick, position, velocity)

        # Prediction history
        self.predictions = []
        self.ground_truth = []
        self.prediction_ticks = []

    def receive_update(self, tick, position, velocity):
        """
        Receive a server update.

        Args:
            tick: Server tick number
            position: Position [x, y]
            velocity: Velocity [vx, vy]
        """
        self.server_updates.append({
            'tick': tick,
            'position': np.array(position),
            'velocity': np.array(velocity)
        })

        # Keep only recent updates (last 2 seconds)
        max_age = self.tick_rate * 2
        cutoff_tick = tick - max_age
        self.server_updates = [
            u for u in self.server_updates if u['tick'] >= cutoff_tick
        ]

    def predict_position(self, target_tick):
        """
        Predict position at target_tick using interpolation/extrapolation.

        Args:
            target_tick: Tick to predict position for

        Returns:
            Predicted position [x, y] or None if insufficient data
        """
        if len(self.server_updates) < 2:
            # Not enough data, use last known position or zero
            if len(self.server_updates) == 1:
                return self.server_updates[0]['position'].copy()
            return np.array([0.0, 0.0])

        # Sort updates by tick
        updates = sorted(self.server_updates, key=lambda u: u['tick'])

        # Find the two updates to interpolate/extrapolate between
        latest = updates[-1]
        second_latest = updates[-2]

        # If target is before our latest update, interpolate
        if target_tick <= latest['tick']:
            # Find bracketing updates
            for i in range(len(updates) - 1):
                if updates[i]['tick'] <= target_tick <= updates[i+1]['tick']:
                    return self._interpolate(
                        updates[i], updates[i+1], target_tick
                    )

            # Shouldn't reach here, but use latest if we do
            return latest['position'].copy()

        # Extrapolate into the future
        return self._extrapolate(second_latest, latest, target_tick)

    def _interpolate(self, update1, update2, target_tick):
        """Linear interpolation between two updates."""
        t1, p1 = update1['tick'], update1['position']
        t2, p2 = update2['tick'], update2['position']

        # Linear interpolation factor
        alpha = (target_tick - t1) / (t2 - t1)
        alpha = np.clip(alpha, 0, 1)

        return p1 + alpha * (p2 - p1)

    def _extrapolate(self, update1, update2, target_tick):
        """
        Extrapolate beyond the latest update using ESTIMATED velocity.
        Realistic: client must estimate velocity from position deltas (no server velocity!)
        """
        # REALISTIC: Estimate velocity from position changes (not from server!)
        # This is what real clients do - they don't have perfect server velocity
        pos1, pos2 = update1['position'], update2['position']
        tick1, tick2 = update1['tick'], update2['tick']

        # Estimate velocity from last two position updates
        if tick2 != tick1:
            estimated_velocity = (pos2 - pos1) / ((tick2 - tick1) * self.dt)
        else:
            estimated_velocity = np.array([0.0, 0.0])

        # Extrapolate using estimated velocity (imperfect!)
        base_tick = update2['tick']
        base_pos = update2['position']

        delta_ticks = target_tick - base_tick
        delta_time = delta_ticks * self.dt

        predicted_pos = base_pos + estimated_velocity * delta_time

        return predicted_pos

    def get_training_features(self, current_tick):
        """
        Extract features for neural network training.

        Args:
            current_tick: Current tick

        Returns:
            Feature vector for ML training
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

        return np.array(features)


def generate_training_data(network_preset='average', output_path='data/processed',
                          render_prediction_offset_ms=125):
    """
    Generate training data by simulating baseline client receiving server updates.
    CRITICAL: Clients must predict AHEAD into the future (render_prediction_offset_ms).

    Args:
        network_preset: Network condition preset name
        output_path: Where to save processed data
        render_prediction_offset_ms: How far ahead to predict (100-150ms typical for games)
    """
    print(f"Generating training data with {network_preset} network...")
    print(f"Render prediction offset: {render_prediction_offset_ms}ms ahead")

    # Load server logs
    with open('data/raw/server_log.json', 'r') as f:
        server_data = json.load(f)

    # Create network simulator
    network = getattr(NetworkConditionPreset, network_preset)()

    # Create baseline client
    client = BaselineClient(tick_rate=server_data['tick_rate'])

    # Calculate prediction offset in ticks
    tick_rate = server_data['tick_rate']
    prediction_offset_ticks = int((render_prediction_offset_ms / 1000.0) * tick_rate)
    print(f"Prediction offset: {prediction_offset_ticks} ticks into the future")

    # Simulate network transmission
    ticks = server_data['ticks']
    positions = [np.array(p) for p in server_data['positions']]
    velocities = [np.array(v) for v in server_data['velocities']]

    # Send all server updates through network
    for tick, pos, vel in zip(ticks, positions, velocities):
        network.send_packet({
            'tick': tick,
            'position': pos,
            'velocity': vel
        }, tick)

    # Simulate client receiving updates and making predictions
    features_list = []
    targets_list = []

    for tick in range(len(ticks)):
        # Receive any packets that arrived
        packets = network.receive_packets(tick)
        for packet in packets:
            client.receive_update(
                packet['tick'],
                packet['position'],
                packet['velocity']
            )

        # Predict AHEAD into the future (this is the hard part!)
        prediction_tick = tick + prediction_offset_ticks

        # Skip if ground truth doesn't exist for this future tick
        if prediction_tick >= len(positions):
            continue

        # Make prediction and record training data
        features = client.get_training_features(prediction_tick)
        if features is not None:
            prediction = client.predict_position(prediction_tick)
            ground_truth = positions[prediction_tick]

            features_list.append(features)
            targets_list.append(ground_truth)

    # Save training data
    Path(output_path).mkdir(parents=True, exist_ok=True)

    features_array = np.array(features_list)
    targets_array = np.array(targets_list)

    np.save(f'{output_path}/features_{network_preset}.npy', features_array)
    np.save(f'{output_path}/targets_{network_preset}.npy', targets_array)

    print(f"Generated {len(features_list)} training samples")
    print(f"Feature shape: {features_array.shape}")
    print(f"Target shape: {targets_array.shape}")
    print(f"Saved to {output_path}/")


if __name__ == "__main__":
    # Generate training data for different network conditions
    for preset in ['good', 'average', 'poor']:
        generate_training_data(preset)
