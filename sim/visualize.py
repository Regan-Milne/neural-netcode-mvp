"""
Visualization tool for comparing baseline vs neural network predictions.
Creates side-by-side plots showing prediction quality under various conditions.
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
from sim.network import NetworkConditionPreset
from sim.client_baseline import BaselineClient
from sim.client_nn import NeuralNetClient
from sim.utils import calculate_error, print_error_stats


def visualize_predictions(network_preset='average', max_ticks=1000):
    """
    Visualize and compare baseline vs NN predictions.

    Args:
        network_preset: Network condition preset
        max_ticks: Maximum ticks to visualize
    """
    print(f"Visualizing predictions with {network_preset} network...")

    # Load server ground truth
    with open('data/raw/server_log.json', 'r') as f:
        server_data = json.load(f)

    # Limit ticks for visualization
    max_ticks = min(max_ticks, len(server_data['ticks']))

    # Create network simulator
    network = getattr(NetworkConditionPreset, network_preset)()

    # Create clients
    baseline_client = BaselineClient(tick_rate=server_data['tick_rate'])
    nn_client = NeuralNetClient(tick_rate=server_data['tick_rate'])

    # Simulate network transmission
    ticks = server_data['ticks'][:max_ticks]
    positions = [np.array(p) for p in server_data['positions'][:max_ticks]]
    velocities = [np.array(v) for v in server_data['velocities'][:max_ticks]]

    # Send server updates through network
    for tick, pos, vel in zip(ticks, positions, velocities):
        network.send_packet({
            'tick': tick,
            'position': pos,
            'velocity': vel
        }, tick)

    # Collect predictions
    baseline_predictions = []
    nn_predictions = []
    ground_truth_positions = []
    prediction_ticks = []

    for tick in range(max_ticks):
        # Receive packets
        packets = network.receive_packets(tick)
        for packet in packets:
            baseline_client.receive_update(
                packet['tick'], packet['position'], packet['velocity']
            )
            nn_client.receive_update(
                packet['tick'], packet['position'], packet['velocity']
            )

        # Make predictions
        baseline_pred = baseline_client.predict_position(tick)
        nn_pred = nn_client.predict_position(tick)

        baseline_predictions.append(baseline_pred)
        nn_predictions.append(nn_pred)
        ground_truth_positions.append(positions[tick])
        prediction_ticks.append(tick)

    # Convert to numpy arrays
    baseline_predictions = np.array(baseline_predictions)
    nn_predictions = np.array(nn_predictions)
    ground_truth_positions = np.array(ground_truth_positions)

    # Calculate errors
    baseline_errors = calculate_error(baseline_predictions, ground_truth_positions)
    nn_errors = calculate_error(nn_predictions, ground_truth_positions)

    # Print statistics
    print("\n" + "=" * 60)
    print(f"COMPARISON: {network_preset.upper()} NETWORK")
    print("=" * 60)
    print_error_stats("Baseline (Interpolation/Extrapolation)",
                      baseline_predictions, ground_truth_positions)
    print_error_stats("Neural Network",
                      nn_predictions, ground_truth_positions)

    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Prediction Comparison: {network_preset.upper()} Network', fontsize=16)

    # Plot 1: Trajectories
    ax = axes[0, 0]
    ax.plot(ground_truth_positions[:, 0], ground_truth_positions[:, 1],
            'g-', label='Ground Truth', linewidth=2, alpha=0.7)
    ax.plot(baseline_predictions[:, 0], baseline_predictions[:, 1],
            'b--', label='Baseline', linewidth=1.5, alpha=0.6)
    ax.plot(nn_predictions[:, 0], nn_predictions[:, 1],
            'r--', label='Neural Network', linewidth=1.5, alpha=0.6)
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.set_title('Trajectory Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Error over time
    ax = axes[0, 1]
    ax.plot(prediction_ticks, baseline_errors, 'b-', label='Baseline', alpha=0.7)
    ax.plot(prediction_ticks, nn_errors, 'r-', label='Neural Network', alpha=0.7)
    ax.set_xlabel('Tick')
    ax.set_ylabel('Prediction Error')
    ax.set_title('Prediction Error Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: Error distribution
    ax = axes[1, 0]
    bins = np.linspace(0, max(baseline_errors.max(), nn_errors.max()), 50)
    ax.hist(baseline_errors, bins=bins, alpha=0.5, label='Baseline', color='blue')
    ax.hist(nn_errors, bins=bins, alpha=0.5, label='Neural Network', color='red')
    ax.set_xlabel('Prediction Error')
    ax.set_ylabel('Frequency')
    ax.set_title('Error Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 4: X and Y positions over time
    ax = axes[1, 1]
    time_window = slice(0, min(500, len(prediction_ticks)))
    ax.plot(prediction_ticks[time_window], ground_truth_positions[time_window, 0],
            'g-', label='GT X', linewidth=2, alpha=0.7)
    ax.plot(prediction_ticks[time_window], baseline_predictions[time_window, 0],
            'b--', label='Baseline X', linewidth=1.5, alpha=0.6)
    ax.plot(prediction_ticks[time_window], nn_predictions[time_window, 0],
            'r--', label='NN X', linewidth=1.5, alpha=0.6)
    ax.set_xlabel('Tick')
    ax.set_ylabel('X Position')
    ax.set_title('X Position Over Time (First 500 ticks)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    output_dir = Path('data/visualizations')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'comparison_{network_preset}.png'
    plt.savefig(output_path, dpi=150)
    print(f"\nVisualization saved to {output_path}")

    plt.show()


def visualize_all_conditions():
    """Visualize all network conditions."""
    for preset in ['good', 'average', 'poor']:
        visualize_predictions(preset)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        preset = sys.argv[1]
        visualize_predictions(preset)
    else:
        visualize_predictions('average')
