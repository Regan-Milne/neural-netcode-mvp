"""
Evaluation script to compare neural network vs baseline predictions.
Computes error metrics and jerk (smoothness) metrics.
"""

import torch
import numpy as np
import json
from pathlib import Path
from model.model import create_model
from sim.network import NetworkConditionPreset
from sim.client_baseline import BaselineClient
from sim.client_nn import NeuralNetClient
from sim.utils import (
    calculate_mae, calculate_rmse, calculate_percentile_error,
    calculate_jerk, print_error_stats
)


def load_trained_model(checkpoint_path='model/checkpoints/best_model.pth', input_dim=32, hidden=64):
    """
    Load trained model from checkpoint.

    Args:
        checkpoint_path: Path to model checkpoint
        input_dim: Input dimension
        hidden: Hidden layer size

    Returns:
        Loaded model
    """
    model = create_model(input_dim=input_dim, hidden=hidden)

    if not Path(checkpoint_path).exists():
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        print("Model will use random initialization!")
        return model

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Loaded model from {checkpoint_path}")
    print(f"  Epoch: {checkpoint['epoch']}")
    print(f"  Val Loss: {checkpoint['val_loss']:.6f}")

    return model


def evaluate_on_simulation(network_preset='average', max_ticks=1000):
    """
    Evaluate both baseline and NN on simulation data.

    Args:
        network_preset: Network condition preset
        max_ticks: Maximum ticks to evaluate

    Returns:
        Dictionary of metrics for both methods
    """
    print(f"\n{'='*60}")
    print(f"EVALUATING ON {network_preset.upper()} NETWORK")
    print(f"{'='*60}")

    # Load server ground truth
    with open('data/raw/server_log.json', 'r') as f:
        server_data = json.load(f)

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

    # Send server updates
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

    # Convert to arrays
    baseline_predictions = np.array(baseline_predictions)
    nn_predictions = np.array(nn_predictions)
    ground_truth_positions = np.array(ground_truth_positions)

    # Calculate metrics
    dt = server_data['dt']

    baseline_metrics = {
        'mae': calculate_mae(baseline_predictions, ground_truth_positions),
        'rmse': calculate_rmse(baseline_predictions, ground_truth_positions),
        'p95': calculate_percentile_error(baseline_predictions, ground_truth_positions, 95),
        'jerk': calculate_jerk(baseline_predictions, dt)
    }

    nn_metrics = {
        'mae': calculate_mae(nn_predictions, ground_truth_positions),
        'rmse': calculate_rmse(nn_predictions, ground_truth_positions),
        'p95': calculate_percentile_error(nn_predictions, ground_truth_positions, 95),
        'jerk': calculate_jerk(nn_predictions, dt)
    }

    # Print results
    print_error_stats("Baseline (Interpolation/Extrapolation)",
                      baseline_predictions, ground_truth_positions, dt)
    print_error_stats("Neural Network",
                      nn_predictions, ground_truth_positions, dt)

    # Print comparison
    print(f"\n{'='*60}")
    print("IMPROVEMENT (NN vs Baseline)")
    print(f"{'='*60}")

    for metric in ['mae', 'rmse', 'p95', 'jerk']:
        baseline_val = baseline_metrics[metric]
        nn_val = nn_metrics[metric]
        improvement = (baseline_val - nn_val) / baseline_val * 100

        symbol = "↓" if improvement > 0 else "↑"
        print(f"{metric.upper():6s}: {improvement:+6.2f}% {symbol}")

    return {
        'baseline': baseline_metrics,
        'nn': nn_metrics,
        'network_preset': network_preset
    }


def evaluate_all_conditions():
    """Evaluate on all network conditions."""
    results = {}

    for preset in ['good', 'average', 'poor']:
        results[preset] = evaluate_on_simulation(preset)

    # Summary table
    print(f"\n{'='*60}")
    print("SUMMARY ACROSS ALL NETWORK CONDITIONS")
    print(f"{'='*60}")

    print(f"\n{'Network':<12} {'Method':<10} {'MAE':<8} {'RMSE':<8} {'P95':<8} {'Jerk':<8}")
    print("-" * 60)

    for preset in ['good', 'average', 'poor']:
        baseline = results[preset]['baseline']
        nn = results[preset]['nn']

        print(f"{preset:<12} {'Baseline':<10} {baseline['mae']:<8.4f} {baseline['rmse']:<8.4f} "
              f"{baseline['p95']:<8.4f} {baseline['jerk']:<8.4f}")
        print(f"{'':<12} {'NN':<10} {nn['mae']:<8.4f} {nn['rmse']:<8.4f} "
              f"{nn['p95']:<8.4f} {nn['jerk']:<8.4f}")
        print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate prediction models')
    parser.add_argument('--network', type=str, default='all',
                        help='Network condition to evaluate (good/average/poor/all)')
    parser.add_argument('--max-ticks', type=int, default=1000,
                        help='Maximum ticks to evaluate')

    args = parser.parse_args()

    if args.network == 'all':
        evaluate_all_conditions()
    else:
        evaluate_on_simulation(args.network, args.max_ticks)
