"""
Visualization tool for comparing baseline vs neural network predictions.
Creates side-by-side plots showing prediction quality under various conditions.
"""

import numpy as np
import json
from sim.network import NetworkConditionPreset
from sim.client_baseline import BaselineClient
from sim.client_nn import NeuralNetClient
from sim.utils import calculate_error, print_error_stats


def visualize_predictions(network_preset='average', max_ticks=1000, render_prediction_offset_ms=125, model_weights_path='model/weights.json'):
    """
    Visualize and compare baseline vs NN predictions.
    PREDICTS AHEAD into the future by render_prediction_offset_ms.

    Args:
        network_preset: Network condition preset
        max_ticks: Maximum ticks to visualize
        render_prediction_offset_ms: How far ahead to predict (100-150ms)
        model_weights_path: Path to model weights file
    """
    print(f"Visualizing predictions with {network_preset} network...")
    print(f"Render prediction offset: {render_prediction_offset_ms}ms ahead")

    # Load server ground truth
    with open('data/raw/server_log.json', 'r') as f:
        server_data = json.load(f)

    # Calculate prediction offset in ticks
    tick_rate = server_data['tick_rate']
    prediction_offset_ticks = int((render_prediction_offset_ms / 1000.0) * tick_rate)
    print(f"Prediction offset: {prediction_offset_ticks} ticks")

    # Limit ticks for visualization
    max_ticks = min(max_ticks, len(server_data['ticks']) - prediction_offset_ticks)

    # Create network simulator
    network = getattr(NetworkConditionPreset, network_preset)()

    # Create clients
    baseline_client = BaselineClient(tick_rate=server_data['tick_rate'])
    nn_client = NeuralNetClient(model_weights_path=model_weights_path, tick_rate=server_data['tick_rate'])

    # Full dataset
    all_positions = [np.array(p) for p in server_data['positions']]
    all_velocities = [np.array(v) for v in server_data['velocities']]

    # Send server updates through network
    for tick in range(len(all_positions)):
        network.send_packet({
            'tick': tick,
            'position': all_positions[tick],
            'velocity': all_velocities[tick]
        }, tick)

    # Collect predictions with latency tracking
    baseline_predictions = []
    nn_predictions = []
    ground_truth_positions = []
    prediction_ticks = []
    latencies = []  # Track latency for each prediction

    for tick in range(max_ticks):
        # Receive packets and track most recent latency
        packets = network.receive_packets(tick)
        current_latency = None
        for packet in packets:
            baseline_client.receive_update(
                packet['tick'], packet['position'], packet['velocity']
            )
            nn_client.receive_update(
                packet['tick'], packet['position'], packet['velocity']
            )
            # Calculate latency: arrival_tick - send_tick
            packet_latency = (tick - packet['tick']) * server_data['dt'] * 1000  # ms
            current_latency = packet_latency

        # Predict AHEAD into the future
        future_tick = tick + prediction_offset_ticks

        # Make predictions for the future tick
        baseline_pred = baseline_client.predict_position(future_tick)
        nn_pred = nn_client.predict_position(future_tick)

        baseline_predictions.append(baseline_pred)
        nn_predictions.append(nn_pred)
        ground_truth_positions.append(all_positions[future_tick])
        prediction_ticks.append(tick)
        latencies.append(current_latency if current_latency is not None else 0)

    # Convert to numpy arrays
    baseline_predictions = np.array(baseline_predictions)
    nn_predictions = np.array(nn_predictions)
    ground_truth_positions = np.array(ground_truth_positions)

    # Calculate errors
    baseline_errors = calculate_error(baseline_predictions, ground_truth_positions)
    nn_errors = calculate_error(nn_predictions, ground_truth_positions)

    # Print comprehensive statistics
    print("\n" + "=" * 70)
    print(f"COMPARISON: {network_preset.upper()} NETWORK (125ms render prediction)")
    print("=" * 70)

    print_error_stats("Baseline (Interpolation/Extrapolation)",
                      baseline_predictions, ground_truth_positions, server_data['dt'])
    print_error_stats("Neural Network",
                      nn_predictions, ground_truth_positions, server_data['dt'])

    # Calculate improvement percentages
    print("\n" + "=" * 70)
    print("IMPROVEMENT (NN vs Baseline)")
    print("=" * 70)

    from sim.utils import calculate_mae, calculate_rmse, calculate_percentile_error, calculate_jerk

    baseline_mae = calculate_mae(baseline_predictions, ground_truth_positions)
    nn_mae = calculate_mae(nn_predictions, ground_truth_positions)
    mae_improvement = ((baseline_mae - nn_mae) / baseline_mae) * 100

    baseline_rmse = calculate_rmse(baseline_predictions, ground_truth_positions)
    nn_rmse = calculate_rmse(nn_predictions, ground_truth_positions)
    rmse_improvement = ((baseline_rmse - nn_rmse) / baseline_rmse) * 100

    baseline_p95 = calculate_percentile_error(baseline_predictions, ground_truth_positions, 95)
    nn_p95 = calculate_percentile_error(nn_predictions, ground_truth_positions, 95)
    p95_improvement = ((baseline_p95 - nn_p95) / baseline_p95) * 100

    baseline_jerk = calculate_jerk(baseline_predictions, server_data['dt'])
    nn_jerk = calculate_jerk(nn_predictions, server_data['dt'])
    jerk_improvement = ((baseline_jerk - nn_jerk) / baseline_jerk) * 100

    print(f"MAE:  {mae_improvement:+7.2f}% {'better' if mae_improvement > 0 else 'worse'}")
    print(f"RMSE: {rmse_improvement:+7.2f}% {'better' if rmse_improvement > 0 else 'worse'}")
    print(f"P95:  {p95_improvement:+7.2f}% {'better' if p95_improvement > 0 else 'worse'}")
    print(f"Jerk: {jerk_improvement:+7.2f}% {'smoother' if jerk_improvement > 0 else 'rougher'}")

    # Catastrophic error metrics
    cat_thresh = 1.5  # Catastrophic error threshold
    baseline_catastrophic = np.sum(baseline_errors > cat_thresh)
    nn_catastrophic = np.sum(nn_errors > cat_thresh)
    baseline_cat_rate = baseline_catastrophic / len(baseline_errors) * 100
    nn_cat_rate = nn_catastrophic / len(nn_errors) * 100

    # Additional detailed metrics
    print("\n" + "=" * 70)
    print("DETAILED ANALYSIS")
    print("=" * 70)
    print(f"Total predictions: {len(baseline_predictions)}")
    print(f"Baseline errors > 1.0: {np.sum(baseline_errors > 1.0)} ({np.sum(baseline_errors > 1.0)/len(baseline_errors)*100:.1f}%)")
    print(f"NN errors > 1.0:       {np.sum(nn_errors > 1.0)} ({np.sum(nn_errors > 1.0)/len(nn_errors)*100:.1f}%)")
    print(f"\nCatastrophic errors (> {cat_thresh}):")
    print(f"Baseline: {baseline_catastrophic} ({baseline_cat_rate:.1f}%)")
    print(f"NN:       {nn_catastrophic} ({nn_cat_rate:.1f}%)")
    print(f"\nMax baseline error: {baseline_errors.max():.4f}")
    print(f"Max NN error:       {nn_errors.max():.4f}")
    print(f"Median baseline error: {np.median(baseline_errors):.4f}")
    print(f"Median NN error:       {np.median(nn_errors):.4f}")

    # Regime-stratified robustness report
    print("\n" + "=" * 70)
    print("REGIME-STRATIFIED ANALYSIS")
    print("=" * 70)

    latencies_array = np.array(latencies)

    # Define latency regimes
    regimes = [
        ("Low", 0, 120),
        ("Med", 120, 180),
        ("High", 180, float('inf'))
    ]

    print(f"{'Model':<12} {'Regime':<8} {'RMSE':<8} {'P95':<8} {'Max':<8} {'Cat%':<8}")
    print("-" * 70)

    for regime_name, lat_min, lat_max in regimes:
        # Select samples in this latency regime
        regime_mask = (latencies_array >= lat_min) & (latencies_array < lat_max)
        n_samples = np.sum(regime_mask)

        if n_samples > 0:
            regime_baseline_preds = baseline_predictions[regime_mask]
            regime_nn_preds = nn_predictions[regime_mask]
            regime_ground_truth = ground_truth_positions[regime_mask]

            # Calculate metrics for baseline
            baseline_regime_errors = calculate_error(regime_baseline_preds, regime_ground_truth)
            baseline_regime_rmse = calculate_rmse(regime_baseline_preds, regime_ground_truth)
            baseline_regime_p95 = calculate_percentile_error(regime_baseline_preds, regime_ground_truth, 95)
            baseline_regime_max = baseline_regime_errors.max()
            baseline_regime_cat_rate = np.sum(baseline_regime_errors > cat_thresh) / len(baseline_regime_errors) * 100

            # Calculate metrics for NN
            nn_regime_errors = calculate_error(regime_nn_preds, regime_ground_truth)
            nn_regime_rmse = calculate_rmse(regime_nn_preds, regime_ground_truth)
            nn_regime_p95 = calculate_percentile_error(regime_nn_preds, regime_ground_truth, 95)
            nn_regime_max = nn_regime_errors.max()
            nn_regime_cat_rate = np.sum(nn_regime_errors > cat_thresh) / len(nn_regime_errors) * 100

            # Print baseline
            print(f"{'Baseline':<12} {regime_name:<8} {baseline_regime_rmse:<8.3f} {baseline_regime_p95:<8.3f} {baseline_regime_max:<8.3f} {baseline_regime_cat_rate:<8.1f}")
            # Print NN
            print(f"{'NN':<12} {regime_name:<8} {nn_regime_rmse:<8.3f} {nn_regime_p95:<8.3f} {nn_regime_max:<8.3f} {nn_regime_cat_rate:<8.1f}")
        else:
            print(f"{'Baseline':<12} {regime_name:<8} {'N/A':<8} {'N/A':<8} {'N/A':<8} {'N/A':<8}")
            print(f"{'NN':<12} {regime_name:<8} {'N/A':<8} {'N/A':<8} {'N/A':<8} {'N/A':<8}")

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    if mae_improvement > 5:
        print("[SUCCESS] Neural network significantly outperforms baseline!")
    elif mae_improvement > 0:
        print("[GOOD] Neural network shows improvement over baseline")
    else:
        print("[NEEDS WORK] Baseline still outperforms neural network")
    print("=" * 70)


def visualize_all_conditions():
    """Visualize all network conditions."""
    for preset in ['good', 'average', 'poor']:
        visualize_predictions(preset)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Visualize and compare baseline vs NN predictions')
    parser.add_argument('network_preset', type=str, nargs='?', default='average',
                       choices=['good', 'average', 'poor'],
                       help='Network condition preset')
    parser.add_argument('--model-weights', type=str, default='model/weights.json',
                       help='Path to model weights file (e.g., model/weights_poor.json)')
    parser.add_argument('--max-ticks', type=int, default=1000,
                       help='Maximum ticks to visualize')

    args = parser.parse_args()

    visualize_predictions(
        network_preset=args.network_preset,
        max_ticks=args.max_ticks,
        model_weights_path=args.model_weights
    )
