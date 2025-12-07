"""
Utility functions for the simulation.
"""

import numpy as np


def calculate_error(predicted, ground_truth):
    """
    Calculate prediction error (Euclidean distance).

    Args:
        predicted: Predicted positions (N, 2)
        ground_truth: Ground truth positions (N, 2)

    Returns:
        Array of errors for each sample
    """
    return np.linalg.norm(predicted - ground_truth, axis=1)


def calculate_jerk(positions, dt):
    """
    Calculate jerk (rate of change of acceleration) as a smoothness metric.
    Lower jerk = smoother trajectory.

    Args:
        positions: Position trajectory (N, 2)
        dt: Time delta between samples

    Returns:
        Mean absolute jerk
    """
    if len(positions) < 4:
        return 0.0

    # Calculate velocities
    velocities = np.diff(positions, axis=0) / dt

    # Calculate accelerations
    accelerations = np.diff(velocities, axis=0) / dt

    # Calculate jerk
    jerk = np.diff(accelerations, axis=0) / dt

    # Return mean absolute jerk
    return np.mean(np.abs(jerk))


def calculate_mae(predicted, ground_truth):
    """Mean Absolute Error."""
    errors = calculate_error(predicted, ground_truth)
    return np.mean(errors)


def calculate_rmse(predicted, ground_truth):
    """Root Mean Square Error."""
    errors = calculate_error(predicted, ground_truth)
    return np.sqrt(np.mean(errors ** 2))


def calculate_percentile_error(predicted, ground_truth, percentile=95):
    """Calculate percentile error (e.g., 95th percentile)."""
    errors = calculate_error(predicted, ground_truth)
    return np.percentile(errors, percentile)


def print_error_stats(name, predicted, ground_truth, dt=1/60):
    """
    Print comprehensive error statistics.

    Args:
        name: Name of the method (for printing)
        predicted: Predicted positions
        ground_truth: Ground truth positions
        dt: Time delta
    """
    mae = calculate_mae(predicted, ground_truth)
    rmse = calculate_rmse(predicted, ground_truth)
    p95 = calculate_percentile_error(predicted, ground_truth, 95)
    jerk = calculate_jerk(predicted, dt)

    print(f"\n{name}:")
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  P95:  {p95:.4f}")
    print(f"  Jerk: {jerk:.4f}")


def moving_average(data, window_size=5):
    """
    Apply moving average smoothing.

    Args:
        data: Input array (N, D)
        window_size: Size of smoothing window

    Returns:
        Smoothed array
    """
    if len(data) < window_size:
        return data

    # Pad the data
    pad_size = window_size // 2
    padded = np.pad(data, ((pad_size, pad_size), (0, 0)), mode='edge')

    # Apply moving average
    smoothed = np.zeros_like(data)
    for i in range(len(data)):
        smoothed[i] = np.mean(padded[i:i+window_size], axis=0)

    return smoothed
