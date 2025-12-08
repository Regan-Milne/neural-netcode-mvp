# Robustness-Focused Neural Network Experiments

## Overview

This project focuses on **reducing catastrophic prediction errors** in networked multiplayer games, rather than optimizing for average-case metrics. The neural network is explicitly designed to handle challenging network conditions where classical interpolation/extrapolation fails.

## Training for Robustness

### Heavy-Tail Loss

The heavy-tail loss function penalizes large prediction errors more heavily than standard MSE:

```python
# For each sample:
error_magnitude = ||prediction - target||
if error_magnitude < tau:
    loss = error^2  # Normal MSE
else:
    loss = alpha * error^2  # Heavy penalty
```

**Parameters:**
- `tau` (default: 1.0): Threshold for "feels bad in-game" errors
- `alpha` (default: 4.0): Penalty multiplier for catastrophic errors

### Usage

Train with default MSE (baseline):
```bash
python -m model.train --epochs 150
```

Train with heavy-tail loss (robustness-focused):
```bash
python -m model.train --epochs 150 --use-heavy-tail-loss --p95-tau 1.0 --p95-alpha 4.0
```

## Evaluation Metrics

The evaluation script now includes:

1. **Catastrophic Error Rate**: Percentage of predictions with error > 1.5 units
2. **Regime-Stratified Analysis**: Performance bucketed by network latency:
   - **Low**: latency < 120ms
   - **Med**: 120ms ≤ latency < 180ms
   - **High**: latency ≥ 180ms

### Running Evaluation

```bash
# Generate server data (5 minutes)
python -m sim.server 300

# Generate training data
python -m sim.client_baseline

# Train model
python -m model.train --epochs 150 --use-heavy-tail-loss

# Export and evaluate
python -m model.export --input-dim 20
python -m sim.visualize average
```

## Key Findings

### NN Strengths
- **Better P95 errors**: ~8-28% improvement over baseline
- **Lower catastrophic rate** in low/medium latency regimes
- **Lower maximum errors**: Avoids worst-case teleportation/rubber-banding

### NN Weaknesses
- **Higher average error (MAE/RMSE)**: Focus on worst-case means sacrificing typical accuracy
- **Higher jerk (roughness)**: Predictions less smooth than linear extrapolation
- **High latency regime**: Struggles more than baseline when latency > 180ms

### Trade-off

The NN is optimized for **player experience under bad network conditions**, prioritizing avoidance of jarring visual artifacts (teleportation, rubber-banding) over minimizing average prediction error.

## Network Conditions

Training data includes realistic network simulation:
- **Latency**: 120-200ms base + ±50ms jitter
- **Packet loss**: 1-5%
- **Packet reordering**: ~8%
- **Burst mode**: Simulates Wi-Fi/cellular congestion
- **Render prediction offset**: 125ms ahead (realistic for 60Hz games)

## Architecture

- **Model**: Simple MLP (20→64→64→2)
- **Parameters**: ~5,600
- **Input features**: Position history, estimated velocity, tick deltas (no server velocity)
- **Output**: Predicted (x, y) position
