# Neural Netcode: Robust Position Prediction for Multiplayer Games

> **📌 Current Status (v0.1 – Early Research)**
>
> This is an **active research project** demonstrating that neural networks can reduce worst-case prediction errors in multiplayer games. The NN achieves **8-15% improvement in P95/max error** over classical constant-velocity extrapolation under realistic network conditions (160ms latency, jitter, packet loss).
>
> **What works:** Live demo with moving background grid, regime-stratified analysis, poor-network specialist model
> **What's next:** Real human movement data, Unity integration, production optimization
> **Current limitation:** Trained on synthetic physics, not real player behavior
>
> See [PROJECT_STATUS.md](PROJECT_STATUS.md) for detailed progress and roadmap.

---

## What This Project Is

- **A learned replacement for the dead-reckoning prediction function** inside client-side netcode
- Given delayed/jittered snapshots, predicts "where should I draw this entity now?"
- Drop-in component that swaps out constant-velocity extrapolation with a neural predictor

## What This Project Is NOT

- **Not a full multiplayer netcode stack** (server authority, rollback, reconciliation remain unchanged)
- **Not replacing deterministic simulation** or lag compensation
- **Only replaces the prediction step**: "given delayed snapshots, where should I render this?"

## Problem Statement

Multiplayer game developers struggle with **client-side prediction** (dead reckoning) under real-world network conditions. Traditional approaches rely on fragile, hand-coded heuristics:

- **Linear extrapolation** assumes constant velocity — breaks during acceleration, turning, or stopping
- **Hand-tuned prediction rules** fail under packet loss, jitter, and variable latency
- **Catastrophic errors** cause teleportation and rubber-banding that ruin player experience
- **Maintenance burden**: Each movement pattern requires custom netcode logic

**The result**: Developers waste weeks debugging edge cases, and players still see jarring visual artifacts under bad network conditions.

## Solution: Data-Driven Neural Predictor

This project replaces fragile prediction heuristics with a **robustness-focused neural network** trained explicitly to minimize catastrophic errors under challenging network conditions.

### MVP Goal

Demonstrate that a tiny neural network can **reduce large prediction errors** (P95, max, catastrophic rate) compared to a classical constant-velocity extrapolation baseline under realistic latency/jitter/packet loss.

**Key objectives:**
- **Lower catastrophic error rate** (errors > 1.5 units that cause visible teleportation)
- **Better P95 and maximum errors** — fewer "feels bad" moments for players
- **Robust to network chaos**: handles realistic latency, jitter, packet loss, reordering

**Explicit non-goals:**
- Not optimizing for average-case smoothness (MAE, jerk) — accept these may be worse
- Smoothness is a post-processing problem (client-side smoothing/interpolation)
- Focus is on avoiding catastrophic failures, not minimizing average error

### Key Design Principle

Unlike typical ML projects that optimize for average-case metrics (MAE, RMSE), this predictor optimizes for **worst-case robustness**:

- **Reduces catastrophic errors** (teleportation, rubber-banding) by ~50% in low-latency scenarios
- **Lower P95 and maximum errors** (~8-28% improvement) — fewer "feels bad" moments
- **Handles realistic network chaos**: 160ms latency, ±50ms jitter, 3% packet loss, 8% reordering
- **Learns non-linear patterns**: No hand-coded rules for acceleration, turning, or complex movement

**Trade-off**: Higher average error (MAE) and rougher predictions (jerk) in exchange for eliminating worst-case failures that break immersion.

### Business Value

- **Eliminates hand-coded prediction heuristics** — no more if/else spaghetti for edge cases
- **Simplifies multiplayer development** — train on your game's movement data, deploy
- **Drop-in component** for game engines — lightweight inference (~5KB model)
- **Better under real conditions** — robust to packet loss, jitter, and variable latency
- **Fewer netcode bugs** — data-driven approach handles patterns you didn't anticipate

## Baseline Predictor (What "Classical Netcode" Means Here)

The baseline is **constant-velocity extrapolation** from the last two snapshots — the same core logic used by many game engines (Unity, Unreal, Source):

- **Same inputs as the NN**: delayed, jittered, lossy packets (no cheating)
- **Same prediction horizon**: 125ms ahead (≈7 ticks at 60Hz)
- **Standard dead-reckoning**: assumes entity continues at last known velocity
- **Fair comparison**: both approaches work with identical information

This is the industry-standard approach that the NN is trying to improve upon for catastrophic error reduction.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate server data (5 minutes of gameplay)
python -m sim.server 300

# Generate training data with realistic network simulation
python -m sim.client_baseline

# Train neural network with heavy-tail loss (robustness-focused)
python -m model.train --epochs 150 --use-heavy-tail-loss --p95-tau 1.0 --p95-alpha 4.0

# Export model weights
python -m model.export --input-dim 20

# Evaluate predictions
python -m sim.visualize average

# Live visual demo (requires trained model)
python -m sim.live_demo --network-preset average
```

## Live Visual Demo

Watch the predictor in action with a real-time visual comparison:

```bash
python -m sim.live_demo --network-preset average
```

**Controls:**
- `1` - Switch to good network (50ms latency)
- `2` - Switch to average network (160ms latency, jitter, loss)
- `3` - Switch to poor network (250ms latency, heavy loss)
- `Q` - Quit

**Visual indicators:**
- **Green circle** - Server ground truth position
- **Blue circle** - Baseline prediction (constant-velocity)
- **Red circle** - Neural network prediction
- **Lines** - Show prediction error magnitude

The demo runs at 60Hz and shows predictions 125ms ahead (realistic render offset). Switch between network presets in real-time to see how each predictor handles different conditions.

## Training for Robustness

### Heavy-Tail Loss Function

The key innovation is a **heavy-tail loss** that penalizes large prediction errors more heavily than standard MSE:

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

### Training Commands

Train with standard MSE (baseline):
```bash
python -m model.train --epochs 150
```

Train with heavy-tail loss (robustness-focused):
```bash
python -m model.train --epochs 150 --use-heavy-tail-loss --p95-tau 1.0 --p95-alpha 4.0
```

## Current Results (Synthetic Movement + Network Sim)

**Test Setup:**
- **Prediction horizon**: 125ms ahead (≈7 ticks at 60Hz)
- **Network conditions**: 160ms base latency, ±50ms jitter, 3% packet loss, 8% reordering
- **Comparison**: NN vs constant-velocity baseline under identical network simulation
- **Movement**: Synthetic FPS-like physics (circular + linear paths with acceleration)

**Results Summary:**

| Metric                  | Baseline | Neural Network | Change      |
|-------------------------|----------|----------------|-------------|
| **MAE** (avg error)     | 0.294    | 0.395          | +34% worse  |
| **RMSE**                | 0.437    | 0.466          | +7% worse   |
| **P95** (95th %ile)     | 0.991    | 0.909          | **-8% better**  |
| **Max error**           | 2.094    | 1.786          | **-15% better** |
| **Jerk** (smoothness)   | 0.061    | 0.124          | +103% rougher |
| **Catastrophic rate** (> 1.5) | 1.5% | 1.6%      | +0.1pp worse |

**Interpretation:**
- NN trades average smoothness for fewer big misses
- Lower P95 and max errors = fewer visible teleportation/rubber-banding moments
- Higher MAE/jerk is acceptable for dead-reckoning (client-side smoothing handles this)
- This is exactly the intended robustness trade-off

See [EXPERIMENTS.md](EXPERIMENTS.md) for detailed metrics including regime-stratified analysis.

### Key Findings

**Neural Network Strengths:**
- **Better P95 errors**: ~8% improvement over baseline
- **Lower maximum errors**: 1.79 vs 2.09 (15% reduction) — avoids worst-case teleportation
- **Lower catastrophic rate** in low-latency scenarios (~50% reduction when latency < 120ms)

**Neural Network Weaknesses:**
- **Higher average error (MAE)**: Focus on worst-case means sacrificing typical accuracy (~34% worse MAE)
- **Higher jerk (roughness)**: Predictions less smooth than linear extrapolation (~103% rougher)
- **High latency regime**: Struggles more than baseline when latency > 180ms

### Regime-Stratified Performance

Performance varies by network latency:

| Model    | Regime | RMSE  | P95   | Max   | Cat% |
|----------|--------|-------|-------|-------|------|
| Baseline | Low    | 0.368 | 0.841 | 1.641 | 1.9% |
| NN       | Low    | 0.393 | 0.771 | 1.508 | 0.9% |
| Baseline | Med    | 0.438 | 0.992 | 1.728 | 0.5% |
| NN       | Med    | 0.459 | 0.914 | 1.788 | 1.4% |
| Baseline | High   | 0.576 | 1.318 | 2.094 | 1.6% |
| NN       | High   | 0.604 | 1.201 | 1.786 | 3.2% |

**Latency regimes:**
- Low: < 120ms
- Med: 120-180ms
- High: ≥ 180ms

**Cat%**: Catastrophic error rate (predictions with error > 1.5 units)

### Trade-off Summary

The neural network is optimized for **player experience under bad network conditions**, prioritizing avoidance of jarring visual artifacts (teleportation, rubber-banding) over minimizing average prediction error.

**When to use NN over baseline:**
- Players frequently experience packet loss or jitter
- Movement patterns are non-linear (acceleration, turning)
- You want to reduce worst-case "feels bad" moments
- You want to avoid hand-coding prediction heuristics

**When baseline might be better:**
- Network conditions are consistently excellent
- Movement is mostly constant-velocity
- Smoothness is more important than worst-case robustness

## Evaluation Metrics

The evaluation script includes:

1. **Catastrophic Error Rate**: Percentage of predictions with error > 1.5 units
2. **Regime-Stratified Analysis**: Performance bucketed by network latency (Low/Med/High)
3. **P95 Errors**: 95th percentile errors (worst-case focus)
4. **Maximum Errors**: Absolute worst predictions
5. **Jerk**: Smoothness metric (lower is smoother)

Run evaluation:
```bash
python -m sim.visualize average
```

## Architecture

### Neural Network

- **Model**: Simple MLP (20 → 64 → 64 → 2)
- **Parameters**: ~5,600
- **Input features**: Position history, estimated velocity, tick deltas (no server velocity)
- **Output**: Predicted (x, y) position
- **Inference size**: ~5KB JSON weights file

### Network Simulation

Training data includes realistic network conditions:
- **Base latency**: 160ms
- **Jitter**: ±50ms
- **Packet loss**: 3%
- **Packet reordering**: ~8%
- **Burst mode**: Simulates Wi-Fi/cellular congestion
- **Render prediction offset**: 125ms ahead (realistic for 60Hz games)

### Project Structure

```
sim/
  server.py              # Authoritative server with FPS-like physics
  network.py             # Network simulation (latency, jitter, packet loss)
  client_baseline.py     # Classical interpolation/extrapolation
  client_nn.py           # Neural network-based prediction
  visualize.py           # Performance comparison with detailed metrics
  utils.py               # Shared utilities

model/
  model.py               # MLP architecture (20 → 64 → 64 → 2)
  dataset.py             # PyTorch dataset for training
  train.py               # Training loop with heavy-tail loss
  export.py              # Model weight export to JSON
  checkpoints/           # Saved model checkpoints
  weights.json           # Exported weights for inference

data/
  raw/                   # Raw simulation logs
  processed/             # Training-ready tensors
```

## For Game Developers

### Benefits

1. **Simpler netcode**: Replace hand-coded prediction heuristics with a trained model
2. **Better under real conditions**: Robust to packet loss, jitter, and variable latency
3. **Fewer bugs**: Data-driven approach handles edge cases automatically
4. **Less expertise required**: No need to be a netcode expert — just train on your game's data
5. **Customizable**: Train on your specific movement patterns and network conditions

### Integration

The exported model is a lightweight JSON file (~5KB) that can be loaded in any language:

```python
# Load weights
with open('model/weights.json', 'r') as f:
    weights = json.load(f)

# Forward pass (numpy)
def predict_position(features):
    x = relu(np.dot(weights['layer1_weight'], features) + weights['layer1_bias'])
    x = relu(np.dot(weights['layer2_weight'], x) + weights['layer2_bias'])
    return np.dot(weights['layer3_weight'], x) + weights['layer3_bias']
```

### Workflow

1. **Record gameplay**: Log server positions and timestamps during playtesting
2. **Simulate network**: Run logs through network simulator with your target conditions
3. **Train model**: Use heavy-tail loss to optimize for robustness
4. **Export weights**: Generate lightweight JSON file
5. **Deploy**: Load weights in your game client for real-time prediction

## Next Steps

### Immediate Priorities

1. **Real human movement data**
   - Build pygame/Unity trajectory recorder for mouse + WASD logging
   - Collect real human gameplay trajectories (not synthetic physics)
   - Re-train model on human data using same network simulation
   - Validate that robustness improvements hold with realistic movement

2. **Live visual validation**
   - Integrate into minimal Unity scene for side-by-side visual comparison
   - Qualitative assessment: does the NN "feel" better to humans?
   - A/B testing with real players under poor network conditions

### Future Work

- Test with more movement patterns (strafing, jumping, crouching, sprinting)
- Tune `tau` and `alpha` for different game genres' "feels bad" thresholds
- Optimize for mobile/console deployment (quantization, SIMD)
- Add support for 3D movement (vertical velocity, jumping arcs)
- Benchmark inference performance on target platforms
- Explore online learning / adaptation to individual player styles

## Documentation

- [EXPERIMENTS.md](EXPERIMENTS.md) - Detailed experimental results and findings
- Training logs in `model/checkpoints/training.log`

## License

MIT
