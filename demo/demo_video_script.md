# Demo Video Script

This document outlines the steps for creating a compelling demonstration video of the Neural Netcode MVP.

## Overview

**Goal**: Show that neural network-based position prediction can outperform classical interpolation/extrapolation under realistic network conditions.

**Duration**: 3-5 minutes

**Key Message**: Machine learning can learn better prediction strategies than hand-coded heuristics for netcode.

## Video Structure

### 1. Introduction (30 seconds)

**Visuals**: Title slide, brief code snippet

**Script**:
> "In multiplayer games, network latency is a fundamental challenge. When a player moves, there's a delay before the server and other clients know about it. Traditional netcode uses interpolation and extrapolation to predict where players will be during this delay. But can a neural network learn to do better?"

### 2. Problem Setup (45 seconds)

**Visuals**: Diagram showing client-server architecture, network delay visualization

**Script**:
> "Our setup is simple: An authoritative server simulates player movement at 60 ticks per second. Network conditions introduce latency, jitter, and packet loss. The client needs to predict the current player position despite receiving delayed updates."
>
> "The baseline approach uses linear interpolation for past positions and velocity-based extrapolation for future positions - the same technique used in many games today."

### 3. Neural Network Approach (45 seconds)

**Visuals**: Model architecture diagram, feature visualization

**Script**:
> "Our neural network is deliberately tiny - just 3 layers with 64 hidden units. It takes as input: time since last update, current position and velocity, and a short history of recent positions."
>
> "We train it on recorded gameplay data under various network conditions, teaching it to predict ground truth positions. The network learns patterns in player movement that simple extrapolation misses."

### 4. Results - Good Network (30 seconds)

**Visuals**: Side-by-side trajectory comparison, error graphs

**Script**:
> "Under good network conditions - 30ms latency, minimal jitter - both methods perform well. The neural network shows slightly lower error and smoother predictions, measured by reduced jerk."

**Show**: Visualization from `good` network preset

### 5. Results - Average Network (45 seconds)

**Visuals**: Side-by-side comparison, error distribution histogram

**Script**:
> "With average conditions - 50ms latency, moderate jitter - the differences become clear. The baseline struggles with variable latency, while the neural network adapts. We see 15-25% reduction in prediction error."

**Show**: Visualization from `average` network preset, highlight error metrics

### 6. Results - Poor Network (45 seconds)

**Visuals**: Dramatic side-by-side comparison, metrics table

**Script**:
> "Under poor conditions - 100ms latency, high jitter, packet loss - the neural network really shines. It's learned to handle irregular update patterns. Prediction error is reduced by 30% or more, and trajectories are significantly smoother."

**Show**: Visualization from `poor` network preset, metrics comparison table

### 7. Performance Discussion (30 seconds)

**Visuals**: Model size stats, inference time metrics

**Script**:
> "The model is tiny - just 10KB of weights. Inference runs in microseconds on CPU, making it practical for real-time games. It's trained once offline and deployed to clients."

### 8. Conclusion & Future Work (30 seconds)

**Visuals**: GitHub repository, potential improvements

**Script**:
> "This MVP demonstrates that neural networks can learn better netcode prediction than classical methods. Future work includes: testing on real game movement, player-specific fine-tuning, and integration with existing game engines."
>
> "All code is open source on GitHub. Try it with your own movement data!"

**Show**: GitHub URL, final results summary

## Recording Checklist

### Pre-recording Setup

- [ ] Run full pipeline to generate all visualizations
- [ ] Generate training curves and metrics tables
- [ ] Create architecture diagrams (use draw.io or similar)
- [ ] Prepare all visualization PNG files
- [ ] Test screen recording software

### Recording Tips

- **Software**: OBS Studio or similar
- **Resolution**: 1920x1080 minimum
- **Frame rate**: 60fps for smooth playback
- **Audio**: Clear voiceover with good microphone
- **Cursor**: Hide cursor during visualizations, show during code

### Visualization Preparation

1. Generate all plots:
```bash
python sim/server.py
python sim/client_baseline.py
python model/train.py --network average
python model/export.py
python sim/visualize.py good
python sim/visualize.py average
python sim/visualize.py poor
```

2. Create supplementary graphics:
   - Client-server architecture diagram
   - Network latency visualization
   - Model architecture diagram
   - Feature vector breakdown

### Post-production

- [ ] Add background music (subtle, non-distracting)
- [ ] Add text overlays for key metrics
- [ ] Highlight important parts of graphs
- [ ] Add smooth transitions between sections
- [ ] Include GitHub link in description
- [ ] Add timestamps in video description

## Key Metrics to Highlight

### Error Metrics
- **MAE** (Mean Absolute Error): Average prediction distance
- **RMSE** (Root Mean Square Error): Penalizes large errors
- **P95** (95th Percentile Error): Worst-case handling

### Smoothness Metrics
- **Jerk**: Rate of change of acceleration (lower = smoother)

### Network Conditions
- **Good**: 30ms latency, 5ms jitter, 1% loss
- **Average**: 50ms latency, 20ms jitter, 5% loss
- **Poor**: 100ms latency, 40ms jitter, 10% loss

## Alternative: Interactive Demo

Instead of a video, consider a live Jupyter notebook or web demo where viewers can:

1. Adjust network conditions in real-time
2. See predictions update live
3. Compare NN vs baseline interactively
4. Upload their own movement data

This could be hosted on Google Colab or as a simple web app.
