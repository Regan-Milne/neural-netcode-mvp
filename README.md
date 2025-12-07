# Neural Netcode MVP

A minimal viable product demonstrating neural network-based netcode prediction for multiplayer games. This project trains a small MLP to predict player positions under network latency, comparing its performance against classical interpolation/extrapolation techniques.

## Project Description

Traditional netcode uses interpolation and extrapolation heuristics to predict player positions during network delays. This MVP explores whether a neural network can learn better prediction strategies by training on logged movement data.

The system simulates:
- An authoritative server running physics
- Network conditions (latency, jitter, packet loss)
- Two client prediction approaches: baseline (classical) and neural network-based

## MVP Goal

Demonstrate that a tiny neural network can match or outperform classical prediction techniques for player movement under realistic network conditions, with potential for:
- Lower prediction error
- Smoother trajectories (reduced jerk)
- Better handling of variable latency

## Setup

```bash
pip install -r requirements.txt
```

## How to Run the Simulation

### 1. Generate Training Data

Run the server simulation with the baseline client to collect training data:

```bash
python sim/server.py
```

This will generate movement logs in `data/raw/`.

### 2. Train the Model

Process the raw data and train the neural network:

```bash
# Process raw logs into training-ready format
python model/dataset.py

# Train the model
python model/train.py
```

The trained model will be saved in `model/checkpoints/`.

### 3. Export Model for Inference

Export the trained weights for client-side inference:

```bash
python model/export.py
```

This creates a lightweight weight file that can be loaded by the NN client.

### 4. Run Visualization

Compare baseline vs neural network predictions:

```bash
python sim/visualize.py
```

This will create side-by-side visualizations showing:
- Server ground truth
- Baseline prediction (interpolation/extrapolation)
- Neural network prediction
- Error metrics over time

## How to Evaluate

Run the evaluation script to compare NN vs baseline:

```bash
python model/eval.py
```

This outputs:
- Mean prediction error
- Jerk (smoothness metric)
- Performance under varying latency conditions

## Architecture

### Simulation (`sim/`)
- `server.py`: Authoritative server with simple FPS-like physics
- `network.py`: Simulated network layer (latency, jitter, packet loss)
- `client_baseline.py`: Classical interpolation/extrapolation
- `client_nn.py`: Neural network-based prediction
- `visualize.py`: Side-by-side comparison visualization
- `utils.py`: Shared utilities

### Model (`model/`)
- `model.py`: Tiny MLP architecture (32 → 64 → 64 → 2)
- `dataset.py`: PyTorch dataset for training
- `train.py`: Training loop
- `eval.py`: Performance comparison metrics
- `export.py`: Model weight export for inference

### Data (`data/`)
- `raw/`: Raw simulation logs
- `processed/`: Training-ready numpy/tensor files

### Demo (`demo/`)
- `demo_video_script.md`: Instructions for creating showcase video

## Next Steps

- Test with more complex movement patterns
- Optimize network architecture
- Add real-time inference benchmarks
- Integrate with actual game engine

## License

MIT
