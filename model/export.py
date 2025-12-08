"""
Export trained model weights for client-side inference.
Converts PyTorch model to JSON format for easy loading in client.
"""

import torch
import json
from pathlib import Path
from model.model import create_model


def export_model_weights(checkpoint_path='model/checkpoints/best_model.pth',
                         output_path='model/weights.json',
                         input_dim=32,
                         hidden=64,
                         dropout=0.0):
    """
    Export model weights to JSON format.

    Args:
        checkpoint_path: Path to trained model checkpoint
        output_path: Path to save exported weights
        input_dim: Input dimension
        hidden: Hidden layer size
        dropout: Dropout probability used during training
    """
    print(f"Exporting model weights from {checkpoint_path}...")

    # Load model (dropout doesn't affect inference, but need correct architecture)
    model = create_model(input_dim=input_dim, hidden=hidden, dropout=dropout)

    if Path(checkpoint_path).exists():
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  Loaded checkpoint (epoch {checkpoint['epoch']}, "
              f"val_loss: {checkpoint['val_loss']:.6f})")
    else:
        print(f"  Warning: Checkpoint not found, using random weights!")

    model.eval()

    # Extract weights
    state_dict = model.state_dict()

    # Convert to JSON-serializable format
    weights = {}

    # Layer 1: First Linear layer (always net.0)
    weights['layer1_weight'] = state_dict['net.0.weight'].numpy().tolist()
    weights['layer1_bias'] = state_dict['net.0.bias'].numpy().tolist()

    # Layer 2: Second Linear layer (could be net.2 or net.3 depending on dropout)
    layer2_idx = 3 if dropout > 0 else 2
    weights['layer2_weight'] = state_dict[f'net.{layer2_idx}.weight'].numpy().tolist()
    weights['layer2_bias'] = state_dict[f'net.{layer2_idx}.bias'].numpy().tolist()

    # Layer 3: Output Linear layer (could be net.4, net.5, or net.6 depending on dropout)
    if dropout > 0:
        layer3_idx = 6  # net.0(Linear), net.1(ReLU), net.2(Dropout), net.3(Linear), net.4(ReLU), net.5(Dropout), net.6(Linear)
    else:
        layer3_idx = 4  # net.0(Linear), net.1(ReLU), net.2(Linear), net.3(ReLU), net.4(Linear)

    weights['layer3_weight'] = state_dict[f'net.{layer3_idx}.weight'].numpy().tolist()
    weights['layer3_bias'] = state_dict[f'net.{layer3_idx}.bias'].numpy().tolist()

    # Add metadata
    weights['metadata'] = {
        'input_dim': input_dim,
        'hidden_dim': hidden,
        'output_dim': 2,
        'architecture': 'MLP',
        'layers': [input_dim, hidden, hidden, 2]
    }

    # Save to JSON
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(weights, f, indent=2)

    # Get file size
    file_size = Path(output_path).stat().st_size

    print(f"[OK] Exported weights to {output_path}")
    print(f"  File size: {file_size / 1024:.2f} KB")
    print(f"  Architecture: {weights['metadata']['layers']}")

    # Verify by loading
    with open(output_path, 'r') as f:
        loaded = json.load(f)

    print(f"[OK] Verified: Successfully loaded exported weights")

    return output_path


def verify_export(weights_path='model/weights.json'):
    """
    Verify exported weights by doing a forward pass.

    Args:
        weights_path: Path to exported weights
    """
    print(f"\nVerifying exported weights from {weights_path}...")

    import numpy as np

    with open(weights_path, 'r') as f:
        weights = json.load(f)

    # Get architecture info
    metadata = weights['metadata']
    print(f"  Architecture: {metadata['layers']}")

    # Create dummy input
    input_dim = metadata['input_dim']
    dummy_input = np.random.randn(input_dim).astype(np.float32)

    print(f"  Input shape: ({input_dim},)")

    # Forward pass using numpy
    def relu(x):
        return np.maximum(0, x)

    # Layer 1
    w1 = np.array(weights['layer1_weight'])
    b1 = np.array(weights['layer1_bias'])
    x = relu(np.dot(w1, dummy_input) + b1)

    # Layer 2
    w2 = np.array(weights['layer2_weight'])
    b2 = np.array(weights['layer2_bias'])
    x = relu(np.dot(w2, x) + b2)

    # Layer 3
    w3 = np.array(weights['layer3_weight'])
    b3 = np.array(weights['layer3_bias'])
    output = np.dot(w3, x) + b3

    print(f"  Output shape: {output.shape}")
    print(f"  Sample output: {output}")

    print("[OK] Verification successful!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Export model weights')
    parser.add_argument('--checkpoint', type=str,
                        default='model/checkpoints/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--output', type=str,
                        default='model/weights.json',
                        help='Output path for exported weights')
    parser.add_argument('--input-dim', type=int, default=32,
                        help='Input dimension')
    parser.add_argument('--hidden', type=int, default=64,
                        help='Hidden layer size')
    parser.add_argument('--dropout', type=float, default=0.0,
                        help='Dropout probability used during training')
    parser.add_argument('--verify', action='store_true',
                        help='Verify exported weights')

    args = parser.parse_args()

    output_path = export_model_weights(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        input_dim=args.input_dim,
        hidden=args.hidden,
        dropout=args.dropout
    )

    if args.verify:
        verify_export(output_path)
