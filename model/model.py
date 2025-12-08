"""
Neural network model for position prediction.
Tiny MLP architecture designed for low-latency inference.
"""

import torch
import torch.nn as nn


class PositionPredictionNet(nn.Module):
    def __init__(self, input_dim=32, hidden=64, output_dim=2, dropout=0.0):
        """
        Lightweight MLP for position prediction.

        Args:
            input_dim: Input feature dimension
            hidden: Hidden layer size
            output_dim: Output dimension (2 for x, y position)
            dropout: Dropout probability (0.0 = no dropout, 0.1-0.3 recommended)
        """
        super().__init__()

        layers = [
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
        ]

        if dropout > 0:
            layers.append(nn.Dropout(dropout))

        layers.extend([
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        ])

        if dropout > 0:
            layers.append(nn.Dropout(dropout))

        layers.append(nn.Linear(hidden, output_dim))

        self.net = nn.Sequential(*layers)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights with Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input features [batch_size, input_dim]

        Returns:
            Predicted positions [batch_size, 2]
        """
        return self.net(x)


def create_model(input_dim=32, hidden=64, dropout=0.0):
    """
    Create and return a new model instance.

    Args:
        input_dim: Input feature dimension
        hidden: Hidden layer size
        dropout: Dropout probability (0.0 = no dropout)

    Returns:
        PositionPredictionNet instance
    """
    model = PositionPredictionNet(input_dim=input_dim, hidden=hidden, output_dim=2, dropout=dropout)
    return model


def count_parameters(model):
    """Count trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_model():
    """Test the model architecture."""
    print("Testing PositionPredictionNet")
    print("-" * 50)

    # Create model
    model = create_model(input_dim=32, hidden=64)

    # Print architecture
    print("\nModel Architecture:")
    print(model)

    # Count parameters
    num_params = count_parameters(model)
    print(f"\nTotal trainable parameters: {num_params:,}")

    # Test forward pass
    batch_size = 16
    input_dim = 32
    dummy_input = torch.randn(batch_size, input_dim)

    print(f"\nTest forward pass:")
    print(f"  Input shape: {dummy_input.shape}")

    output = model(dummy_input)
    print(f"  Output shape: {output.shape}")

    # Verify output
    assert output.shape == (batch_size, 2), "Output shape mismatch!"
    print("\n✓ Model test passed!")


if __name__ == "__main__":
    test_model()
