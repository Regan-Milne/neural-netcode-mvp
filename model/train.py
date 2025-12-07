"""
Training script for the position prediction neural network.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import matplotlib.pyplot as plt
from model.model import create_model, count_parameters
from model.dataset import create_dataloaders


class Trainer:
    def __init__(self, model, train_loader, val_loader, device='cpu', lr=0.001):
        """
        Initialize trainer.

        Args:
            model: Neural network model
            train_loader: Training data loader
            val_loader: Validation data loader
            device: Device to train on ('cpu' or 'cuda')
            lr: Learning rate
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        # Loss and optimizer
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=lr)

        # Training history
        self.train_losses = []
        self.val_losses = []

    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for features, targets in self.train_loader:
            features = features.to(self.device)
            targets = targets.to(self.device)

            # Forward pass
            predictions = self.model(features)
            loss = self.criterion(predictions, targets)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        return avg_loss

    def validate(self):
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for features, targets in self.val_loader:
                features = features.to(self.device)
                targets = targets.to(self.device)

                predictions = self.model(features)
                loss = self.criterion(predictions, targets)

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches
        return avg_loss

    def train(self, num_epochs, checkpoint_dir='model/checkpoints'):
        """
        Train the model.

        Args:
            num_epochs: Number of epochs to train
            checkpoint_dir: Directory to save checkpoints
        """
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model parameters: {count_parameters(self.model):,}")

        best_val_loss = float('inf')

        for epoch in range(num_epochs):
            # Train and validate
            train_loss = self.train_epoch()
            val_loss = self.validate()

            # Record history
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            # Print progress
            print(f"Epoch [{epoch+1}/{num_epochs}] "
                  f"Train Loss: {train_loss:.6f} | "
                  f"Val Loss: {val_loss:.6f}")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint_path = Path(checkpoint_dir) / 'best_model.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                }, checkpoint_path)
                print(f"  > Saved best model (val_loss: {val_loss:.6f})")

        print(f"\nTraining complete!")
        print(f"Best validation loss: {best_val_loss:.6f}")

        # Plot training curves
        self.plot_training_curves()

    def plot_training_curves(self):
        """Plot training and validation loss curves."""
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.val_losses, label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss (MSE)')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Save plot
        output_dir = Path('model/checkpoints')
        output_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_dir / 'training_curves.png', dpi=150)
        print(f"Training curves saved to {output_dir / 'training_curves.png'}")

        plt.close()


def main(network_preset='average', num_epochs=50, batch_size=64, lr=0.001, hidden=64):
    """
    Main training function.

    Args:
        network_preset: Network condition preset for data
        num_epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        hidden: Hidden layer size
    """
    print("=" * 60)
    print("TRAINING POSITION PREDICTION NEURAL NETWORK")
    print("=" * 60)

    # Create dataloaders
    train_loader, val_loader, input_dim, output_dim = create_dataloaders(
        network_preset=network_preset,
        batch_size=batch_size
    )

    # Create model
    model = create_model(input_dim=input_dim, hidden=hidden)

    # Determine device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        lr=lr
    )

    # Train
    trainer.train(num_epochs=num_epochs)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train position prediction model')
    parser.add_argument('--network', type=str, default='average',
                        choices=['good', 'average', 'poor'],
                        help='Network condition preset')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--hidden', type=int, default=64,
                        help='Hidden layer size')

    args = parser.parse_args()

    main(
        network_preset=args.network,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden=args.hidden
    )
