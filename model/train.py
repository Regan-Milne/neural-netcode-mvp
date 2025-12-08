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
    def __init__(self, model, train_loader, val_loader, device='cpu', lr=0.001,
                 use_jerk_reg=False, lambda_jerk=0.01, use_heavy_tail_loss=False,
                 p95_tau=1.0, p95_alpha=4.0):
        """
        Initialize trainer with optional jerk regularization and heavy-tail loss.

        Args:
            model: Neural network model
            train_loader: Training data loader
            val_loader: Validation data loader
            device: Device to train on ('cpu' or 'cuda')
            lr: Learning rate
            use_jerk_reg: Enable jerk (smoothness) regularization
            lambda_jerk: Weight for jerk regularization term
            use_heavy_tail_loss: Enable heavy-tail loss to penalize large errors
            p95_tau: Error threshold for heavy-tail loss (default: 1.0)
            p95_alpha: Penalty multiplier for errors above tau (default: 4.0)
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.use_jerk_reg = use_jerk_reg
        self.lambda_jerk = lambda_jerk
        self.use_heavy_tail_loss = use_heavy_tail_loss
        self.p95_tau = p95_tau
        self.p95_alpha = p95_alpha

        # Loss and optimizer
        self.criterion = nn.MSELoss(reduction='none')  # Per-sample loss for heavy-tail
        self.optimizer = optim.Adam(model.parameters(), lr=lr)

        # Training history
        self.train_losses = []
        self.val_losses = []

        if use_jerk_reg:
            print(f"Jerk regularization ENABLED (lambda={lambda_jerk})")
        else:
            print("Jerk regularization DISABLED")

        if use_heavy_tail_loss:
            print(f"Heavy-tail loss ENABLED (tau={p95_tau}, alpha={p95_alpha})")
        else:
            print("Heavy-tail loss DISABLED")

    def compute_jerk_loss(self, predictions):
        """
        Compute jerk (smoothness) regularization loss.

        Jerk measures the rate of change of acceleration, penalizing
        sudden changes in prediction trajectory.

        Args:
            predictions: Predicted positions [batch_size, 2]

        Returns:
            Jerk loss (scalar)
        """
        if predictions.shape[0] < 3:
            return torch.tensor(0.0, device=self.device)

        # Compute discrete velocities: v[t] = y[t] - y[t-1]
        velocities = predictions[1:] - predictions[:-1]

        if velocities.shape[0] < 2:
            return torch.tensor(0.0, device=self.device)

        # Compute jerk: j[t] = v[t] - v[t-1]
        jerk = velocities[1:] - velocities[:-1]

        # Return mean squared jerk
        jerk_loss = torch.mean(jerk ** 2)
        return jerk_loss

    def compute_heavy_tail_loss(self, predictions, targets):
        """
        Compute heavy-tail loss that heavily penalizes large errors.

        For each sample, computes error magnitude e = ||pred - target||.
        If e < tau: normal MSE loss (e^2)
        If e >= tau: heavy penalty (alpha * e^2)

        Args:
            predictions: Predicted positions [batch_size, 2]
            targets: Target positions [batch_size, 2]

        Returns:
            Mean loss across batch
        """
        # Compute per-sample MSE: [batch_size]
        per_sample_mse = torch.mean((predictions - targets) ** 2, dim=1)

        # Compute error magnitude (RMSE per sample): [batch_size]
        error_magnitude = torch.sqrt(per_sample_mse)

        # Apply heavy-tail weighting
        weights = torch.where(
            error_magnitude < self.p95_tau,
            torch.ones_like(error_magnitude),  # Normal weight for small errors
            torch.full_like(error_magnitude, self.p95_alpha)  # Heavy penalty for large errors
        )

        # Weighted loss
        weighted_loss = weights * per_sample_mse

        return torch.mean(weighted_loss)

    def train_epoch(self):
        """Train for one epoch with optional jerk regularization and heavy-tail loss."""
        self.model.train()
        total_loss = 0.0
        total_position_loss = 0.0
        total_jerk_loss = 0.0
        num_batches = 0

        for features, targets in self.train_loader:
            features = features.to(self.device)
            targets = targets.to(self.device)

            # Forward pass
            predictions = self.model(features)

            # Position loss
            if self.use_heavy_tail_loss:
                position_loss = self.compute_heavy_tail_loss(predictions, targets)
            else:
                # Standard MSE (mean over all elements)
                position_loss = torch.mean(self.criterion(predictions, targets))

            # Combined loss
            loss = position_loss

            # Add jerk regularization if enabled
            if self.use_jerk_reg:
                jerk_loss = self.compute_jerk_loss(predictions)
                loss = loss + self.lambda_jerk * jerk_loss
                total_jerk_loss += jerk_loss.item()

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            total_position_loss += position_loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches

        # Print breakdown if using jerk reg
        if self.use_jerk_reg and num_batches > 0:
            avg_pos = total_position_loss / num_batches
            avg_jerk = total_jerk_loss / num_batches
            # We'll print this in the training loop
            self.last_pos_loss = avg_pos
            self.last_jerk_loss = avg_jerk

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

                # Use same loss as training
                if self.use_heavy_tail_loss:
                    loss = self.compute_heavy_tail_loss(predictions, targets)
                else:
                    loss = torch.mean(self.criterion(predictions, targets))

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
            if self.use_jerk_reg and hasattr(self, 'last_pos_loss'):
                print(f"Epoch [{epoch+1}/{num_epochs}] "
                      f"Train Loss: {train_loss:.6f} "
                      f"(pos: {self.last_pos_loss:.6f}, jerk: {self.last_jerk_loss:.6f}) | "
                      f"Val Loss: {val_loss:.6f}")
            else:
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


def main(network_preset='average', num_epochs=50, batch_size=64, lr=0.001, hidden=64,
         use_jerk_reg=False, lambda_jerk=0.01, dropout=0.0, use_heavy_tail_loss=False,
         p95_tau=1.0, p95_alpha=4.0):
    """
    Main training function.

    Args:
        network_preset: Network condition preset for data
        num_epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        hidden: Hidden layer size
        use_jerk_reg: Enable jerk (smoothness) regularization
        lambda_jerk: Weight for jerk regularization term
        dropout: Dropout probability (0.0 = no dropout, 0.1-0.3 recommended)
        use_heavy_tail_loss: Enable heavy-tail loss for catastrophic error reduction
        p95_tau: Error threshold for heavy-tail loss
        p95_alpha: Penalty multiplier for large errors
    """
    print("=" * 60)
    print("TRAINING POSITION PREDICTION NEURAL NETWORK")
    print("=" * 60)

    # Create dataloaders
    train_loader, val_loader, input_dim, _ = create_dataloaders(
        network_preset=network_preset,
        batch_size=batch_size
    )

    # Create model
    model = create_model(input_dim=input_dim, hidden=hidden, dropout=dropout)

    if dropout > 0:
        print(f"Using dropout regularization: {dropout}")

    # Determine device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        lr=lr,
        use_jerk_reg=use_jerk_reg,
        lambda_jerk=lambda_jerk,
        use_heavy_tail_loss=use_heavy_tail_loss,
        p95_tau=p95_tau,
        p95_alpha=p95_alpha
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
    parser.add_argument('--use-jerk-reg', action='store_true',
                        help='Enable jerk (smoothness) regularization')
    parser.add_argument('--lambda-jerk', type=float, default=0.01,
                        help='Weight for jerk regularization term (default: 0.01)')
    parser.add_argument('--dropout', type=float, default=0.0,
                        help='Dropout probability for regularization (0.0-0.5, default: 0.0)')
    parser.add_argument('--use-heavy-tail-loss', action='store_true',
                        help='Enable heavy-tail loss to reduce catastrophic errors')
    parser.add_argument('--p95-tau', type=float, default=1.0,
                        help='Error threshold for heavy-tail loss (default: 1.0)')
    parser.add_argument('--p95-alpha', type=float, default=4.0,
                        help='Penalty multiplier for large errors (default: 4.0)')

    args = parser.parse_args()

    main(
        network_preset=args.network,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden=args.hidden,
        use_jerk_reg=args.use_jerk_reg,
        lambda_jerk=args.lambda_jerk,
        dropout=args.dropout,
        use_heavy_tail_loss=args.use_heavy_tail_loss,
        p95_tau=args.p95_tau,
        p95_alpha=args.p95_alpha
    )
