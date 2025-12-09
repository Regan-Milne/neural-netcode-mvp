"""
Live visual demo comparing baseline vs neural network prediction.
Shows real-time visualization of predictions under network latency.
"""

import pygame
import numpy as np
import argparse
from sim.server import ServerSimulation
from sim.network import NetworkConditionPreset
from sim.client_baseline import BaselineClient
from sim.client_nn import NeuralNetClient


class LiveDemo:
    def __init__(self, network_preset='average', window_size=800, model_weights='model/weights.json'):
        """
        Initialize live demo.

        Args:
            network_preset: Network condition preset name
            window_size: Window size in pixels
            model_weights: Path to model weights file
        """
        pygame.init()

        self.window_size = window_size
        self.screen = pygame.display.set_mode((window_size, window_size))
        pygame.display.set_caption('Neural Netcode Live Demo - Press 1/2/3 for network presets, Q to quit')

        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)

        # Simulation parameters
        self.tick_rate = 60
        self.dt = 1.0 / self.tick_rate
        self.prediction_offset_ms = 125
        self.prediction_offset_ticks = int((self.prediction_offset_ms / 1000.0) * self.tick_rate)

        # Initialize components
        self.network_preset = network_preset
        self.server = ServerSimulation(tick_rate=self.tick_rate, duration=3600)  # 1 hour
        self.setup_network(network_preset)

        self.baseline_client = BaselineClient(tick_rate=self.tick_rate)
        self.nn_client = NeuralNetClient(model_weights_path=model_weights, tick_rate=self.tick_rate)

        # Simulation state
        self.tick = 0
        self.running = True

        # Visual state
        self.world_scale = window_size / 12.0  # World units to pixels
        self.world_offset = window_size / 2

        # Colors
        self.color_truth = (0, 255, 0)      # Green
        self.color_baseline = (0, 100, 255)  # Blue
        self.color_nn = (255, 50, 50)        # Red
        self.color_bg = (20, 20, 30)
        self.color_text = (200, 200, 200)
        self.color_grid = (40, 40, 50)

        # Metrics tracking
        self.baseline_errors = []
        self.nn_errors = []
        self.max_history = 300  # Keep more history for better rolling stats

        # Rolling window for real-time stats
        self.rolling_window = 60  # Last 1 second at 60Hz

    def setup_network(self, preset_name):
        """Setup network simulator with given preset."""
        self.network_preset = preset_name
        if preset_name == 'good':
            self.network = NetworkConditionPreset.good()
        elif preset_name == 'poor':
            self.network = NetworkConditionPreset.poor()
        else:  # average
            self.network = NetworkConditionPreset.average()

        print(f"Network preset: {preset_name}")
        stats = self.network.get_latency_stats()
        print(f"  Base latency: {stats['base_latency']}ms")
        print(f"  Jitter: {stats['jitter']}ms")
        print(f"  Packet loss: {stats['packet_loss']*100:.1f}%")

    def world_to_screen(self, pos, camera_pos):
        """Convert world position to screen coordinates, relative to camera."""
        # Camera follows the truth position
        relative_x = pos[0] - camera_pos[0]
        relative_y = pos[1] - camera_pos[1]

        x = int(relative_x * self.world_scale + self.world_offset)
        y = int(relative_y * self.world_scale + self.world_offset)
        return (x, y)

    def draw_grid(self, camera_pos):
        """Draw background grid that moves with camera to show world motion."""
        grid_spacing = 1.0  # World units
        grid_pixels = int(grid_spacing * self.world_scale)

        # Calculate grid offset based on camera position
        camera_x_offset = int((camera_pos[0] % grid_spacing) * self.world_scale)
        camera_y_offset = int((camera_pos[1] % grid_spacing) * self.world_scale)

        # Draw vertical lines
        for i in range(-7, 8):
            x = self.world_offset + i * grid_pixels - camera_x_offset
            if 0 <= x <= self.window_size:
                pygame.draw.line(self.screen, self.color_grid,
                               (x, 0), (x, self.window_size), 1)

        # Draw horizontal lines
        for i in range(-7, 8):
            y = self.world_offset + i * grid_pixels - camera_y_offset
            if 0 <= y <= self.window_size:
                pygame.draw.line(self.screen, self.color_grid,
                               (0, y), (self.window_size, y), 1)

        # Draw center cross (always at screen center)
        pygame.draw.line(self.screen, (60, 60, 70),
                        (self.world_offset, 0),
                        (self.world_offset, self.window_size), 2)
        pygame.draw.line(self.screen, (60, 60, 70),
                        (0, self.world_offset),
                        (self.window_size, self.world_offset), 2)

    def draw_text_line(self, text, y_offset, color=None):
        """Draw a line of text at given y offset."""
        if color is None:
            color = self.color_text
        surface = self.font.render(text, True, color)
        self.screen.blit(surface, (10, 10 + y_offset * 25))

    def draw_ui(self):
        """Draw UI overlay with statistics."""
        # Network info
        self.draw_text_line(f"Network: {self.network_preset.upper()}", 0)
        self.draw_text_line(f"Tick: {self.tick} ({self.tick/self.tick_rate:.1f}s)", 1)

        # Legend
        self.draw_text_line("GREEN = Truth", 3, self.color_truth)
        self.draw_text_line("BLUE = Baseline", 4, self.color_baseline)
        self.draw_text_line("RED = Neural Net", 5, self.color_nn)

        # Cumulative error stats
        if len(self.baseline_errors) > 10:
            baseline_all = np.array(self.baseline_errors)
            nn_all = np.array(self.nn_errors)

            # Mean errors (cumulative)
            baseline_mean = baseline_all.mean()
            nn_mean = nn_all.mean()

            # P95 errors (cumulative)
            baseline_p95 = np.percentile(baseline_all, 95)
            nn_p95 = np.percentile(nn_all, 95)

            # Max errors (cumulative)
            baseline_max = baseline_all.max()
            nn_max = nn_all.max()

            # Display with color coding (green if NN better, red if worse)
            self.draw_text_line("=== CUMULATIVE STATS ===", 7, (180, 180, 180))

            self.draw_text_line(f"Baseline Mean: {baseline_mean:.3f}", 8, self.color_baseline)
            nn_mean_color = (100, 255, 100) if nn_mean < baseline_mean else self.color_nn
            self.draw_text_line(f"NN Mean:       {nn_mean:.3f}", 9, nn_mean_color)

            self.draw_text_line(f"Baseline P95:  {baseline_p95:.3f}", 11, self.color_baseline)
            nn_p95_color = (100, 255, 100) if nn_p95 < baseline_p95 else self.color_nn
            self.draw_text_line(f"NN P95:        {nn_p95:.3f}", 12, nn_p95_color)

            self.draw_text_line(f"Baseline Max:  {baseline_max:.3f}", 14, self.color_baseline)
            nn_max_color = (100, 255, 100) if nn_max < baseline_max else self.color_nn
            self.draw_text_line(f"NN Max:        {nn_max:.3f}", 15, nn_max_color)

        # Controls
        self.draw_text_line("Keys: 1=Good 2=Average 3=Poor Q=Quit", 17, (150, 150, 150))

    def update_simulation(self):
        """Update server and network simulation."""
        # Generate server update
        input_vec = self.server.generate_input(self.tick)
        self.server.update_physics(input_vec)

        # Send through network
        self.network.send_packet({
            'tick': self.tick,
            'position': self.server.position.copy(),
            'velocity': self.server.velocity.copy()
        }, self.tick)

        # Receive packets on client side
        packets = self.network.receive_packets(self.tick)
        for packet in packets:
            self.baseline_client.receive_update(
                packet['tick'], packet['position'], packet['velocity']
            )
            self.nn_client.receive_update(
                packet['tick'], packet['position'], packet['velocity']
            )

    def get_predictions(self):
        """Get current predictions from both clients."""
        if self.tick < self.prediction_offset_ticks:
            return None, None, None

        # Target tick for prediction (125ms ahead)
        target_tick = self.tick + self.prediction_offset_ticks

        # Get ground truth
        truth_pos = self.server.position.copy()

        # Get baseline prediction
        baseline_pos = self.baseline_client.predict_position(target_tick)

        # Get NN prediction
        nn_pos = self.nn_client.predict_position(target_tick)

        return truth_pos, baseline_pos, nn_pos

    def calculate_errors(self, truth, baseline, nn):
        """Calculate and track prediction errors."""
        if truth is None or baseline is None or nn is None:
            return

        baseline_error = np.linalg.norm(baseline - truth)
        nn_error = np.linalg.norm(nn - truth)

        self.baseline_errors.append(baseline_error)
        self.nn_errors.append(nn_error)

        # Keep only recent history
        if len(self.baseline_errors) > self.max_history:
            self.baseline_errors = self.baseline_errors[-self.max_history:]
            self.nn_errors = self.nn_errors[-self.max_history:]

    def draw_predictions(self, truth, baseline, nn):
        """Draw prediction markers on screen."""
        if truth is None:
            return

        # Camera follows the ground truth
        camera_pos = truth

        # Draw truth (always centered since camera follows it)
        truth_screen = self.world_to_screen(truth, camera_pos)
        pygame.draw.circle(self.screen, self.color_truth, truth_screen, 8)
        pygame.draw.circle(self.screen, (255, 255, 255), truth_screen, 8, 2)

        if baseline is not None:
            # Draw baseline
            baseline_screen = self.world_to_screen(baseline, camera_pos)
            pygame.draw.circle(self.screen, self.color_baseline, baseline_screen, 6)

            # Draw error line
            pygame.draw.line(self.screen, (100, 100, 150),
                           truth_screen, baseline_screen, 1)

        if nn is not None:
            # Draw NN
            nn_screen = self.world_to_screen(nn, camera_pos)
            pygame.draw.circle(self.screen, self.color_nn, nn_screen, 6)

            # Draw error line
            pygame.draw.line(self.screen, (150, 100, 100),
                           truth_screen, nn_screen, 1)

    def handle_events(self):
        """Handle pygame events."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    self.running = False
                elif event.key == pygame.K_1:
                    self.setup_network('good')
                elif event.key == pygame.K_2:
                    self.setup_network('average')
                elif event.key == pygame.K_3:
                    self.setup_network('poor')

    def run(self):
        """Main loop."""
        print("\n" + "=" * 60)
        print("NEURAL NETCODE LIVE DEMO")
        print("=" * 60)
        print("\nControls:")
        print("  1 = Good network (50ms latency)")
        print("  2 = Average network (160ms latency, jitter, loss)")
        print("  3 = Poor network (250ms latency, heavy loss)")
        print("  Q = Quit")
        print("\nColors:")
        print("  GREEN = Server truth position")
        print("  BLUE = Baseline prediction (constant-velocity)")
        print("  RED = Neural network prediction")
        print("=" * 60)

        while self.running:
            self.handle_events()

            # Update simulation
            self.update_simulation()

            # Get predictions
            truth, baseline, nn = self.get_predictions()

            # Calculate errors
            self.calculate_errors(truth, baseline, nn)

            # Draw
            self.screen.fill(self.color_bg)
            if truth is not None:
                self.draw_grid(truth)  # Pass camera position (truth)
            else:
                self.draw_grid(np.array([0.0, 0.0]))  # Default position
            self.draw_predictions(truth, baseline, nn)
            self.draw_ui()

            pygame.display.flip()

            # Advance tick
            self.tick += 1

            # Run at target framerate
            self.clock.tick(self.tick_rate)

        pygame.quit()

        # Print final statistics
        if len(self.baseline_errors) > 0:
            print("\n" + "=" * 60)
            print("SESSION STATISTICS")
            print("=" * 60)
            baseline_arr = np.array(self.baseline_errors)
            nn_arr = np.array(self.nn_errors)

            print(f"\nBaseline (Constant-Velocity):")
            print(f"  Mean error: {baseline_arr.mean():.4f}")
            print(f"  P95 error:  {np.percentile(baseline_arr, 95):.4f}")
            print(f"  Max error:  {baseline_arr.max():.4f}")

            print(f"\nNeural Network:")
            print(f"  Mean error: {nn_arr.mean():.4f}")
            print(f"  P95 error:  {np.percentile(nn_arr, 95):.4f}")
            print(f"  Max error:  {nn_arr.max():.4f}")

            p95_improvement = ((np.percentile(baseline_arr, 95) - np.percentile(nn_arr, 95)) /
                             np.percentile(baseline_arr, 95)) * 100
            max_improvement = ((baseline_arr.max() - nn_arr.max()) / baseline_arr.max()) * 100

            print(f"\nImprovement:")
            print(f"  P95: {p95_improvement:+.1f}%")
            print(f"  Max: {max_improvement:+.1f}%")
            print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Live visual demo of neural netcode')
    parser.add_argument('--network-preset', type=str, default='average',
                       choices=['good', 'average', 'poor'],
                       help='Network condition preset')
    parser.add_argument('--window-size', type=int, default=800,
                       help='Window size in pixels')
    parser.add_argument('--model-weights', type=str, default='model/weights.json',
                       help='Path to model weights file (e.g., model/weights_poor.json)')

    args = parser.parse_args()

    demo = LiveDemo(
        network_preset=args.network_preset,
        window_size=args.window_size,
        model_weights=args.model_weights
    )
    demo.run()


if __name__ == "__main__":
    main()
