"""
Simulated network layer with latency, jitter, and packet loss.
Wraps server updates to simulate realistic network conditions.
"""

import numpy as np
from collections import deque


class NetworkSimulator:
    def __init__(self, base_latency=50, jitter=20, packet_loss=0.05, tick_rate=60):
        """
        Initialize network simulator.

        Args:
            base_latency: Base latency in milliseconds
            jitter: Latency variation in milliseconds
            packet_loss: Probability of packet loss (0-1)
            tick_rate: Simulation tick rate (Hz)
        """
        self.base_latency = base_latency
        self.jitter = jitter
        self.packet_loss = packet_loss
        self.tick_rate = tick_rate
        self.dt = 1000.0 / tick_rate  # ms per tick

        # Packet queue: (arrival_tick, data)
        self.packet_queue = deque()
        self.current_tick = 0

    def send_packet(self, data, tick):
        """
        Send a packet through the simulated network.

        Args:
            data: Packet data (position, velocity, etc.)
            tick: Current simulation tick
        """
        # Simulate packet loss
        if np.random.random() < self.packet_loss:
            return  # Packet lost

        # Calculate latency in ticks
        latency_ms = self.base_latency + np.random.randn() * self.jitter
        latency_ms = max(0, latency_ms)  # No negative latency
        latency_ticks = int(latency_ms / self.dt)

        # Add to queue with arrival time
        arrival_tick = tick + latency_ticks
        self.packet_queue.append((arrival_tick, data))

    def receive_packets(self, current_tick):
        """
        Receive all packets that have arrived by current_tick.

        Args:
            current_tick: Current simulation tick

        Returns:
            List of received packet data
        """
        self.current_tick = current_tick
        received = []

        # Check queue for arrived packets
        while self.packet_queue and self.packet_queue[0][0] <= current_tick:
            arrival_tick, data = self.packet_queue.popleft()
            received.append(data)

        return received

    def get_latency_stats(self):
        """Get current network statistics."""
        return {
            'base_latency': self.base_latency,
            'jitter': self.jitter,
            'packet_loss': self.packet_loss,
            'queue_size': len(self.packet_queue)
        }


class NetworkConditionPreset:
    """Preset network conditions for testing."""

    @staticmethod
    def good():
        """Good network: 30ms, low jitter, minimal loss."""
        return NetworkSimulator(base_latency=30, jitter=5, packet_loss=0.01)

    @staticmethod
    def average():
        """Average network: 50ms, moderate jitter, some loss."""
        return NetworkSimulator(base_latency=50, jitter=20, packet_loss=0.05)

    @staticmethod
    def poor():
        """Poor network: 100ms, high jitter, significant loss."""
        return NetworkSimulator(base_latency=100, jitter=40, packet_loss=0.10)

    @staticmethod
    def terrible():
        """Terrible network: 200ms, extreme jitter, heavy loss."""
        return NetworkSimulator(base_latency=200, jitter=80, packet_loss=0.20)


def test_network():
    """Test the network simulator."""
    print("Testing Network Simulator")
    print("-" * 50)

    for preset_name in ['good', 'average', 'poor', 'terrible']:
        print(f"\n{preset_name.upper()} network:")
        network = getattr(NetworkConditionPreset, preset_name)()

        # Send 100 packets
        sent = 0
        for tick in range(100):
            network.send_packet({'tick': tick, 'pos': [tick, tick]}, tick)
            sent += 1

        # Receive packets over time
        received = 0
        latencies = []

        for tick in range(200):
            packets = network.receive_packets(tick)
            for packet in packets:
                received += 1
                latency = tick - packet['tick']
                latencies.append(latency)

        print(f"  Sent: {sent}, Received: {received}, Loss: {(1 - received/sent)*100:.1f}%")
        if latencies:
            print(f"  Latency: {np.mean(latencies):.1f} ± {np.std(latencies):.1f} ticks")


if __name__ == "__main__":
    test_network()
