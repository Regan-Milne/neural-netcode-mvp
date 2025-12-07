"""
Simulated network layer with latency, jitter, and packet loss.
Wraps server updates to simulate realistic network conditions.
"""

import numpy as np


class NetworkSimulator:
    def __init__(self, base_latency=50, jitter=20, packet_loss=0.05,
                 reorder_probability=0.05, burst_mode=False, tick_rate=60):
        """
        Initialize REALISTIC network simulator with advanced features.

        Args:
            base_latency: Base latency in milliseconds
            jitter: Latency variation in milliseconds
            packet_loss: Probability of packet loss (0-1)
            reorder_probability: Probability of packet reordering (0-1)
            burst_mode: Enable bursty packet arrival patterns
            tick_rate: Simulation tick rate (Hz)
        """
        self.base_latency = base_latency
        self.jitter = jitter
        self.packet_loss = packet_loss
        self.reorder_probability = reorder_probability
        self.burst_mode = burst_mode
        self.tick_rate = tick_rate
        self.dt = 1000.0 / tick_rate  # ms per tick

        # Packet queue: (arrival_tick, send_tick, data)
        self.packet_queue = []
        self.current_tick = 0

        # Burst state
        self.in_burst = False
        self.burst_timer = 0

    def send_packet(self, data, tick):
        """
        Send a packet through the simulated network with REALISTIC conditions.

        Args:
            data: Packet data (position, velocity, etc.)
            tick: Current simulation tick
        """
        # Simulate packet loss
        if np.random.random() < self.packet_loss:
            return  # Packet lost

        # Calculate base latency with jitter
        latency_ms = self.base_latency + np.random.randn() * self.jitter

        # Simulate burst mode (packets get delayed in bursts)
        if self.burst_mode:
            if self.in_burst:
                # During burst: add extra delay
                latency_ms += np.random.uniform(50, 150)
                self.burst_timer -= 1
                if self.burst_timer <= 0:
                    self.in_burst = False
            else:
                # Randomly enter burst mode
                if np.random.random() < 0.05:  # 5% chance per packet
                    self.in_burst = True
                    self.burst_timer = np.random.randint(5, 15)  # Burst lasts 5-15 packets

        latency_ms = max(0, latency_ms)  # No negative latency
        latency_ticks = int(latency_ms / self.dt)

        # Simulate packet reordering
        if np.random.random() < self.reorder_probability:
            # Add extra random delay to cause reordering
            latency_ticks += np.random.randint(1, 5)

        # Add to queue with arrival time
        arrival_tick = tick + latency_ticks
        self.packet_queue.append((arrival_tick, tick, data))

    def receive_packets(self, current_tick):
        """
        Receive all packets that have arrived by current_tick.
        Packets may arrive OUT OF ORDER (realistic!)

        Args:
            current_tick: Current simulation tick

        Returns:
            List of received packet data (potentially out of order!)
        """
        self.current_tick = current_tick
        received = []

        # Find all packets that have arrived
        arrived_packets = []
        remaining_packets = []

        for packet in self.packet_queue:
            arrival_tick, send_tick, data = packet
            if arrival_tick <= current_tick:
                arrived_packets.append(data)
            else:
                remaining_packets.append(packet)

        self.packet_queue = remaining_packets

        # NOTE: Packets are NOT sorted by send time - they arrive in order of arrival_tick
        # This means packets can be out of order if reordering occurred!
        received = arrived_packets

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
    """Preset network conditions for testing with REALISTIC parameters."""

    @staticmethod
    def good():
        """Good network: moderate latency with some jitter and reordering."""
        return NetworkSimulator(
            base_latency=50,
            jitter=15,
            packet_loss=0.01,
            reorder_probability=0.02,
            burst_mode=False
        )

    @staticmethod
    def average():
        """Average network: 120-200ms latency, ±50ms jitter, 1-5% loss, reordering, bursts."""
        return NetworkSimulator(
            base_latency=160,  # Middle of 120-200ms range
            jitter=50,
            packet_loss=0.03,  # 3% loss
            reorder_probability=0.08,  # 8% reordering
            burst_mode=True  # Enable bursty arrivals
        )

    @staticmethod
    def poor():
        """Poor network: HIGH latency, extreme jitter, heavy loss."""
        return NetworkSimulator(
            base_latency=200,
            jitter=80,
            packet_loss=0.12,
            reorder_probability=0.15,
            burst_mode=True
        )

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
