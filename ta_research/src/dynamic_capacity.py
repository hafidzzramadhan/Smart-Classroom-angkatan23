import math
from collections import deque


class DynamicCapacity:

    def __init__(self):
        self.memory_fraction = 0.05
        self.overhead_factor = 3.0

        self.initial_message_size = 16920
        self.message_sizes = deque(maxlen=30)

        self.capacity = 0
        self.available_memory = 0
        self.estimated_message_size = 16920

        self.update()

    def get_available_memory(self):
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024

        raise RuntimeError("MemAvailable not found")

    def observe(self, message_size):
        if message_size > 0:
            self.message_sizes.append(message_size)

    def update(self, occupancy=0, queued_bytes=0):

        self.available_memory = self.get_available_memory()

        if self.message_sizes:
            self.estimated_message_size = max(
                self.message_sizes
            )

        memory_budget = (
            self.available_memory + queued_bytes
        ) * self.memory_fraction

        estimated_frame_memory = (
            self.estimated_message_size *
            self.overhead_factor
        )

        remaining = max(
            0, memory_budget - queued_bytes
        )

        additional_frames = math.floor(
            remaining / estimated_frame_memory
        )

        self.capacity = occupancy + additional_frames

        return self.capacity

    def status(self):
        return {
            "available_memory_mib": round(
                self.available_memory / 1024**2, 2
            ),
            "estimated_message_bytes":
                self.estimated_message_size,
            "memory_fraction":
                self.memory_fraction,
            "overhead_factor":
                self.overhead_factor,
            "capacity_frames":
                self.capacity
        }


if __name__ == "__main__":

    capacity = DynamicCapacity()

    print("INITIAL:", capacity.status())

    for size in [15320, 16920, 18040]:
        capacity.observe(size)

    capacity.update()

    print("UPDATED:", capacity.status())
