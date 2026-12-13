import math
import time
import statistics

from collections import deque
from dynamic_capacity import DynamicCapacity


class DynamicBuffer:

    def __init__(self):

        self.resource = DynamicCapacity()

        self.queue = deque()
        self.intervals = deque(maxlen=30)

        self.target = 2
        self.min_target = 1
        self.k = 2.0

        self.kp = 0.1
        self.min_rate = 0.8
        self.max_rate = 1.2

        self.mean_interval = 0.58651
        self.jitter = 0.19303

        self.last_arrival = None
        self.last_sequence = -1

        self.playing = False
        self.stable_frames = 0

        self.received = 0
        self.played = 0
        self.underflows = 0
        self.dropped = 0
        self.rejected = 0

        self.queued_bytes = 0
        self.total_wait = 0.0

    def refresh_capacity(self):

        self.resource.update(
            occupancy=len(self.queue),
            queued_bytes=self.queued_bytes
        )

        budget = (
            self.resource.available_memory
            + self.queued_bytes
        ) * self.resource.memory_fraction

        while self.queue and self.queued_bytes > budget:

            _, _, _, size = self.queue.popleft()

            self.queued_bytes -= size
            self.dropped += 1

        capacity = self.resource.update(
            occupancy=len(self.queue),
            queued_bytes=self.queued_bytes
        )

        self.target = max(
            1, min(self.target, capacity)
        )

        return capacity

    def adapt_target(self):

        candidate = math.ceil(
            1 + self.k * self.jitter /
            max(self.mean_interval, 0.001)
        )

        candidate = max(
            self.min_target,
            min(self.resource.capacity, candidate)
        )

        if candidate > self.target:

            self.target = candidate
            self.stable_frames = 0

        elif candidate < self.target:

            self.stable_frames += 1

            if self.stable_frames >= 10:

                self.target -= 1
                self.stable_frames = 0

        else:

            self.stable_frames = 0

    def push(self, sequence, frame,
             message_size, now=None):

        now = time.monotonic() if now is None else now

        self.received += 1

        if sequence <= self.last_sequence or message_size <= 0:

            self.rejected += 1
            return False

        self.last_sequence = sequence

        if self.last_arrival is not None:

            interval = now - self.last_arrival

            if interval > 0:
                self.intervals.append(interval)

        self.last_arrival = now

        self.resource.observe(message_size)

        capacity = self.refresh_capacity()

        if len(self.intervals) >= 5:

            self.mean_interval = statistics.mean(
                self.intervals
            )

            self.jitter = statistics.pstdev(
                self.intervals
            )

            self.adapt_target()

        estimated_size = math.ceil(
            message_size *
            self.resource.overhead_factor
        )

        budget = (
            self.resource.available_memory
            + self.queued_bytes
        ) * self.resource.memory_fraction

        if estimated_size > budget or capacity == 0:

            self.dropped += 1
            return False

        while self.queue and (
            len(self.queue) >= capacity or
            self.queued_bytes + estimated_size > budget
        ):

            _, _, _, size = self.queue.popleft()

            self.queued_bytes -= size
            self.dropped += 1

        self.queue.append(
            (sequence, frame, now, estimated_size)
        )

        self.queued_bytes += estimated_size

        return True

    def pop(self, now=None):

        now = time.monotonic() if now is None else now

        self.refresh_capacity()

        if not self.playing:

            if len(self.queue) < self.target:
                return None

            self.playing = True

        if not self.queue:

            self.underflows += 1
            self.playing = False
            self.stable_frames = 0

            self.target = max(
                1,
                min(
                    self.resource.capacity,
                    self.target + 1
                )
            )

            return None

        sequence, frame, arrival, size = (
            self.queue.popleft()
        )

        self.queued_bytes -= size
        self.played += 1
        self.total_wait += now - arrival

        return sequence, frame, arrival

    def playback_rate(self):
        occupancy = len(self.queue)
        error = occupancy - self.target

        rate = 1.0 + self.kp * error

        return max(
            self.min_rate,
            min(self.max_rate, rate)
        )

    def playback_interval(self):
        rate = self.playback_rate()

        return max(
            self.mean_interval / rate,
            0.01
        )

    def status(self):

        return {
            "received": self.received,
            "played": self.played,
            "occupancy": len(self.queue),
            "target": self.target,
            "capacity": self.resource.capacity,
            "mean_ms": round(
                self.mean_interval * 1000, 2
            ),
            "jitter_ms": round(
                self.jitter * 1000, 2
            ),
            "estimated_queue_bytes": self.queued_bytes,
            "underflows": self.underflows,
            "dropped": self.dropped,
            "rejected": self.rejected,
            "average_wait_ms": round(
                self.total_wait / max(self.played, 1)
                * 1000, 2
            ),
            "playing": self.playing,
            "playback_rate": round(
                self.playback_rate(), 4
            ),
            "adaptive_interval_ms": round(
                self.playback_interval() * 1000, 2
            )
        }


if __name__ == "__main__":

    buffer = DynamicBuffer()

    print("INITIAL:", buffer.status())

    buffer.push(1, "Frame 1", 16920, now=0.0)
    buffer.push(2, "Frame 2", 18040, now=0.58651)

    print("BUFFERED:", buffer.status())

    print("PLAY:", buffer.pop(now=0.58651))
    print("PLAY:", buffer.pop(now=1.17302))
    print("PLAY:", buffer.pop(now=1.75953))

    print("FINAL:", buffer.status())
