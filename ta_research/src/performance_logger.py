import csv
import time
import psutil

from pathlib import Path
from datetime import datetime


class PerformanceLogger:

    FIELDS = [
        'timestamp',
        'monotonic_ns',
        'event',
        'sequence',
        'arrival_ns',
        'playback_ns',
        'waiting_ms',
        'interarrival_ms',
        'playback_interval_ms',
        'occupancy',
        'target',
        'capacity',
        'mean_ms',
        'jitter_ms',
        'received',
        'played',
        'underflows',
        'dropped',
        'rejected',
        'queue_bytes',
        'system_cpu_percent',
        'process_cpu_percent',
        'system_ram_used_mib',
        'system_ram_available_mib',
        'process_ram_mib'
    ]

    def __init__(self, mode='dynamic_v03'):

        directory = Path(__file__).resolve().parent.parent / 'results'
        directory.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

        self.path = directory / f'{stamp}_{mode}.csv'

        self.file = open(
            self.path, 'x', newline='', encoding='utf-8'
        )

        self.writer = csv.DictWriter(
            self.file, fieldnames=self.FIELDS
        )

        self.writer.writeheader()

        self.process = psutil.Process()

        psutil.cpu_percent(interval=None)
        self.process.cpu_percent(interval=None)

        self.resources = {}

        self.sample_resources()

        print(f'LOGGER READY: {self.path}', flush=True)

    def sample_resources(self):

        memory = psutil.virtual_memory()

        self.resources = {
            'system_cpu_percent':
                psutil.cpu_percent(interval=None),

            'process_cpu_percent':
                self.process.cpu_percent(interval=None),

            'system_ram_used_mib':
                round(memory.used / 1024**2, 2),

            'system_ram_available_mib':
                round(memory.available / 1024**2, 2),

            'process_ram_mib':
                round(self.process.memory_info().rss / 1024**2, 2)
        }

    def log(self, event, sequence=None, status=None, **data):

        status = status or {}

        row = {
            'timestamp': datetime.now().astimezone().isoformat(),
            'monotonic_ns': time.monotonic_ns(),
            'event': event,
            'sequence': sequence,
            'occupancy': status.get('occupancy'),
            'target': status.get('target'),
            'capacity': status.get('capacity'),
            'mean_ms': status.get('mean_ms'),
            'jitter_ms': status.get('jitter_ms'),
            'received': status.get('received'),
            'played': status.get('played'),
            'underflows': status.get('underflows'),
            'dropped': status.get('dropped'),
            'rejected': status.get('rejected'),
            'queue_bytes': status.get('estimated_queue_bytes')
        }

        row.update(self.resources)
        row.update(data)

        self.writer.writerow(row)

    def flush(self):

        self.file.flush()

    def close(self):

        if not self.file.closed:
            self.file.flush()
            self.file.close()

        print(f'CSV SAVED: {self.path}', flush=True)
