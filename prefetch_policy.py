"""Conservative read-ahead policy for the existing L3 buffer pool."""


class PrefetchPolicy:
    def __init__(self):
        self.read_ms = None
        self.depth = 1
        self._fast_samples = 0

    def observe(self, read_ms: float) -> None:
        sample = max(0.0, float(read_ms))
        self.read_ms = sample if self.read_ms is None else 0.8 * self.read_ms + 0.2 * sample
        # Require several fast reads before disabling read-ahead. Synchronous
        # reads continue to sample latency while disabled.
        if self.read_ms < 0.1:
            self._fast_samples += 1
            if self._fast_samples >= 8:
                self.depth = 0
        else:
            self._fast_samples = 0
            self.depth = 1
