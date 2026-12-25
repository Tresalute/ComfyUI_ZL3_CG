"""Opt-in H3 50-block profiles. Other devices stay on the 13.38.6 path."""
from dataclasses import dataclass

GIB = 1 << 30


@dataclass(frozen=True)
class H3Profile:
    capacity: int
    # Additional physical board margin, only for verified Windows growth.
    # None means that CUDA-visible space alone may be used.
    probe_margin_mib: int | None
    between_gib: int
    decode_gib: int
    initial_cap: int = 26
    # None disables post-plan top-up, including when the initial cache is partial.
    max_l2: int | None = None
    ram_floor_gib: int = 8
    ring_slots: int = 2
    resident_lora_mb: int = 512
    mlp_tokens: int = 0

    def matches(self, total):
        return abs(total - self.capacity * GIB) <= GIB

    def idle_target(self, stage):
        return self.between_gib if stage == 1 else self.decode_gib


H3_12 = H3Profile(12, 1024, 9, 20, ring_slots=1, resident_lora_mb=0, mlp_tokens=4096)
H3_16 = H3Profile(16, 2048, 13, 24)
H3_24 = H3Profile(24, 2560, 17, 24, max_l2=27)
PROFILES = (H3_12, H3_16, H3_24)


def profile_for(total_bytes):
    # Reject unknown sizes, including 32 GiB, instead of rounding them down.
    return next((p for p in PROFILES if p.matches(total_bytes)), None)
