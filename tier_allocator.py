"""Unified runtime tier allocator for ComfyUI-Z-L3.

One place decides, at run time and from the CURRENT machine state, how many
transformer blocks live in each tier:

  L1 VRAM   - GPU-resident blocks (fastest, no DMA per step)
  L2 RAM    - pinned/pageable host cache for the streamed blocks
  L3 disk   - on-demand reads from the reusable .bin cache

Invariant: ``l1 + l2 + l3 == n_layers`` -- every block lives in exactly one tier.

Everything is derived from measured free VRAM / free RAM plus the discovered
model geometry (``n_layers``, ``slab_bytes``). Nothing is tied to a specific
model: 21 GB int8, 36 GB BF16 or any future model all use the same formula.

This is a pure function module (no CUDA / torch import), so the allocation
logic is fully unit-testable on any machine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

GB = 1024 ** 3


def reusable_ram_bytes(available_bytes: int, cached_slabs: int, slab_bytes: int) -> int:
    """Include this store's existing L2 slabs when budgeting its next plan."""
    return max(0, int(available_bytes)) + max(0, int(cached_slabs)) * max(0, int(slab_bytes))


@dataclass
class TierPlan:
    """Result of one run-time three-tier allocation decision."""

    n_layers: int
    slab_bytes: int
    l1_resident: int
    l2_cached: int
    l3_spill: int
    vram_free_gb: float = 0.0
    ram_free_gb: float = 0.0
    headroom_gb: float = 0.0
    safety_gb: float = 0.0
    notes: list = field(default_factory=list)

    @property
    def total(self) -> int:
        return self.l1_resident + self.l2_cached + self.l3_spill

    def l1_gb(self) -> float:
        return self.l1_resident * self.slab_bytes / GB

    def l2_gb(self) -> float:
        return self.l2_cached * self.slab_bytes / GB

    def l3_gb(self) -> float:
        return self.l3_spill * self.slab_bytes / GB

    def describe(self) -> str:
        return (
            f"L1 VRAM {self.l1_resident}/{self.n_layers} ({self.l1_gb():.2f} GB) | "
            f"L2 RAM {self.l2_cached}/{self.n_layers} ({self.l2_gb():.2f} GB) | "
            f"L3 disk {self.l3_spill}/{self.n_layers} ({self.l3_gb():.2f} GB)"
        )

    def as_dict(self) -> dict:
        return {
            "n_layers": self.n_layers,
            "l1_resident": self.l1_resident,
            "l2_cached": self.l2_cached,
            "l3_spill": self.l3_spill,
            "vram_free_gb": self.vram_free_gb,
            "ram_free_gb": self.ram_free_gb,
            "headroom_gb": self.headroom_gb,
            "safety_gb": self.safety_gb,
        }


def plan_tiers(
    n_layers: int,
    slab_bytes: int,
    *,
    vram_free_bytes: int,
    ram_free_bytes: int,
    vram_headroom_bytes: int,
    vram_safety_bytes: int = 0,
    ram_budget_bytes: Optional[int] = None,
    ram_reserve_frac: float = 0.35,
    ring_slabs: int = 2,
    l1_slabs_max: int = 0,
    ram_reserve_bytes: Optional[int] = None,
    vram_costs: Optional[list[int]] = None,
) -> TierPlan:
    """Decide L1/L2/L3 block counts from the machine state right now.

    Args:
        n_layers: total number of homogeneous transformer blocks.
        slab_bytes: byte size of one packed block slab.
        vram_free_bytes: currently usable VRAM (caller should include PyTorch's
            reclaimable cached reserve, matching ``ensure_gpu_ready``'s口径).
        ram_free_bytes: currently available host RAM (psutil available).
        vram_headroom_bytes: VRAM that must stay free for activations / attention
            / VAE (from ``_auto_plan_vram``, i.e. includes other loaded models).
        vram_safety_bytes: EXTRA VRAM kept free for preview VAEs and transient
            mallocs from third-party callbacks (the cause of the KJ preview OOM).
        ram_budget_bytes: explicit L2 RAM budget; None = auto from free RAM.
        ram_reserve_frac: fraction of free RAM left to OS / text encoder / VAE
            when the L2 budget is automatic.
        ring_slabs: GPU slots reserved for the ping-pong DMA ring.
        l1_slabs_max: optional L1 block ceiling; 0 means automatic.
        ram_reserve_bytes: optional fixed RAM reserve for automatic L2 budgeting.

    Returns:
        TierPlan with ``l1 + l2 + l3 == n_layers`` always.
    """
    n = max(0, int(n_layers))
    s = max(1, int(slab_bytes))
    ring_bytes = max(0, int(ring_slabs)) * s
    headroom = max(0, int(vram_headroom_bytes))
    safety = max(0, int(vram_safety_bytes))
    notes: list[str] = []

    # --- L1: blocks that fit in spare VRAM above headroom + safety + ring ----
    reserved_vram = headroom + safety + ring_bytes
    spare_vram = max(0, int(vram_free_bytes) - reserved_vram)
    l1 = min(n, spare_vram // s)
    l1 = max(0, l1)
    if int(l1_slabs_max) > 0:
        l1 = min(l1, int(l1_slabs_max))
    if vram_costs is not None:
        if len(vram_costs) != n + 1 or any(int(c) < 0 for c in vram_costs):
            raise ValueError("vram_costs must contain nonnegative total GPU bytes for every L1 count")
        upper = min(n, int(l1_slabs_max)) if int(l1_slabs_max) > 0 else n
        available = int(vram_free_bytes) - headroom - safety
        l1 = max((i for i in range(upper + 1) if int(vram_costs[i]) <= available), default=0)
        notes.append("L1 uses measured-layout compressed residency and operator workspace costs")
    if safety and l1 and spare_vram - l1 * s < s:
        notes.append("L1 trimmed: safety margin kept free for preview/transient mallocs")

    # --- L2: of the remaining streamed blocks, how many fit in host RAM ------
    remaining = n - l1
    if ram_budget_bytes is not None:
        ram_budget = max(0, int(ram_budget_bytes))
    elif ram_reserve_bytes is not None:
        ram_budget = max(0, int(ram_free_bytes) - max(0, int(ram_reserve_bytes)))
    else:
        frac = min(0.9, max(0.0, float(ram_reserve_frac)))
        ram_budget = max(0, int(int(ram_free_bytes) * (1.0 - frac)))
    l2 = min(remaining, ram_budget // s)
    l2 = max(0, l2)

    # --- L3: whatever is left streams from the disk cache -------------------
    l3 = remaining - l2

    plan = TierPlan(
        n_layers=n,
        slab_bytes=s,
        l1_resident=l1,
        l2_cached=l2,
        l3_spill=l3,
        vram_free_gb=max(0, int(vram_free_bytes)) / GB,
        ram_free_gb=max(0, int(ram_free_bytes)) / GB,
        headroom_gb=headroom / GB,
        safety_gb=safety / GB,
        notes=notes,
    )
    # Hard invariant -- protects callers from any future arithmetic mistake.
    if plan.total != n:
        raise AssertionError(f"[L3] tier plan violates conservation: {plan.total} != {n}")
    return plan


# ---------------------------------------------------------------------------
# V13.3 capacity-aware headroom (pure, no torch/CUDA import)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CapacityHeadroomPlan:
    """Result of the capacity-aware headroom decision.

    ``headroom_gb`` is the value that must be fed to BOTH ``plan_tiers`` and
    ``ensure_gpu_ready``. ``capped`` records whether the capacity ceiling
    actually reduced the legacy headroom.
    """

    total_vram_gb: float
    tier: str
    activation_floor_gb: float
    manual_gb: float
    other_live_gb: float
    reclaimable_gb: float
    non_reclaimable_gb: float
    legacy_headroom_gb: float
    capacity_cap_gb: Optional[float]
    headroom_gb: float
    capped: bool
    notes: list = field(default_factory=list)

    def describe(self) -> str:
        cap = "off" if self.capacity_cap_gb is None else f"{self.capacity_cap_gb:.1f} GB"
        return (
            f"{self.tier} ({self.total_vram_gb:.1f} GB) headroom "
            f"{self.headroom_gb:.1f} GB (legacy {self.legacy_headroom_gb:.1f} GB, "
            f"cap {cap}, capped={self.capped})"
        )


# Policy ceilings for the other-model term only. These are not measured peaks.
# Cooperative planning separately limits allocations to torch-visible space.
VRAM_TIERS: tuple[tuple[str, float, float, float], ...] = (
    ("12g", 0.0, 14.0, 12.0),
    ("16g", 14.0, 20.0, 13.0),
    ("24g", 20.0, 28.0, 12.0),
    ("32g", 28.0, float("inf"), 11.0),
)


def detect_vram_tier(total_vram_gb: float) -> str:
    """Map a GPU's total VRAM (GB) to one of the four capacity tiers."""
    v = max(0.0, float(total_vram_gb))
    for name, lo, hi, _cap in VRAM_TIERS:
        if lo <= v < hi:
            return name
    return VRAM_TIERS[-1][0]


def capacity_cap_for_tier(tier: str) -> Optional[float]:
    """Return the headroom ceiling for a tier name, or None if unknown."""
    for name, _lo, _hi, cap in VRAM_TIERS:
        if name == tier:
            return cap
    return None


def plan_capacity_headroom(
    *,
    total_vram_gb: float,
    activation_floor_gb: float,
    manual_gb: float,
    other_live_gb: float,
    reclaimable_gb: float,
    capacity_auto: bool = True,
    unload_confirmed: bool = False,
    bounded_cooperative: bool = False,
) -> CapacityHeadroomPlan:
    """Cap only other-model demand on confirmed unload or torch-bounded plans."""
    floor = max(0.0, float(activation_floor_gb))
    manual = max(0.0, float(manual_gb))
    other = max(0.0, float(other_live_gb))
    reclaim = max(0.0, float(reclaimable_gb))
    non_reclaimable = max(0.0, other - reclaim)
    legacy = max(floor, manual, non_reclaimable)

    tier = detect_vram_tier(total_vram_gb)
    cap = capacity_cap_for_tier(tier) if bool(capacity_auto) else None
    notes: list[str] = []

    if cap is None:
        effective = legacy
        notes.append("capacity adaptation off -> legacy headroom")
    elif not (unload_confirmed or (bounded_cooperative and total_vram_gb > 0)):
        effective = legacy
        notes.append("TE/VAE unload not confirmed -> legacy headroom (safe)")
    else:
        # Clamp only the model-occupancy term; floor and manual stay intact.
        effective = max(floor, manual, min(non_reclaimable, cap))
        if effective < legacy - 1e-6:
            notes.append(f"non-reclaimable {non_reclaimable:.1f} GB clamped to {cap:.1f} GB cap")
        else:
            notes.append("cap does not bind -> legacy headroom retained")

    capped = cap is not None and effective < legacy - 1e-6
    return CapacityHeadroomPlan(
        total_vram_gb=max(0.0, float(total_vram_gb)),
        tier=tier,
        activation_floor_gb=floor,
        manual_gb=manual,
        other_live_gb=other,
        reclaimable_gb=reclaim,
        non_reclaimable_gb=non_reclaimable,
        legacy_headroom_gb=legacy,
        capacity_cap_gb=cap,
        headroom_gb=effective,
        capped=capped,
        notes=notes,
    )
