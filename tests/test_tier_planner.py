"""CPU-only tests for the tier planner."""
import importlib.util
from pathlib import Path
import sys

import pytest

spec = importlib.util.spec_from_file_location(
    "l3_test_allocator", Path(__file__).resolve().parents[1] / "tier_allocator.py"
)
allocator = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = allocator
spec.loader.exec_module(allocator)


@pytest.mark.parametrize("layers,free,ram,expected", [
    (0, 100, 100, (0, 0, 0)),
    (10, 0, 0, (0, 0, 10)),
    (10, 60, 30, (3, 3, 4)),
    (2, 100, 100, (2, 0, 0)),
])
def test_tier_boundaries(layers, free, ram, expected):
    plan = allocator.plan_tiers(
        layers, 10, vram_free_bytes=free, ram_free_bytes=ram,
        vram_headroom_bytes=10, vram_safety_bytes=10,
        ring_slabs=1, ram_reserve_frac=0,
    )
    assert (plan.l1_resident, plan.l2_cached, plan.l3_spill) == expected
    assert plan.total == layers


def test_explicit_zero_ram_budget():
    plan = allocator.plan_tiers(
        4, 10, vram_free_bytes=0, ram_free_bytes=1000,
        vram_headroom_bytes=0, ram_budget_bytes=0,
    )
    assert plan.l2_cached == 0
    assert plan.l3_spill == 4


@pytest.mark.parametrize("cap,expected", [(0, (7, 2, 1)), (3, (3, 2, 5)), (20, (7, 2, 1))])
def test_l1_ceiling_replans_remaining(cap, expected):
    plan = allocator.plan_tiers(
        10, 10, vram_free_bytes=100, ram_free_bytes=20,
        vram_headroom_bytes=10, ring_slabs=2,
        ram_reserve_frac=0, l1_slabs_max=cap,
    )
    assert (plan.l1_resident, plan.l2_cached, plan.l3_spill) == expected
    assert plan.total == 10


def test_reusable_ram_budget():
    assert allocator.reusable_ram_bytes(100, 3, 10) == 130
    assert allocator.reusable_ram_bytes(100, 0, 10) == 100
    assert allocator.reusable_ram_bytes(-5, -2, 10) == 0


def test_replanning_counts_existing_l2():
    ram = allocator.reusable_ram_bytes(20, 3, 10)
    plan = allocator.plan_tiers(
        8, 10, vram_free_bytes=0, ram_free_bytes=ram,
        vram_headroom_bytes=0, ram_reserve_frac=0,
    )
    assert plan.l2_cached == 5
    assert plan.l3_spill == 3


@pytest.mark.parametrize("available,expected", [(4, 0), (8, 0), (10, 2), (20, 12)])
def test_automatic_ram_reserve(available, expected):
    gb = allocator.GB
    plan = allocator.plan_tiers(
        20, gb, vram_free_bytes=0, ram_free_bytes=available * gb,
        vram_headroom_bytes=0, ram_reserve_bytes=8 * gb,
    )
    assert plan.l2_cached == expected
    assert plan.l3_spill == 20 - expected

def test_large_ram_can_cache_all_remaining_blocks():
    gb = allocator.GB
    plan = allocator.plan_tiers(
        50, gb, vram_free_bytes=0, ram_free_bytes=128 * gb,
        vram_headroom_bytes=0, ram_reserve_bytes=8 * gb,
    )
    assert plan.l2_cached == 50
    assert plan.l3_spill == 0
