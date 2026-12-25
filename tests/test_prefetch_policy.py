import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "l3_prefetch_policy", Path(__file__).resolve().parents[1] / "prefetch_policy.py"
)
policy_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy_module)


def test_prefetch_disables_after_fast_reads():
    policy = policy_module.PrefetchPolicy()
    assert policy.depth == 1
    for _ in range(8):
        policy.observe(0.01)
    assert policy.depth == 0


def test_prefetch_recovers_when_reads_slow():
    policy = policy_module.PrefetchPolicy()
    for _ in range(8):
        policy.observe(0.01)
    policy.observe(10)
    assert policy.depth == 1
