"""End-to-end Ray smoke test: train() then test() on CartPole, tiny + CPU.

Marked `smoke` (slow — the rollout worker sleeps ~30s on shutdown). Run the
fast unit loop with: pytest -m "not smoke".

train()/test() each manage their own ray.init()/ray.shutdown(), so this test
only probes that Ray can start (skipping if it cannot in this environment).
"""
import pytest
import yaml

from core.train import train
from core.test import test as run_test  # alias: a bare `test` would be collected by pytest


@pytest.mark.smoke
def test_train_then_test_smoke(tmp_path, smoke_config, args_ns, null_writer):
    ray = pytest.importorskip("ray")
    try:
        ray.init(ignore_reinit_error=True, num_cpus=2, include_dashboard=False, logging_level="ERROR")
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"Ray could not start in this environment: {e}")
    ray.shutdown()  # let train()/test() own the ray lifecycle

    model = smoke_config.create_model("cpu", amp=False)
    log_dir = str(tmp_path)
    try:
        train(args_ns, smoke_config, model, null_writer, log_dir)
        run_test(args_ns, smoke_config, model, log_dir)
    finally:
        if ray.is_initialized():
            ray.shutdown()

    assert (tmp_path / "model_latest.pt").exists()
    result_file = tmp_path / "result.yml"
    assert result_file.exists()
    stats = yaml.safe_load(result_file.read_text())
    assert isinstance(stats, dict) and len(stats) > 0
