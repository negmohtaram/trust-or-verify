import sys
import types

import pytest

from trustrl import gpu


def test_no_torch_stops_with_a_clear_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(SystemExit, match="torch is not installed"):
        gpu.require_gpu()


def fake_torch(available: bool) -> types.ModuleType:
    torch = types.ModuleType("torch")
    torch.__version__ = "2.14.1+cpu"
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: available, get_device_name=lambda i: "Tesla T4"
    )
    return torch


def test_a_cpu_runtime_stops_before_any_work(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(False))
    with pytest.raises(SystemExit, match=r"CUDA is not available \(torch 2.14.1\+cpu\)"):
        gpu.require_gpu()


def test_a_gpu_runtime_passes_and_names_the_device(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(True))
    assert gpu.require_gpu() == "Tesla T4"


@pytest.mark.parametrize(
    "module, argv",
    [
        ("train", ["--arm", "token"]),
        ("warmstart", []),
        ("learners", ["estimator"]),
        ("memory_check", []),
        ("evaluate", ["--method", "prompt"]),
    ],
)
def test_every_model_command_checks_for_a_gpu_first(monkeypatch, module, argv):
    import importlib

    mod = importlib.import_module(f"trustrl.{module}")
    monkeypatch.setitem(sys.modules, "torch", fake_torch(False))
    monkeypatch.setattr(sys, "argv", [module, *argv])
    with pytest.raises(SystemExit, match="No GPU"):
        mod.main()


def test_cheap_baselines_need_no_gpu(monkeypatch, tmp_path):
    from trustrl import evaluate

    called = []
    monkeypatch.setattr(evaluate, "require_gpu", lambda: called.append(1))
    monkeypatch.setattr(evaluate, "check_frozen", lambda *a: None)
    argv = ["evaluate", "--method", "always_C", "--limit", "5", "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    evaluate.main()
    assert called == []
    assert (tmp_path / "val").is_dir()
