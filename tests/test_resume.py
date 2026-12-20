"""GPU checks from DESIGN §11: resume equals an uninterrupted run; greedy evaluation is
deterministic.

Needs a CUDA GPU and the gpu extra (run it in Colab: pytest tests/test_resume.py -q -s).
Skipped everywhere else."""

import importlib.util

import pytest

cuda = False
if importlib.util.find_spec("torch") and importlib.util.find_spec("trl"):
    import torch

    cuda = torch.cuda.is_available()

pytestmark = pytest.mark.skipif(not cuda, reason="needs a CUDA GPU with torch and trl")


def adapter_weights(path):
    from safetensors.torch import load_file

    return load_file(str(path / "final" / "adapter_model.safetensors"))


def test_interrupted_run_resumes_to_the_same_adapter(tmp_path):
    from trustrl.train import RunConfig, train

    full = RunConfig(arm="token", steps=10, save_every=5, out=str(tmp_path / "full"))
    cut = RunConfig(arm="token", steps=10, save_every=5, out=str(tmp_path / "cut"))
    a = train(full)
    train(cut, stop_at=5)
    b = train(cut, resume=True)
    wa, wb = adapter_weights(a), adapter_weights(b)
    assert wa.keys() == wb.keys()
    diff = max(float((wa[k].float() - wb[k].float()).abs().max()) for k in wa)
    print(f"max abs adapter difference after resume: {diff:.3e}")
    # GPU sampling and atomics are not bit-exact; record the size, fail only if it is large.
    assert diff < 1e-3


def test_greedy_evaluation_is_deterministic():
    # DESIGN §11: two evaluation runs of the same checkpoint give identical actions.
    from trustrl.data import load_built
    from trustrl.prompt_eval import hf_model_fn, run

    val = load_built()["val"][:24]
    fn, _ = hf_model_fn()
    first, _ = run(fn, val, "think", strong=True)
    second, _ = run(fn, val, "think", strong=True)
    assert [r["action"] for r in first] == [r["action"] for r in second]
    assert [r["output"] for r in first] == [r["output"] for r in second]
