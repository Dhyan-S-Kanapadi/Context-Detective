"""Pre-import opt-out, not just the runtime's post-import disable API."""
import os
import subprocess
import sys
import textwrap

import pytest

from app import model_privacy
from app.embeddings import ClipProvider
from app.local_nli import LocalNliProvider
from app.verification_fever_candidate import FeverCandidate


def child(code, **overrides):
    env = os.environ.copy()
    for key in model_privacy.TELEMETRY_OPTOUTS:
        env.pop(key, None)
    env.update(overrides)
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)],
                          env=env, capture_output=True, text=True, timeout=15)


@pytest.mark.parametrize("configured", [{}, {"ORT_DISABLE_TELEMETRY": "0", "HF_HUB_DISABLE_TELEMETRY": "false"}])
def test_app_initialization_opts_out_before_any_optional_import(configured):
    result = child("""
        import os, sys
        import app
        from app.model_privacy import require_model_privacy
        assert os.environ['ORT_DISABLE_TELEMETRY'] == '1'
        assert os.environ['HF_HUB_DISABLE_TELEMETRY'] == '1'
        assert not any(key in sys.modules for key in ('onnxruntime', 'huggingface_hub', 'torch'))
        require_model_privacy()
        """, **configured)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("module", ["onnxruntime", "onnxruntime.capi._pybind_state", "huggingface_hub"])
def test_preloaded_runtime_fails_closed_even_if_env_looks_safe(module):
    result = child(f"""
        import sys, types
        sys.modules[{module!r}] = types.ModuleType({module!r})
        from app.model_privacy import require_model_privacy
        try:
            require_model_privacy()
        except RuntimeError:
            pass
        else:
            raise AssertionError('must not assume opt-out occurred before runtime initialization')
        """, ORT_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_TELEMETRY="1")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("key", model_privacy.TELEMETRY_OPTOUTS)
@pytest.mark.parametrize("construct", [
    lambda: LocalNliProvider("nonexistent"),
    lambda: ClipProvider(verified_local_cache="nonexistent"),
    lambda: FeverCandidate("nonexistent"),
])
def test_late_env_change_refuses_all_model_constructors(monkeypatch, key, construct):
    monkeypatch.setenv(key, "0")
    with pytest.raises(RuntimeError, match="fresh process"):
        construct()
