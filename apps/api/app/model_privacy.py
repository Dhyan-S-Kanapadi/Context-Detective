"""Disable optional model-library telemetry before any model runtime loads.

The official ONNX Runtime 1.32 release enables 1DS telemetry on supported
native builds. Its Python disable_telemetry_events() call is too late to
prevent all initialization events; ORT_DISABLE_TELEMETRY must be set first.
This is defense in depth, not a substitute for deployment egress isolation.
"""
import os
import sys

TELEMETRY_OPTOUTS = ("ORT_DISABLE_TELEMETRY", "HF_HUB_DISABLE_TELEMETRY")
_RUNTIME_ROOTS = ("onnxruntime", "huggingface_hub")

# Import from app.__init__ before any other application modules. If another
# component already loaded these runtimes we cannot establish the timing of
# the opt-out, even if its process environment currently contains "1".
_preloaded = any(
    name == root or name.startswith(root + ".")
    for name in tuple(sys.modules)
    for root in _RUNTIME_ROOTS
)
for _key in TELEMETRY_OPTOUTS:
    os.environ[_key] = "1"


def require_model_privacy():
    """Refuse local model initialization if the early opt-out is uncertain."""
    if _preloaded or any(os.environ.get(key) != "1" for key in TELEMETRY_OPTOUTS):
        raise RuntimeError("local model privacy requires a fresh process with telemetry disabled")
