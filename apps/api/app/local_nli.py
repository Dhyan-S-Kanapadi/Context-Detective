"""Opt-in CPU-only, offline text-entailment proposal baseline.

The pinned Apache-2.0 DeBERTa NLI model is not a factual or visual verifier.
Its logits can suggest whether a text premise entails or contradicts a
hypothesis, never whether the premise itself is true. The public report
always abstains. No model downloads, paid inference, or network calls occur
in this module.
"""
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from typing import Callable

from .verification import MAX_VERIFICATION_EVIDENCE
from .verification_proposal import (
    MAX_CITATIONS_PER_CHECK, VerificationInput, VerificationUnavailable, VerifierIdentity,
)

MODEL = "cross-encoder/nli-deberta-v3-xsmall"
REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
MODEL_FILE = "onnx/model_quint8_avx2.onnx"
MODEL_SHA256 = "21b14751a95520953bfcc607ceeb617de7cbeaeb6d60f4c8966716c743985337"
FILES = {
    "config.json": ("8d9f07bf7ba54a6fc3b1962483056f94c39dcf188db4cf61843e1c88f94b2342", 64_000),
    "tokenizer.json": ("5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964", 16_000_000),
    MODEL_FILE: (MODEL_SHA256, 87_377_068),
}
LABELS = ("contradiction", "entailment", "neutral")
MAX_TOKENS = 512


def _pinned_bytes(root: Path, name: str, files=FILES) -> bytes:
    digest, bound = files[name]
    try:
        with (root / name).open("rb") as source:
            value = source.read(bound + 1)
    except OSError as exc:
        raise ValueError(f"missing local NLI artifact: {name}") from exc
    if not value or len(value) > bound or hashlib.sha256(value).hexdigest() != digest:
        raise ValueError(f"local NLI artifact does not match pinned SHA-256: {name}")
    return value


def proposal_from_classifier(request: VerificationInput,
                             classify: Callable[[str, str], str | None]) -> str:
    """Convert bounded text classification into a proposal, not a verdict."""
    if len(request.evidence) > MAX_VERIFICATION_EVIDENCE:
        raise VerificationUnavailable("NLI evidence budget exceeded")
    by_relation = {"supports": [], "contradicts": []}
    for evidence in request.evidence:
        # The NLI model receives only text passages, not inferred scene facts,
        # image captions, publication dates, or separate location claims.
        if evidence.kind != "passage":
            continue
        label = classify(evidence.excerpt, request.claim)
        if label in {"entailment", "contradiction"}:
            relation = "supports" if label == "entailment" else "contradicts"
            by_relation[relation].append({"evidence_id": evidence.evidence_id,
                                          "quote": evidence.excerpt,
                                          "relationship": relation})
        elif label not in {None, "neutral"}:
            raise VerificationUnavailable("unexpected NLI result")
    support = by_relation["supports"]
    contradict = by_relation["contradicts"]
    # Preserve both sides even when the number of supporting passages is high.
    if support and contradict:
        status = "conflicting"
        citations = [support[0], contradict[0], *support[1:], *contradict[1:]][:MAX_CITATIONS_PER_CHECK]
    elif support:
        status, citations = "supports", support[:MAX_CITATIONS_PER_CHECK]
    elif contradict:
        status, citations = "contradicts", contradict[:MAX_CITATIONS_PER_CHECK]
    else:
        status, citations = "unknown", []
    return json.dumps({"checks": [
        {"aspect": "claim", "status": status, "citations": citations},
        *[{"aspect": aspect, "status": "unknown", "citations": []}
          for aspect in ("image", "date", "location")],
    ]}, ensure_ascii=False)


class LocalNliProvider:
    """Infer with pinned quantized ONNX bytes and a shared wall-clock budget."""

    identity = VerifierIdentity(MODEL, REVISION, MODEL_SHA256, "local-nli-v1")
    files = FILES

    def __init__(self, model_directory: str, budget_seconds: float = 30.0):
        if not math.isfinite(budget_seconds) or not 1 <= budget_seconds <= 60:
            raise ValueError("NLI budget must be between 1 and 60 seconds")
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError("Install the local-nli extra to enable the local NLI provider.") from exc
        root = Path(model_directory)
        config = json.loads(_pinned_bytes(root, "config.json", self.files))
        if config.get("id2label") != dict(zip(map(str, range(3)), LABELS)) or config.get("max_position_embeddings") != MAX_TOKENS:
            raise ValueError("pinned NLI configuration is incompatible")
        self.tokenizer = Tokenizer.from_str(_pinned_bytes(root, "tokenizer.json", self.files).decode("utf-8"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(_pinned_bytes(root, MODEL_FILE, self.files),
                                            sess_options=options,
                                            providers=["CPUExecutionProvider"])
        if ([entry.name for entry in self.session.get_inputs()] != ["input_ids", "attention_mask"]
                or [entry.name for entry in self.session.get_outputs()] != ["logits"]):
            raise ValueError("pinned NLI model inputs or outputs are incompatible")
        self.ort, self.np = ort, np
        self.budget_seconds = budget_seconds

    def score(self, premise: str, hypothesis: str, deadline: float) -> tuple[str, float] | None:
        # No truncation: dropping a date or negation could reverse entailment.
        if time.monotonic() >= deadline:
            raise VerificationUnavailable("local NLI budget exhausted")
        encoded = self.tokenizer.encode(premise, hypothesis)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise VerificationUnavailable("local NLI budget exhausted")
        if len(encoded.ids) > MAX_TOKENS:
            return None
        options = self.ort.RunOptions()

        def terminate():
            options.terminate = True

        timer = threading.Timer(remaining, terminate)
        timer.daemon = True
        timer.start()
        try:
            values = self.session.run(["logits"], {
                "input_ids": self.np.asarray([encoded.ids], dtype=self.np.int64),
                "attention_mask": self.np.asarray([encoded.attention_mask], dtype=self.np.int64),
            }, options)[0]
        except Exception as exc:
            raise VerificationUnavailable("local NLI inference unavailable") from exc
        finally:
            timer.cancel()
        if time.monotonic() > deadline:
            raise VerificationUnavailable("local NLI budget exhausted")
        if values.shape != (1, 3) or not self.np.isfinite(values).all():
            raise VerificationUnavailable("invalid NLI logits")
        # Argmax provides an experimental model label only. No calibrated
        # confidence threshold or real-world factual accuracy is claimed.
        row = values[0]
        winners = self.np.flatnonzero(row == row.max())
        ordered = sorted(float(value) for value in row)
        margin = ordered[-1] - ordered[-2]
        if not math.isfinite(margin):
            raise VerificationUnavailable("invalid NLI margin")
        return (LABELS[int(winners[0])] if len(winners) == 1 else "neutral", margin)

    def _classify(self, premise: str, hypothesis: str, deadline: float) -> str | None:
        scored = self.score(premise, hypothesis, deadline)
        return scored[0] if scored is not None else None

    def propose(self, request: VerificationInput) -> str:
        deadline = time.monotonic() + self.budget_seconds
        return proposal_from_classifier(request,
                                        lambda premise, claim: self._classify(premise, claim, deadline))
