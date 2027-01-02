"""Validation-only local FEVER/ANLI-trained evidence-entailment experiment.

No worker/runtime registration, no arbitrary model path execution, no network
inference. Evaluates the same pinned validation sample used by prior candidates.
The previous held-out cases are never scored by this candidate.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from .verification_calibration import (
    POLICY_VERSION, choose_policy, metrics, read_bounded, score_split, write_new,
)
from .verification_candidate import DATASET_SHA256
from .verification_eval import MAX_DATASET_BYTES, validate_dataset
from .verification_proposal import VerificationUnavailable
from .model_privacy import require_model_privacy

MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
MODEL_SHA256 = "06d6fd89edd4f97816831626daafbdb0b029cf63bae8edc0bccab1d64e2e7707"
FILES = {
    "added_tokens.json": (23, "dc046d04c9b0ada7ae6f1dc89c465801799acdf0c9a6aab8c15a1b2d5ca4e91f"),
    "config.json": (1090, "a6c616d6dabeacf90fd0e776c741d3f0f30a05533ccf0bd3b5b62e94cfaa8d57"),
    "model.safetensors": (368877646, MODEL_SHA256),
    "special_tokens_map.json": (286, "9463f61e1b109a8eb4688b829260d7c6b1e6dff04c98ff7269bb89e2b92369b9"),
    "spm.model": (2464616, "c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd"),
    "tokenizer.json": (8656646, "05402ffae6dd382a8491b1d29bfc139bec5d332662e86a026f433ce54c25c202"),
    "tokenizer_config.json": (1284, "557b3d33d3f41b81ad769244e506549e98a1857d41dd58160aacd4d98d710b5a"),
}
LABELS = ("entailment", "neutral", "contradiction")
MAX_TOKENS = 512


def verify_files(path):
    root = Path(path).resolve(strict=True)
    if not root.is_dir() or {entry.name for entry in root.iterdir()} != set(FILES):
        raise ValueError("only pinned candidate files are permitted")
    for name, (size, sha) in FILES.items():
        file = root / name
        if file.is_symlink() or not file.is_file() or file.stat().st_size != size:
            raise ValueError("invalid pinned candidate artifact")
        with file.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != sha:
            raise ValueError("candidate artifact hash mismatch")
    return root


def classify_logits(values):
    if len(values) != 3 or not all(math.isfinite(v) for v in values):
        raise VerificationUnavailable("invalid model logits")
    indices = sorted(range(3), key=lambda i: values[i], reverse=True)
    margin = float(values[indices[0]] - values[indices[1]])
    if not math.isfinite(margin):
        raise VerificationUnavailable("invalid model margin")
    if margin == 0:
        return "neutral", 0.0
    return LABELS[indices[0]], margin


class FeverCandidate:
    budget_seconds = 30

    def __init__(self, directory):
        require_model_privacy()
        root = verify_files(directory)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from transformers import AutoTokenizer, DebertaV2ForSequenceClassification
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(root), local_files_only=True, trust_remote_code=False, use_fast=True)
        self.model = DebertaV2ForSequenceClassification.from_pretrained(
            str(root), local_files_only=True, use_safetensors=True, dtype=torch.float32)
        if (self.model.config.max_position_embeddings != MAX_TOKENS
                or self.model.config.num_labels != 3
                or tuple(self.model.config.id2label[i] for i in range(3)) != LABELS):
            raise ValueError("unexpected model architecture or labels")
        self.model.to("cpu").eval()

    def score(self, premise, hypothesis, deadline):
        if time.monotonic() >= deadline:
            raise VerificationUnavailable("candidate budget exceeded")
        if (not isinstance(premise, str) or not isinstance(hypothesis, str)
                or not 1 <= len(premise) <= 600 or not 1 <= len(hypothesis) <= 2000):
            raise VerificationUnavailable("invalid candidate inputs")
        try:
            data = self.tokenizer(premise, hypothesis, truncation=False, return_tensors="pt")
            if data["input_ids"].shape[1] > MAX_TOKENS:
                return None
            with self.torch.inference_mode():
                value = self.model(input_ids=data["input_ids"],
                                   attention_mask=data["attention_mask"]).logits
            if value.shape != (1, 3) or time.monotonic() >= deadline:
                raise VerificationUnavailable("candidate inference failed or exceeded budget")
            return classify_logits(value[0].tolist())
        except VerificationUnavailable:
            raise
        except Exception:
            raise VerificationUnavailable("candidate inference unavailable") from None


def compare_validation(dataset, provider):
    rows, latency = score_split(dataset, "validation", provider)
    floor = choose_policy(rows)
    return {"dataset_sha256": DATASET_SHA256, "model": MODEL, "model_revision": REVISION,
            "model_sha256": MODEL_SHA256, "policy_version": POLICY_VERSION,
            "split": "validation", "scope": "single_premise_text_only_not_factual_or_visual",
            "strict_margin_floor": floor, "baseline": metrics(rows, floor, baseline=True),
            "selective": metrics(rows, floor), "inference_latency_ms": latency}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("dataset", "model-directory", "output"):
        parser.add_argument("--"+flag, required=True)
    args = parser.parse_args(argv)
    try:
        raw = read_bounded(args.dataset, MAX_DATASET_BYTES, DATASET_SHA256)
        dataset = validate_dataset(raw)
        start = time.monotonic()
        provider = FeverCandidate(args.model_directory)
        init_ms = round((time.monotonic()-start)*1000, 3)
        result = compare_validation(dataset, provider)
        result["model_initialization_ms"] = init_ms
        write_new(args.output, result)
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception:
        print("FEVER candidate comparison failed; check pinned model and validation dataset", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
