"""Offline, labeled-case evaluation for the existing stored retrieval service."""
import argparse
import io
import json
import os
import sys
from pathlib import Path, PureWindowsPath
from uuid import UUID

from PIL import Image

from .db import session_factory
from .embeddings import ClipProvider, validate_vector
from .evidence_storage import MAX_BYTES
from .retrieval import MAX_RESULTS, retrieve_evidence

MAX_DATASET_BYTES = 1_000_000
MAX_CASES = 1_000
MAX_IMAGE_PIXELS = 40_000_000


def validate_cases(data):
    if not isinstance(data, list) or not 1 <= len(data) <= MAX_CASES:
        raise ValueError("dataset must be a nonempty list of at most 1000 cases")
    cases = []
    for item in data:
        required = {"query", "owner_scope", "expected_source_ids"}
        if not isinstance(item, dict) or not required <= set(item) or set(item) - required - {"image_path"}:
            raise ValueError("each case needs query, owner_scope and expected_source_ids")
        query, owner, expected = item["query"], item["owner_scope"], item["expected_source_ids"]
        if not isinstance(query, str) or not query.strip() or len(query) > 2000:
            raise ValueError("case query must contain 1 to 2000 characters")
        if owner is not None and (not isinstance(owner, str) or not owner.strip() or len(owner) > 255):
            raise ValueError("owner_scope must be null or a nonempty trusted identifier")
        if not isinstance(expected, list) or not 1 <= len(expected) <= 100:
            raise ValueError("each case needs 1 to 100 expected source IDs")
        try:
            source_ids = {str(UUID(value)) for value in expected}
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("expected source IDs must be UUID strings") from exc
        image_path = item.get("image_path")
        if image_path is not None and (not isinstance(image_path, str) or not image_path.strip() or len(image_path) > 4096):
            raise ValueError("image_path must be a nonempty relative path")
        cases.append((query, owner, source_ids, image_path))
    if len({case[3] is not None for case in cases}) != 1:
        raise ValueError("evaluate text-only and multimodal cases separately")
    return cases


def load_query_image(image_root, image_path):
    """Read a bounded local image under the explicitly selected evaluation root."""
    root = Path(image_root).resolve(strict=True)
    relative = Path(image_path)
    if relative.is_absolute() or PureWindowsPath(image_path).is_absolute() or ".." in relative.parts or "\\" in image_path:
        raise ValueError("image path must be relative to its root")
    resolved = (root / relative).resolve(strict=True)
    if root not in resolved.parents or not resolved.is_file():
        raise ValueError("image path must stay inside its root")
    with resolved.open("rb") as source:
        data = source.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("evaluation image exceeds size limit")
    with Image.open(io.BytesIO(data)) as image:
        if image.format not in {"PNG", "JPEG", "WEBP"} or image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("unsupported or excessive evaluation image")
        image.load()
        return image.convert("RGB")


def evaluate_cases(cases, search, limit):
    """Compute macro recall and reciprocal rank without passing labels to search."""
    if not 1 <= limit <= MAX_RESULTS or not cases:
        raise ValueError("invalid evaluation limit or empty dataset")
    recall_total = reciprocal_total = 0.0
    zero_hits = 0
    for query, owner, expected, image_path in cases:
        results = search(query, owner, limit, image_path)
        ranked = list(dict.fromkeys(str(hit.source_id) for hit in results))[:limit]
        matches = expected.intersection(ranked)
        recall_total += len(matches) / len(expected)
        if matches:
            reciprocal_total += 1.0 / next(index for index, source_id in enumerate(ranked, 1) if source_id in matches)
        else:
            zero_hits += 1
    return {"cases": len(cases), "limit": limit, "query_mode": "multimodal" if cases[0][3] is not None else "text", "macro_recall_at_k": recall_total / len(cases),
            "mrr_at_k": reciprocal_total / len(cases), "zero_hit_cases": zero_hits}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate stored retrieval using local labeled JSON cases and cached CLIP weights.")
    parser.add_argument("--dataset", required=True, help="Local JSON case file")
    parser.add_argument("--model-cache", required=True, help="Local pinned CLIP model cache")
    parser.add_argument("--image-root", help="Explicit local root for relative multimodal query images")
    parser.add_argument("--limit", type=int, default=10, choices=range(1, MAX_RESULTS + 1))
    args = parser.parse_args(argv)
    if not os.getenv("DATABASE_URL", "").strip():
        print("DATABASE_URL is not configured", file=sys.stderr)
        return 2
    try:
        with Path(args.dataset).open("rb") as source:
            raw = source.read(MAX_DATASET_BYTES + 1)
        if len(raw) > MAX_DATASET_BYTES:
            raise ValueError("dataset exceeds size limit")
        cases = validate_cases(json.loads(raw))
        if cases[0][3] is not None and not args.image_root:
            raise ValueError("image-root is required for multimodal cases")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        provider = ClipProvider(cache_folder=args.model_cache)
        factory = session_factory(os.environ["DATABASE_URL"])
        def search(query, owner, limit, image_path):
            segments = provider.segment_text(query)
            vectors = []
            for offset in range(0, len(segments), 16):
                batch = segments[offset:offset + 16]
                encoded = provider.embed_texts(batch)
                if len(encoded) != len(batch):
                    raise ValueError("embedding provider returned an incomplete batch")
                vectors.extend(validate_vector(row, provider.identity.dimension) for row in encoded)
            if not vectors:
                raise ValueError("query produced no segments")
            vector = validate_vector([sum(row[index] for row in vectors) for index in range(provider.identity.dimension)], provider.identity.dimension)
            image_vector = None
            if image_path is not None:
                with load_query_image(args.image_root, image_path) as image:
                    encoded_images = provider.embed_images([image])
                if len(encoded_images) != 1:
                    raise ValueError("embedding provider returned an incomplete image batch")
                image_vector = validate_vector(encoded_images[0], provider.identity.dimension)
            with factory() as session:
                return retrieve_evidence(session, owner_scope=owner, identity=provider.identity, query_vector=vector, query_text=query, limit=limit, query_image_vector=image_vector)
        result = evaluate_cases(cases, search, args.limit)
        result["model"] = provider.identity.model
        result["revision"] = provider.identity.revision
        result["dimension"] = provider.identity.dimension
        print(json.dumps(result))
        return 0
    except Exception:
        print("retrieval evaluation failed; check the dataset, local model cache and database configuration", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
