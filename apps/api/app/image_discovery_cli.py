"""Explicit operator entry point for public-image discovery and ingestion."""
import argparse
import json
import os
import sys

from .db import session_factory
from .discovery_service import discover_public_image_and_ingest
from .evidence_repository import UncertainCommitError
from .evidence_storage import EvidenceStore
from .image_discovery import SerpApiLens
from .web_discovery import DiscoveryUnavailable


def main(argv=None):
    parser = argparse.ArgumentParser(description="Search an already-public image URL and privately ingest matching pages.")
    parser.add_argument("--public-image-url", required=True, help="Already-public HTTPS image URL to disclose to SerpApi")
    parser.add_argument("--owner-scope", required=True, help="Trusted local owner scope for the imported evidence")
    parser.add_argument("--evidence-directory", required=True, help="Private local evidence storage directory")
    parser.add_argument("--limit", type=int, default=5, choices=range(1, 6))
    parser.add_argument("--confirm-external-request", action="store_true", help="Authorize a potentially billable request and source-page fetches")
    args = parser.parse_args(argv)
    if not args.confirm_external_request:
        parser.error("--confirm-external-request is required")
    if not args.owner_scope.strip():
        parser.error("--owner-scope must not be empty")
    missing = [name for name in ("DATABASE_URL", "SERPAPI_API_KEY") if not os.getenv(name, "").strip()]
    if missing:
        print("missing configuration: " + ", ".join(missing), file=sys.stderr)
        return 2
    try:
        result = discover_public_image_and_ingest(
            args.public_image_url, owner_scope=args.owner_scope,
            image_provider=SerpApiLens(os.environ["SERPAPI_API_KEY"]),
            factory=session_factory(os.environ["DATABASE_URL"]),
            store=EvidenceStore(args.evidence_directory), limit=args.limit,
        )
    except UncertainCommitError:
        print("ingestion outcome uncertain; retain files and consult the reconciliation ledger", file=sys.stderr)
        return 1
    except (DiscoveryUnavailable, ValueError):
        print("image discovery or ingestion failed; check the public URL and provider configuration", file=sys.stderr)
        return 1
    except Exception:
        print("image discovery or ingestion failed; earlier source imports may have completed", file=sys.stderr)
        return 1
    print(json.dumps({"accepted": len(result.source_ids), "rejected": result.rejected,
                      "unchanged": result.unchanged, "budget_exhausted": result.budget_exhausted}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
