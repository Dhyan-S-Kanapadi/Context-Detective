"""Explicit, bounded live-provider connectivity checks with synthetic inputs."""
import argparse
import json
import os
import sys

from .image_discovery import SerpApiLens
from .web_discovery import DiscoveryUnavailable, TavilySearch


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run an explicitly authorized discovery provider smoke test.")
    parser.add_argument("provider", choices=("tavily", "serpapi"))
    parser.add_argument("--public-image-url", help="Already-public synthetic image URL to disclose to SerpApi")
    parser.add_argument("--confirm-external-request", action="store_true", help="Allow one potentially billable request to the selected provider")
    args = parser.parse_args(argv)
    if not args.confirm_external_request:
        parser.error("--confirm-external-request is required")
    key_name = "TAVILY_API_KEY" if args.provider == "tavily" else "SERPAPI_API_KEY"
    key = os.getenv(key_name, "").strip()
    if not key:
        print(f"{key_name} is not configured", file=sys.stderr)
        return 2
    if args.provider == "serpapi" and not args.public_image_url:
        parser.error("--public-image-url is required for SerpApi")
    try:
        if args.provider == "tavily":
            leads = TavilySearch(key).search("synthetic red square geometric shape", limit=1)
        else:
            leads = SerpApiLens(key).search_public_image(args.public_image_url, limit=1)
    except (DiscoveryUnavailable, ValueError) as exc:
        print(f"provider smoke failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"provider": args.provider, "request_completed": True, "valid_leads": len(leads)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
