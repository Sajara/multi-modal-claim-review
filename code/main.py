"""
Main entry point for the Multi-Modal Evidence Review system.
Reads dataset/claims.csv, runs the VLM pipeline, and writes output.csv.
"""
import os
import csv
import sys
import time

# Allow imports from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import code.config as config
from code.pipeline import ClaimReviewPipeline

# Output columns in required order
OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason",
    "risk_flags", "issue_type", "object_part",
    "claim_status", "claim_status_justification",
    "supporting_image_ids", "valid_image", "severity"
]

OUTPUT_CSV = os.path.join(config.BASE_DIR, "output.csv")


def run_predictions(claims_csv: str = None, output_csv: str = None, dry_run: bool = False):
    claims_csv = claims_csv or config.CLAIMS_CSV
    output_csv = output_csv or OUTPUT_CSV

    print(f"[main.py] Starting prediction run on: {claims_csv}")
    print(f"[main.py] Results will be written to: {output_csv}")

    pipeline = ClaimReviewPipeline(use_cache=True, cache_path="run_cache.json")

    # Read claims
    with open(claims_csv, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"[main.py] Loaded {len(rows)} claims to process.")

    results = []
    for idx, row in enumerate(rows):
        user_id = row["user_id"]
        image_paths = row["image_paths"]
        user_claim = row["user_claim"]
        claim_object = row["claim_object"]

        print(f"[{idx+1}/{len(rows)}] Processing claim for user={user_id}, object={claim_object} ...")
        start = time.time()

        if dry_run:
            result = {
                "user_id": user_id,
                "image_paths": image_paths,
                "user_claim": user_claim,
                "claim_object": claim_object,
                "evidence_standard_met": "true",
                "evidence_standard_met_reason": "Dry run - not evaluated.",
                "risk_flags": "none",
                "issue_type": "unknown",
                "object_part": "unknown",
                "claim_status": "not_enough_information",
                "claim_status_justification": "Dry run - skipped.",
                "supporting_image_ids": "none",
                "valid_image": "true",
                "severity": "unknown"
            }
        else:
            result = pipeline.evaluate_claim(user_id, image_paths, user_claim, claim_object)

        elapsed = time.time() - start
        print(f"    Done in {elapsed:.1f}s  -> status={result.get('claim_status')}, severity={result.get('severity')}")
        results.append(result)

    # Write output CSV
    with open(output_csv, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    print(f"\n[main.py] DONE. {len(results)} rows written to {output_csv}")
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run the Multi-Modal Claim Review pipeline.")
    parser.add_argument("--claims", default=None, help="Path to input claims CSV (default: dataset/claims.csv)")
    parser.add_argument("--output", default=None, help="Path to output CSV (default: output.csv)")
    parser.add_argument("--dry-run", action="store_true", help="Skip VLM calls, write placeholder rows only.")
    args = parser.parse_args()

    run_predictions(
        claims_csv=args.claims,
        output_csv=args.output,
        dry_run=args.dry_run
    )
