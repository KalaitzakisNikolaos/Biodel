"""Build mapping from merged counts column keys (filename stems) to GDC sample IDs.

This scans a raw counts directory, finds per-sample files matching a pattern,
extracts:
 - column_key: the same key `merge_counts.py` uses for column headers
 - file_uuid: first 36-char UUID found in the file path (folder or filename)
Then it queries the GDC API in batches to resolve `file_uuid -> cases.samples.submitter_id`.

Outputs a CSV with columns: column_key, file_uuid, sample_submitter_id, sample_root.
This CSV can be used as a drop-in replacement for file_sample_mapping.csv.

Usage:
  python scripts/build_header_mapping_from_paths.py \
    --source data/raw \
    --pattern *_gene_counts.tsv \
    --out data/raw/file_sample_mapping_from_paths.csv
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys
import json
import time
from typing import List, Dict
import pandas as pd

try:
    import requests
except ImportError:
    requests = None


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="Root directory containing per-sample count files")
    ap.add_argument("--pattern", default="*_gene_counts.tsv", help="Glob pattern for count files (recursive)")
    ap.add_argument("--out", required=True, help="Output CSV path for mapping")
    return ap.parse_args()


def detect_column_key(path: pathlib.Path) -> str:
    # Match merge_counts.py behavior: filename before first '.'
    stem = path.name
    return stem.split(".")[0]


UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def extract_uuid_from_path(p: pathlib.Path) -> str | None:
    s = str(p)
    m = UUID_RE.search(s)
    return m.group(0) if m else None


def batch_lookup(files: List[str]) -> Dict[str, str]:
    """Return mapping file_uuid -> sample_submitter_id via GDC /files POST.
    """
    if not requests:
        print("[warn] requests not installed; skipping GDC lookup.", file=sys.stderr)
        return {}
    endpoint = "https://api.gdc.cancer.gov/files"
    headers = {"Content-Type": "application/json"}
    out: Dict[str, str] = {}
    BATCH = 100
    for i in range(0, len(files), BATCH):
        batch = files[i:i+BATCH]
        payload = {
            "filters": {"op": "in", "content": {"field": "file_id", "value": batch}},
            "fields": "file_id,cases.samples.submitter_id",
            "format": "JSON",
            "size": len(batch),
        }
        try:
            r = requests.post(endpoint, data=json.dumps(payload), headers=headers, timeout=60)
            r.raise_for_status()
            hits = r.json().get("data", {}).get("hits", [])
            found = 0
            for h in hits:
                fid = h.get("file_id") or h.get("id")
                cases = h.get("cases", [])
                sample_id = None
                for c in cases:
                    for s in c.get("samples", []):
                        sid = s.get("submitter_id")
                        if sid and sid.startswith("TCGA-"):
                            sample_id = sid
                            break
                    if sample_id:
                        break
                if fid and sample_id:
                    out[fid] = sample_id
                    found += 1
            print(f"[info] GDC files batch {i//BATCH+1}: req={len(batch)} mapped={found}", file=sys.stderr)
        except Exception as e:
            print(f"[warn] GDC files batch {i//BATCH+1} failed: {e}", file=sys.stderr)
        time.sleep(0.1)
    return out


def main():
    args = parse_args()
    source = pathlib.Path(args.source)
    files = sorted(source.rglob(args.pattern))
    if not files:
        print(f"No files found under {source} with pattern {args.pattern}", file=sys.stderr)
        sys.exit(1)

    rows = []
    for p in files:
        colkey = detect_column_key(p)
        fid = extract_uuid_from_path(p)
        rows.append({"column_key": colkey, "file_uuid": fid, "path": str(p)})

    df = pd.DataFrame(rows)
    # Drop rows without uuid but keep for inspection
    uuids = [u for u in df["file_uuid"].dropna().astype(str).unique()]
    print(f"[info] Found {len(df)} files; {df['file_uuid'].notna().sum()} with UUID in path; unique UUIDs={len(uuids)}", file=sys.stderr)

    uuid_to_sample = batch_lookup(uuids) if uuids else {}

    df["sample_submitter_id"] = df["file_uuid"].map(uuid_to_sample)
    df["sample_root"] = df["sample_submitter_id"].astype(str).str.slice(0, 15)

    # Write as mapping compatible with build_metadata expectations
    out_cols = ["file_uuid", "sample_submitter_id", "sample_root", "column_key", "path"]
    df[out_cols].to_csv(args.out, index=False)
    print(f"Wrote mapping CSV to {args.out}")


if __name__ == "__main__":
    main()
