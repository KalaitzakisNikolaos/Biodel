"""Build mapping from GDC file UUID (folder name) to TCGA sample submitter ID.

Usage:
  python scripts/build_uuid_mapping.py \
      --root data/raw \
      --out data/raw/file_sample_mapping.csv

The script scans the first-level directories under --root whose names look like
UUIDs (36-char with dashes), collects their file UUID, queries the GDC 'files'
endpoint in batches, and extracts for each file the first associated sample
submitter_id (e.g. TCGA-XX-XXXX-01A) and patient/case submitter_id.

Output CSV columns:
  file_uuid, sample_submitter_id, case_submitter_id

If a file has multiple samples (rare for RNA-Seq), only the first is taken.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import sys
import time
from typing import List, Dict, Any
from urllib import request, error


GDC_FILES_ENDPOINT = "https://api.gdc.cancer.gov/files"
UUID_RE = re.compile(r"^[0-9a-fA-F-]{36}$")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Root directory containing UUID subfolders")
    ap.add_argument("--out", required=True, help="Output CSV path for mapping")
    ap.add_argument("--batch-size", type=int, default=200)
    ap.add_argument("--sleep", type=float, default=0.2, help="Sleep seconds between requests")
    return ap.parse_args()


def collect_uuids(root: pathlib.Path) -> List[str]:
    uuids = []
    for p in root.iterdir():
        if p.is_dir() and UUID_RE.match(p.name):
            uuids.append(p.name)
    return sorted(uuids)


def gdc_query(file_uuids: List[str]) -> Dict[str, Any]:
    payload = {
        "filters": {
            "op": "in",
            "content": {"field": "file_id", "value": file_uuids},
        },
        "fields": "cases.submitter_id,cases.samples.submitter_id",
        "format": "JSON",
        "size": len(file_uuids),
    }
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(GDC_FILES_ENDPOINT, data=data, headers={"Content-Type": "application/json"})
    try:
        with request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except error.HTTPError as e:
        raise RuntimeError(f"GDC API HTTPError {e.code}: {e.read()} ")
    except error.URLError as e:
        raise RuntimeError(f"GDC API URLError: {e}")


def extract_mapping(json_resp: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    hits = json_resp.get("data", {}).get("hits", [])
    for h in hits:
        fid = h.get("id") or h.get("file_id") or h.get("file_uuid")
        cases = h.get("cases", [])
        case_submitter = None
        sample_submitter = None
        if cases:
            case_submitter = cases[0].get("submitter_id")
            # samples inside case
            samples = cases[0].get("samples", [])
            if samples:
                sample_submitter = samples[0].get("submitter_id")
        if fid:
            out[fid] = {
                "case_submitter_id": case_submitter or "",
                "sample_submitter_id": sample_submitter or "",
            }
    return out


def main():
    args = parse_args()
    root = pathlib.Path(args.root)
    uuids = collect_uuids(root)
    if not uuids:
        print(f"No UUID directories found under {root}", file=sys.stderr)
        sys.exit(1)
    print(f"Collected {len(uuids)} file UUIDs. Querying GDC in batches of {args.batch_size}...")

    mapping: Dict[str, Dict[str, str]] = {}
    for i in range(0, len(uuids), args.batch_size):
        batch = uuids[i : i + args.batch_size]
        print(f"Batch {i//args.batch_size + 1}: {len(batch)} files")
        resp = gdc_query(batch)
        batch_map = extract_mapping(resp)
        mapping.update(batch_map)
        time.sleep(args.sleep)

    # Write CSV
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_uuid", "sample_submitter_id", "case_submitter_id"])
        for fid, vals in mapping.items():
            w.writerow([fid, vals.get("sample_submitter_id", ""), vals.get("case_submitter_id", "")])
    print(f"Wrote mapping for {len(mapping)} files to {out_path}")

    missing = [u for u in uuids if u not in mapping]
    if missing:
        print(f"Warning: {len(missing)} UUIDs returned no mapping (check auth / data type).", file=sys.stderr)


if __name__ == "__main__":
    main()
