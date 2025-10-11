"""Assemble TCGA BRCA metadata with survival + PAM50 subtype.

Inputs (expected in data/raw):
  - file_sample_mapping.csv (file_uuid, sample_submitter_id, case_submitter_id)
  - clinical_tcga_brca.tsv (UCSC Xena clinical matrix)
  - pam50_tcga_brca.tsv (UCSC Xena PAM50 subtype file)
  - tcga_counts.tsv (for filtering to samples we actually have expression for)

Output:
  - data/raw/tcga_metadata.csv with columns:
       sample_id, pam50_subtype, overall_survival_time, overall_survival_event

The script tries to be permissive about column name variants.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import pandas as pd
import json
import time
from typing import Dict, List
try:
    import requests
except ImportError:
    requests = None


SURV_TIME_CANDIDATES = [
    "OS.time",
    "OS_Time_nature2012",
    "os_time",
    "overall_survival_time",
    "days_to_death",
    "Days_to_date_of_Death_nature2012",
    "days_to_last_followup",
    "days_to_last_follow_up",
    "Days_to_Date_of_Last_Contact_nature2012",
]
SURV_EVENT_CANDIDATES = [
    "OS",
    "OS_event_nature2012",
    "os_event",
    "vital_status",
    "Vital_Status_nature2012",
    "status",
    "overall_survival_event",
]

PAM50_LABEL_MAP = {
    "luma": "Luminal A",
    "lumbr": "Luminal B",
    "lumb": "Luminal B",
    "basal": "Basal-like",
    "her2": "HER2-enriched",
    "her2+": "HER2-enriched",
    "normal": "Normal-like",
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw", help="Directory containing raw inputs")
    ap.add_argument("--out", default="data/raw/tcga_metadata.csv", help="Output metadata CSV path")
    ap.add_argument("--pam50-only", action="store_true", help="Fallback: build metadata using only PAM50 subtypes (no survival join / mapping)")
    ap.add_argument("--mapping", default=None, help="Optional explicit mapping CSV (from build_header_mapping_from_paths.py)")
    ap.add_argument("--skip-live-gdc", action="store_true", help="Skip any live GDC API lookups (use provided mapping only)")
    return ap.parse_args()


def find_first(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lc_cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lc_cols:
            return lc_cols[cand.lower()]
    return None


def load_clinical(path: pathlib.Path) -> pd.DataFrame:
    clin = pd.read_csv(path, sep="\t", low_memory=False)
    # sample id column guesses
    sample_col = None
    for cand in ["sampleID", "sample", "Sample", "SAMPLE_ID", "id"]:
        if cand in clin.columns:
            sample_col = cand
            break
    if sample_col is None:
        raise ValueError("Could not find sample ID column in clinical file.")
    clin = clin.rename(columns={sample_col: "sample_id"})
    return clin


def derive_survival(clin: pd.DataFrame) -> pd.DataFrame:
    """Derive overall_survival_time & overall_survival_event columns.

    Preference order:
      1. Direct OS time/event (including nature2012 variants)
      2. Compose from death / last contact + vital status
    """
    time_col = find_first(clin, SURV_TIME_CANDIDATES)
    event_col = find_first(clin, SURV_EVENT_CANDIDATES)

    def map_event(series: pd.Series) -> pd.Series:
        return (
            series.astype(str)
            .str.strip()
            .str.lower()
            .map({"dead": 1, "deceased": 1, "alive": 0, "living": 0, "0": 0, "1": 1})
        )

    mode = None
    if time_col and event_col and time_col.lower().startswith("os"):
        clin["overall_survival_time"] = pd.to_numeric(clin[time_col], errors="coerce")
        raw_event = clin[event_col]
        ev = map_event(raw_event)
        if ev.isna().all():  # maybe already numeric
            ev = pd.to_numeric(raw_event, errors="coerce")
        clin["overall_survival_event"] = ev
        mode = f"direct:{time_col}/{event_col}"
    else:
        death_col = find_first(clin, ["days_to_death", "Days_to_date_of_Death_nature2012"])
        lfu_col = find_first(clin, ["days_to_last_followup", "days_to_last_follow_up", "Days_to_Date_of_Last_Contact_nature2012"])
        vs_col = find_first(clin, ["vital_status", "Vital_Status_nature2012"]) or event_col
        if not (lfu_col and vs_col):
            print(f"[warn] Missing required survival components (lfu_col={lfu_col}, vs_col={vs_col})", file=sys.stderr)
            clin["overall_survival_time"] = pd.NA
            clin["overall_survival_event"] = pd.NA
            return clin
        death = pd.to_numeric(clin[death_col], errors="coerce") if death_col else pd.Series([pd.NA]*len(clin))
        lfu = pd.to_numeric(clin[lfu_col], errors="coerce")
        clin["overall_survival_time"] = death.fillna(lfu)
        clin["overall_survival_event"] = map_event(clin[vs_col])
        mode = f"derived:{death_col}+{lfu_col}+{vs_col}"

    # Clean negatives
    clin.loc[clin["overall_survival_time"] < 0, "overall_survival_time"] = pd.NA
    complete = clin[["overall_survival_time", "overall_survival_event"]].notna().all(axis=1).sum()
    print(f"[info] survival mode={mode}; complete_rows={complete}/{len(clin)}", file=sys.stderr)
    return clin


def load_pam50(path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None, comment="#")
    # Heuristic: if 2 columns -> sample, subtype; else attempt to detect columns
    if df.shape[1] == 2:
        df.columns = ["sample_id", "raw_subtype"]
    else:
        # Try with header inference
        df2 = pd.read_csv(path, sep="\t", comment="#")
        possible_sample = None
        for cand in ["sample", "sample_id", "Sample", "id"]:
            if cand in df2.columns:
                possible_sample = cand
                break
        subtype_col = None
        for cand in ["PAM50", "pam50", "subtype", "PAM50.mRNA"]:
            if cand in df2.columns:
                subtype_col = cand
                break
        if possible_sample and subtype_col:
            df = df2[[possible_sample, subtype_col]].rename(
                columns={possible_sample: "sample_id", subtype_col: "raw_subtype"}
            )
        else:
            raise ValueError("Could not parse PAM50 file structure.")
    # Normalize samples to consistent case
    df["sample_id"] = df["sample_id"].astype(str)
    # Clean subtype labels
    df["pam50_subtype"] = (
        df["raw_subtype"].astype(str).str.strip().str.lower().map(PAM50_LABEL_MAP).fillna(df["raw_subtype"].astype(str))
    )
    return df[["sample_id", "pam50_subtype"]]


def main():
    args = parse_args()
    raw_dir = pathlib.Path(args.raw_dir)
    mapping_path = pathlib.Path(args.mapping) if args.mapping else (raw_dir / "file_sample_mapping.csv")
    clinical_path = raw_dir / "clinical_tcga_brca.tsv"
    pam50_path = raw_dir / "pam50_tcga_brca.tsv"
    counts_path = raw_dir / "tcga_counts.tsv"

    for p in [mapping_path, clinical_path, pam50_path, counts_path]:
        if not p.exists():
            print(f"Missing required input: {p}", file=sys.stderr)
            sys.exit(1)

    mapping = pd.read_csv(mapping_path)
    clinical = load_clinical(clinical_path)
    clinical = derive_survival(clinical)
    pam50 = load_pam50(pam50_path)

    # Read counts header only (skip gene column) – may contain file UUIDs not TCGA barcodes
    with counts_path.open("r") as f:
        counts_header = f.readline().rstrip("\n").split("\t")[1:]

    # Identify which header tokens look like UUIDs
    import re
    uuid_pattern = re.compile(r"^[0-9a-fA-F-]{36}$")
    header_uuids = [tok for tok in counts_header if uuid_pattern.match(tok)]

    # Fallback path: if user just wants subtype metadata and mapping clearly failing
    if args.pam50_only:
        # Use intersection of PAM50 sample IDs and header tokens (both may be UUID-like)
        pam_ids = set(pam50['sample_id'])
        present = [sid for sid in counts_header if sid in pam_ids]
        meta = pam50[pam50['sample_id'].isin(present)].copy()
        meta['overall_survival_time'] = pd.NA
        meta['overall_survival_event'] = pd.NA
        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta.to_csv(out_path, index=False)
        print(f"[fallback] Wrote {len(meta)} subtype-only samples (no survival) to {out_path}.")
        return

    # Build set of known mapped UUIDs from mapping file
    known_uuid_set = set(mapping.get("file_uuid", pd.Series(dtype=str)).astype(str)) if "file_uuid" in mapping.columns else set()
    unknown_uuids = [u for u in header_uuids if (known_uuid_set and u not in known_uuid_set)]

    # If we have many unknown UUIDs, attempt live GDC lookup (only if requests available)
    extra_mapping_rows = []
    # Pre-compute patient (case) -> preferred sample mapping from clinical for fallback (choose primary tumor -01*)
    patient_to_preferred = {}
    if 'sample_id' in clinical.columns:
        for sid in clinical['sample_id'].dropna().astype(str):
            if not sid.startswith('TCGA-'):
                continue
            patient = sid[:12]  # TCGA-XX-YYYY
            prev = patient_to_preferred.get(patient)
            # Prefer primary tumor (portion 01) if available
            if prev is None:
                patient_to_preferred[patient] = sid
            else:
                # Keep existing if it already is -01; else replace if new is -01
                if '-01' in sid[13:16] and '-01' not in prev[13:16]:
                    patient_to_preferred[patient] = sid

    # If mapping provides column_key coverage for most headers, prefer it and skip live GDC
    prefer_key_mapping = False
    if "column_key" in mapping.columns:
        key_set = set(mapping["column_key"].astype(str))
        covered = sum(1 for t in counts_header if t in key_set)
        prefer_key_mapping = covered / max(1, len(counts_header)) >= 0.5
        if prefer_key_mapping:
            unknown_uuids = []

    # Respect explicit skip flag
    if args.skip_live_gdc:
        unknown_uuids = []

    if unknown_uuids and requests is not None:
        print(f"[info] Attempting GDC lookup for {len(unknown_uuids)} unmapped UUIDs...", file=sys.stderr)
        endpoint = "https://api.gdc.cancer.gov/files"
        # Smaller batch to reduce response size; POST used to avoid URL length limits
        BATCH = 80
        headers = {"Content-Type": "application/json"}
        for i in range(0, len(unknown_uuids), BATCH):
            batch = unknown_uuids[i:i+BATCH]
            payload = {
                "filters": {"op": "in", "content": {"field": "file_id", "value": batch}},
                "fields": "file_id,cases.submitter_id,cases.samples.submitter_id",
                "format": "JSON",
                "size": len(batch),
            }
            try:
                r = requests.post(endpoint, data=json.dumps(payload), headers=headers, timeout=45)
                r.raise_for_status()
                hits = r.json().get("data", {}).get("hits", [])
                batch_found = 0
                for hit in hits:
                    fid = hit.get("file_id") or hit.get("id")
                    cases = hit.get("cases", [])
                    sample_id = None
                    case_id_used = None
                    for c in cases:
                        for s in c.get("samples", []):
                            sid = s.get("submitter_id")
                            if sid and sid.startswith("TCGA-"):
                                sample_id = sid
                                break
                        if sample_id:
                            break
                        # Fallback: if no samples, try case submitter id -> infer sample via clinical list
                        case_sid = c.get("submitter_id")
                        if sample_id is None and case_sid and case_sid.startswith("TCGA-"):
                            patient = case_sid[:12]
                            inferred = patient_to_preferred.get(patient)
                            if inferred:
                                sample_id = inferred
                                case_id_used = case_sid
                                break
                    if fid and sample_id:
                        extra_mapping_rows.append((fid, sample_id))
                        batch_found += 1
                if i == 0:
                    print(f"[debug] First batch raw hits={len(hits)} example_keys={[list(h.keys()) for h in hits[:1]]}", file=sys.stderr)
                print(f"[info] GDC batch {i//BATCH+1}: requested={len(batch)} mapped={batch_found}", file=sys.stderr)
            except Exception as e:
                print(f"[warn] GDC lookup batch {i//BATCH+1} failed: {e}", file=sys.stderr)
            time.sleep(0.15)
        if extra_mapping_rows:
            df_extra = pd.DataFrame(extra_mapping_rows, columns=["file_uuid", "sample_id"])
            df_extra["sample_root"] = df_extra["sample_id"].str.slice(0, 15)
            mapping = pd.concat([mapping, df_extra.reindex(columns=mapping.columns, fill_value=pd.NA)], ignore_index=True)
            print(
                f"[info] Added {len(df_extra)} new mappings from live GDC lookup (total mapping rows={len(mapping)}).",
                file=sys.stderr,
            )
        else:
            print("[warn] No new mappings retrieved from GDC batch mode; attempting per-UUID fallback queries...", file=sys.stderr)
            fallback_hits = 0
            # Limit fallback to first 300 to avoid excessive runtime
            for idx, fid in enumerate(unknown_uuids[:300]):
                for base, id_field, field_list in [
                    ("https://api.gdc.cancer.gov/files", "file_id", "cases.submitter_id,cases.samples.submitter_id"),
                    ("https://api.gdc.cancer.gov/aliquots", "aliquot_id", "submitter_id,sample.submitter_id,case.submitter_id"),
                    ("https://api.gdc.cancer.gov/samples", "sample_id", "submitter_id,case.submitter_id"),
                ]:
                    try:
                        url = f"{base}/{fid}?fields={field_list}"
                        r = requests.get(url, timeout=20)
                        if r.status_code != 200:
                            continue
                        data = r.json().get("data")
                        if not data:
                            continue
                        sample_id = None
                        # Attempt nested extraction
                        # Priority: samples.submitter_id, sample.submitter_id, submitter_id (if sample-level), case.submitter_id
                        def extract(d, path):
                            cur = d
                            for p in path.split('.'):
                                if isinstance(cur, dict) and p in cur:
                                    cur = cur[p]
                                else:
                                    return None
                            return cur
                        candidates = [
                            extract(data, 'samples'),
                            extract(data, 'cases'),
                        ]
                        # Flatten possible list dictionaries
                        possible_ids = []
                        for block in candidates:
                            if isinstance(block, list):
                                for item in block:
                                    if isinstance(item, dict):
                                        for k,v in item.items():
                                            if isinstance(v, str) and v.startswith('TCGA-'):
                                                possible_ids.append(v)
                            elif isinstance(block, dict):
                                for k,v in block.items():
                                    if isinstance(v, str) and v.startswith('TCGA-'):
                                        possible_ids.append(v)
                        # Direct top-level fields
                        for k,v in data.items():
                            if isinstance(v, str) and v.startswith('TCGA-'):
                                possible_ids.append(v)
                        # Deduplicate preserving order
                        seen = set()
                        ordered = []
                        for v in possible_ids:
                            if v not in seen:
                                seen.add(v)
                                ordered.append(v)
                        # Choose best (prefer full sample with 15 chars root + longer aliquot)
                        if ordered:
                            sample_id = ordered[0]
                        if sample_id:
                            extra_mapping_rows.append((fid, sample_id))
                            fallback_hits += 1
                            break  # stop trying other endpoints for this fid
                    except Exception:
                        continue
                if (idx+1) % 50 == 0:
                    print(f"[debug] Fallback processed {idx+1} UUIDs; new mappings={fallback_hits}", file=sys.stderr)
            if fallback_hits:
                df_extra = pd.DataFrame(extra_mapping_rows, columns=["file_uuid", "sample_id"])
                df_extra["sample_root"] = df_extra["sample_id"].str.slice(0, 15)
                mapping = pd.concat([mapping, df_extra.reindex(columns=mapping.columns, fill_value=pd.NA)], ignore_index=True)
                print(f"[info] Added {fallback_hits} mappings via per-UUID fallback queries.", file=sys.stderr)
            else:
                print("[error] Fallback per-UUID queries also failed to map any IDs.", file=sys.stderr)
    elif unknown_uuids and requests is None:
        print(
            f"[warn] {len(unknown_uuids)} UUIDs could not be mapped (requests not installed); install requests to enable live lookup.",
            file=sys.stderr,
        )

    # Normalize mapping: sample_submitter_id like TCGA-XX-YYYY-01A -> create root (first 15 chars) for matching clinical sample_id that may lack vial.
    mapping = mapping.rename(columns={"sample_submitter_id": "sample_id"})
    mapping["sample_root"] = mapping["sample_id"].str.slice(0, 15)  # TCGA-XX-YYYY-ZZ

    # Build translator from file_uuid to full sample_id
    file_to_sample = dict(zip(mapping.get("file_uuid", pd.Series(dtype=str)), mapping["sample_id"])) if "file_uuid" in mapping.columns else {}
    # If counts columns are not UUIDs, attempt column_key based mapping
    colkey_to_sample = dict(zip(mapping.get("column_key", pd.Series(dtype=str)), mapping["sample_id"])) if "column_key" in mapping.columns else {}
    # Translate counts columns when possible
    translated_counts = [
        file_to_sample.get(tok, colkey_to_sample.get(tok, tok)) for tok in counts_header
    ]
    translated_set = set([t for t in translated_counts if t.startswith("TCGA-")])

    # Clinical sample_id values appear to be already full barcodes (sampleID column). Derive root for join to mapping roots.
    clinical["sample_root"] = clinical["sample_id"].astype(str).str.slice(0, 15)

    # Merge clinical with mapping on root to bring in full aliquot-level sample_id (some may have multiple; keep first)
    clin_merged = clinical.merge(
        mapping[["sample_root", "sample_id"]].drop_duplicates(),
        on="sample_root",
        how="left",
        suffixes=("_clin", "_map"),
    )
    # Choose best sample id: mapped aliquot else original clinical id
    clin_merged["_chosen_sample_id"] = clin_merged["sample_id_map"].fillna(clin_merged["sample_id_clin"])
    clinical_cols_keep = [c for c in clin_merged.columns if c.startswith("overall_survival_")]
    clinical = clin_merged[["_chosen_sample_id"] + clinical_cols_keep].rename(
        columns={"_chosen_sample_id": "sample_id"}
    )
    clinical = clinical.drop_duplicates(subset=["sample_id"]).reset_index(drop=True)

    # Map inferred PAM50 labels to TCGA sample barcodes using both maps:
    # 1) file_uuid -> sample_id (true GDC mapping)
    # 2) column_key -> sample_id (when headers are local keys that look like UUIDs)
    pam50["_mapped"] = pam50["sample_id"].map(file_to_sample) if file_to_sample else pd.Series([pd.NA]*len(pam50))
    if "column_key" in mapping.columns:
        mask = pam50["_mapped"].isna()
        pam50.loc[mask, "_mapped"] = pam50.loc[mask, "sample_id"].map(colkey_to_sample)
    # Apply mapped values where available
    has_map = pam50["_mapped"].notna()
    pam50.loc[has_map, "sample_id"] = pam50.loc[has_map, "_mapped"]
    pam50 = pam50.drop(columns=["_mapped"])

    # Build initial usable sample universe: those with complete survival + appear in mapping (ensures we can later link to counts)
    survival_complete = clinical[["overall_survival_time", "overall_survival_event"]].notna().all(axis=1)
    clinical_surv = clinical[survival_complete].copy()
    # We only keep ones whose root appears in mapping roots for safety
    mapping_roots = set(mapping["sample_root"])    
    clinical_surv["sample_root"] = clinical_surv["sample_id"].str.slice(0,15)
    clinical_subset = clinical_surv[clinical_surv["sample_root"].isin(mapping_roots)].drop(columns=["sample_root"]) 

    # If still empty, fallback to all survival-complete clinical rows
    if clinical_subset.empty:
        clinical_subset = clinical_surv

    pam50_subset = pam50.copy()
    # Filter PAM50 to those in mapping or clinical
    pam50_subset = pam50_subset[pam50_subset["sample_id"].isin(clinical_subset["sample_id"]) | pam50_subset["sample_id"].isin(mapping["sample_id"])]

    print(
        f"[diag] counts_header_cols={len(counts_header)} translated_TCGA={len(translated_set)} clinical_survival_rows={len(clinical_subset)} pam50_rows={len(pam50_subset)}",
        file=sys.stderr,
    )

    meta = clinical_subset.merge(pam50_subset, on="sample_id", how="left")
    # Final selection
    meta_final = meta[["sample_id", "pam50_subtype", "overall_survival_time", "overall_survival_event"]].copy()
    survival_mask = meta_final[["overall_survival_time", "overall_survival_event"]].notna().all(axis=1)
    meta_final = meta_final[survival_mask]
    # Drop duplicates again post-merge
    meta_final = meta_final.drop_duplicates(subset=["sample_id"]).reset_index(drop=True)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_final.to_csv(out_path, index=False)

    print(
        f"Wrote {len(meta_final)} samples with survival (+/- subtype) to {out_path}. Missing subtype for {meta_final['pam50_subtype'].isna().sum()} samples."
    )


if __name__ == "__main__":
    main()
