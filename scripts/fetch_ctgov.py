"""Download clinical trial documents (protocols, SAPs, ICFs) + registry ground truth from ClinicalTrials.gov.

Usage:
    python scripts/fetch_ctgov.py --n 40 --types Prot SAP ICF --max-mb 8
    python scripts/fetch_ctgov.py --n 20 --condition "breast cancer"

Outputs:
    data/raw/ctgov/<NCTID>_<file>.pdf
    data/raw/ctgov/ground_truth.jsonl   (one line per downloaded document, registry metadata as ground truth)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "ctgov"
API = "https://clinicaltrials.gov/api/v2/studies"
CDN = "https://cdn.clinicaltrials.gov/large-docs/{suffix}/{nct}/{filename}"
FIELDS = ",".join(["NCTId", "BriefTitle", "OfficialTitle", "LeadSponsorName", "Phase", "Condition",
                   "InterventionName", "PrimaryOutcomeMeasure", "SecondaryOutcomeMeasure", "EnrollmentCount",
                   "DesignAllocation", "DesignMasking", "LargeDocumentModule"])
TYPE_TO_DOC = {"Prot": "protocol", "SAP": "sap", "ICF": "icf", "Prot_SAP": "protocol", "Prot_ICF": "protocol",
               "Prot_SAP_ICF": "protocol"}
HEADERS = {"User-Agent": "clinready-research-client/0.1"}


def ground_truth(study: dict, doc: dict) -> dict:
    """Registry metadata of one study/document, used as ground truth."""
    ps = study.get("protocolSection", {})
    ident = ps.get("identificationModule", {})
    design = ps.get("designModule", {})
    phases = design.get("phases") or []
    phase = "/".join(phases) if phases else None
    return {
        "nct_id": ident.get("nctId"),
        "title": ident.get("officialTitle") or ident.get("briefTitle"),
        "brief_title": ident.get("briefTitle"),
        "sponsor": ps.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name"),
        "phase": phase,
        "conditions": ps.get("conditionsModule", {}).get("conditions", []),
        "interventions": [i.get("name") for i in ps.get("armsInterventionsModule", {}).get("interventions", [])],
        "primary_endpoints": [o.get("measure") for o in ps.get("outcomesModule", {}).get("primaryOutcomes", [])],
        "secondary_endpoints": [o.get("measure") for o in ps.get("outcomesModule", {}).get("secondaryOutcomes", [])],
        "target_enrollment": design.get("enrollmentInfo", {}).get("count"),
        "doc_type": TYPE_TO_DOC.get(doc.get("typeAbbrev"), "other"),
        "doc_type_abbrev": doc.get("typeAbbrev"),
        "doc_label": doc.get("label"),
        "document_date": doc.get("date"),
        "source_filename": doc.get("filename"),
    }


def main() -> int:
    """Download documents and append their ground truth to ground_truth.jsonl."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="number of documents to download")
    ap.add_argument("--types", nargs="+", default=["Prot", "SAP", "ICF", "Prot_SAP"],
                    help="document type abbreviations to keep")
    ap.add_argument("--condition", default=None, help="optional condition filter, e.g. 'diabetes'")
    ap.add_argument("--max-mb", type=float, default=8.0, help="skip documents larger than this")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gt_path = out / "ground_truth.jsonl"
    have = set()
    if gt_path.exists():
        for line in gt_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            have.add(rec["local_file"])

    params = {"filter.advanced": "AREA[LargeDocHasProtocol]true OR AREA[LargeDocHasSAP]true OR AREA[LargeDocHasICF]true",
              "pageSize": 50, "fields": FIELDS, "sort": "LastUpdatePostDate:desc"}
    if args.condition:
        params["query.cond"] = args.condition

    downloaded, token = 0, None
    with open(gt_path, "a", encoding="utf-8") as gt:
        while downloaded < args.n:
            if token:
                params["pageToken"] = token
            r = requests.get(API, params=params, headers=HEADERS, timeout=60)
            r.raise_for_status()
            payload = r.json()
            for study in payload.get("studies", []):
                nct = study["protocolSection"]["identificationModule"]["nctId"]
                docs = study.get("documentSection", {}).get("largeDocumentModule", {}).get("largeDocs", [])
                for doc in docs:
                    if doc.get("typeAbbrev") not in args.types or (doc.get("size") or 0) > args.max_mb * 1e6:
                        continue
                    local = f"{nct}_{doc['filename']}"
                    if local in have:
                        continue
                    url = CDN.format(suffix=nct[-2:], nct=nct, filename=doc["filename"])
                    try:
                        resp = requests.get(url, headers=HEADERS, timeout=120)
                        resp.raise_for_status()
                    except requests.RequestException as exc:
                        print(f"  ! {nct} {doc['filename']}: {exc}", file=sys.stderr)
                        continue
                    (out / local).write_bytes(resp.content)
                    rec = ground_truth(study, doc)
                    rec["local_file"] = local
                    gt.write(json.dumps(rec) + "\n")
                    gt.flush()
                    have.add(local)
                    downloaded += 1
                    print(f"[{downloaded}/{args.n}] {local} ({len(resp.content) / 1e6:.1f} MB) - {rec['doc_type']}")
                    time.sleep(0.3)
                    if downloaded >= args.n:
                        break
                if downloaded >= args.n:
                    break
            token = payload.get("nextPageToken")
            if not token:
                break
    print(f"Done. {downloaded} new documents in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
