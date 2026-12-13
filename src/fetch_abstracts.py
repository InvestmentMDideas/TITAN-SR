"""Reconstruct citation text from PubMed with a persistent cache and audit log.

The input label manifest is never modified. Successful batches are committed
to the cache immediately, so an interrupted run can resume without re-fetching
them. Network failures are distinct from PubMed records that genuinely have no
abstract; network failures fail closed unless ``--allow-partial`` is supplied.

Rows whose review has no eligibility-criteria text are excluded by default
(``--missing-criteria``). Criteria text for reviews listed in
``data/manifests/criteria_withheld.csv.gz`` is not distributed; if you supply
it yourself (extra ``--criteria`` files), each passage is checked against the
recorded SHA-256 and the result is written to the audit.
"""

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import sqlite3
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

csv.field_size_limit(10**9)
CACHE_SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CRITERIA_HASHES = ROOT / "data" / "manifests" / "criteria_withheld.csv.gz"
PMID_PATTERN = re.compile(r"[0-9]+")  # ASCII digits only: str.isdigit() also accepts e.g. superscripts


def valid_pmid(value):
    return bool(PMID_PATTERN.fullmatch(value or ""))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def open_text(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="")
    return open(path, encoding="utf-8", errors="replace", newline="")


def fetch_batch(pmids, api_key=None, email=None, retries=5, timeout=90):
    parameters = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "rettype": "abstract",
        "retmode": "xml",
        "tool": "TITAN-SR-reproducibility",
    }
    if api_key:
        parameters["api_key"] = api_key
    if email:
        parameters["email"] = email
    request = urllib.request.Request(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
        data=urllib.parse.urlencode(parameters).encode(),
        headers={"User-Agent": "TITAN-SR-reproducibility/1.0"},
    )
    errors = []
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as exc:  # urllib exposes several unrelated exception classes
            errors.append(f"{type(exc).__name__}: {exc}")
            if attempt + 1 < retries:
                time.sleep(min(8.0, 0.5 * (2**attempt)))
    raise RuntimeError(f"PubMed efetch failed after {retries} attempts: {errors[-1]}")


class PubMedResponseError(RuntimeError):
    """A syntactically valid efetch response that is not a usable result set."""


def _record_from(node, pmid_path, title_paths, abstract_path):
    pmid_node = node.find(pmid_path)
    if pmid_node is None or not (pmid_node.text or "").strip():
        return None, None
    title = ""
    for path in title_paths:
        title_node = node.find(path)
        if title_node is not None:
            title = "".join(title_node.itertext()).strip()
            if title:
                break
    abstract_parts = []
    for abstract_node in node.findall(abstract_path):
        text = "".join(abstract_node.itertext()).strip()
        label = (abstract_node.get("Label") or "").strip()
        if text:
            abstract_parts.append(f"{label}: {text}" if label else text)
    abstract = " ".join(abstract_parts)
    return pmid_node.text.strip(), {
        "title": title,
        "abstract": abstract,
        "status": "ok" if abstract else "no_abstract",
    }


def parse_pubmed_xml(xml_bytes):
    """Parse an efetch PubMed XML response.

    Raises ``PubMedResponseError`` for well-formed responses that are not a
    ``PubmedArticleSet`` or that carry an ``ERROR`` element (for example a
    temporary server error), so they count as a failed batch instead of being
    cached as genuine non-returns. ``PubmedBookArticle`` records are parsed as
    well as ``PubmedArticle``.
    """

    root = ET.fromstring(xml_bytes)
    if root.tag != "PubmedArticleSet":
        detail = " ".join("".join(root.itertext()).split())[:200]
        raise PubMedResponseError(f"unexpected efetch response root <{root.tag}>: {detail!r}")
    errors = [" ".join("".join(node.itertext()).split()) for node in root.iter("ERROR")]
    if errors:
        raise PubMedResponseError(f"efetch response reported an error: {errors[0][:200]!r}")
    records = {}
    for article in root.iter("PubmedArticle"):
        pmid, record = _record_from(
            article,
            ".//MedlineCitation/PMID",
            (".//Article/ArticleTitle",),
            ".//Article/Abstract/AbstractText",
        )
        if pmid:
            records[pmid] = record
    for book in root.iter("PubmedBookArticle"):
        pmid, record = _record_from(
            book,
            ".//BookDocument/PMID",
            (".//BookDocument/ArticleTitle", ".//BookDocument/Book/BookTitle"),
            ".//BookDocument/Abstract/AbstractText",
        )
        if pmid:
            records[pmid] = record
    return records


def connect_cache(path):
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    connection = sqlite3.connect(path)
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version not in (0, CACHE_SCHEMA_VERSION):
        connection.close()
        raise ValueError(f"unsupported PubMed cache schema version {version} in {path}")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS pubmed_records (
            pmid TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            abstract TEXT NOT NULL,
            status TEXT NOT NULL,
            fetched_utc TEXT NOT NULL
        )
        """
    )
    connection.execute(f"PRAGMA user_version = {CACHE_SCHEMA_VERSION}")
    connection.commit()
    return connection


def cache_statuses(connection, pmids):
    statuses = {}
    for start in range(0, len(pmids), 800):
        batch = pmids[start : start + 800]
        placeholders = ",".join("?" for _ in batch)
        query = f"SELECT pmid, status FROM pubmed_records WHERE pmid IN ({placeholders})"
        statuses.update(connection.execute(query, batch).fetchall())
    return statuses


def cached_record_with_time(connection, pmid):
    row = connection.execute(
        "SELECT title, abstract, status, fetched_utc FROM pubmed_records WHERE pmid = ?", (pmid,)
    ).fetchone()
    if row is None:
        return None
    return {"title": row[0], "abstract": row[1], "status": row[2], "fetched_utc": row[3]}


def cached_record(connection, pmid):
    row = connection.execute(
        "SELECT title, abstract, status FROM pubmed_records WHERE pmid = ?", (pmid,)
    ).fetchone()
    if row is None:
        return None
    return {"title": row[0], "abstract": row[1], "status": row[2]}


def upsert_cache(connection, records):
    rows = [
        (
            pmid,
            record.get("title", ""),
            record.get("abstract", ""),
            record["status"],
            record.get("fetched_utc") or datetime.now(timezone.utc).isoformat(),
        )
        for pmid, record in records.items()
    ]
    with connection:
        connection.executemany(
            """
            INSERT INTO pubmed_records (pmid, title, abstract, status, fetched_utc)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(pmid) DO UPDATE SET
                title = excluded.title,
                abstract = excluded.abstract,
                status = excluded.status,
                fetched_utc = excluded.fetched_utc
            """,
            rows,
        )


def save_cache(path, records):
    """Small convenience API used by tests and one-off cache seeding."""

    connection = connect_cache(path)
    try:
        upsert_cache(connection, records)
    finally:
        connection.close()


def save_json_atomic(path, payload):
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.tmp.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def read_rows(path):
    with open_text(path) as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames or [], list(reader)


def criteria_by_review(path):
    """Return {review_id: (text, source)} from one criteria manifest.

    A review listed twice with different text is rejected rather than silently
    resolved to the last row. ``source`` is ``None`` when the file has no
    ``source`` column.
    """

    fields, rows = read_rows(path)
    if "review_id" not in fields:
        raise ValueError("criteria manifest must contain review_id")
    candidates = [name for name in ("eligibility_criteria", "selection_criteria", "criteria") if name in fields]
    if not candidates:
        raise ValueError(
            "criteria manifest must contain eligibility_criteria, selection_criteria, or criteria"
        )
    criteria_column = candidates[0]
    has_source = "source" in fields
    result = {}
    for row in rows:
        review_id = (row.get("review_id") or "").strip()
        if not review_id:
            raise ValueError(f"criteria manifest {path} has a row without review_id")
        text = row.get(criteria_column) or ""
        source = ((row.get("source") or "").strip().lower() or None) if has_source else None
        if review_id in result and result[review_id] != (text, source):
            raise ValueError(f"review {review_id!r} has conflicting criteria rows in {path}")
        result[review_id] = (text, source)
    return result


def merge_criteria(paths):
    """Merge criteria manifests; a review must not carry two different texts or sources.

    Whitespace-only criteria count as missing. Returns ``(texts, sources)``.
    """

    merged = {}
    sources = {}
    for path in paths:
        for review_id, (text, source) in criteria_by_review(path).items():
            if not text.strip():
                continue
            if review_id in merged and merged[review_id] != text:
                raise ValueError(f"review {review_id!r} has different criteria text in two --criteria files")
            if source and sources.get(review_id) and sources[review_id] != source:
                raise ValueError(f"review {review_id!r} is attributed to two sources in --criteria files")
            merged[review_id] = text
            if source:
                sources[review_id] = source
    return merged, sources


def withheld_criteria_hashes(path):
    """Return the withheld-passage hashes, or ``None`` when the manifest is absent."""

    if not path or not os.path.exists(path):
        return None
    _, rows = read_rows(path)
    return {row["review_id"]: row["text_sha256"] for row in rows if row.get("text_sha256")}


def check_withheld_criteria(criteria, hashes):
    if hashes is None:
        return {
            "hash_manifest_available": False,
            "withheld_reviews_supplied": None,
            "withheld_reviews_hash_match": None,
            "withheld_reviews_hash_mismatch": None,
            "withheld_reviews_hash_mismatch_examples": [],
        }
    supplied = sorted(set(criteria) & set(hashes))
    mismatched = [
        review_id
        for review_id in supplied
        if hashlib.sha256(criteria[review_id].encode("utf-8")).hexdigest() != hashes[review_id]
    ]
    return {
        "hash_manifest_available": True,
        "withheld_reviews_supplied": len(supplied),
        "withheld_reviews_hash_match": len(supplied) - len(mismatched),
        "withheld_reviews_hash_mismatch": len(mismatched),
        "withheld_reviews_hash_mismatch_examples": mismatched[:20],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument(
        "--criteria",
        required=True,
        action="append",
        help="criteria manifest; repeat to add criteria you obtained yourself for withheld reviews",
    )
    parser.add_argument(
        "--missing-criteria",
        choices=("exclude", "keep", "error"),
        default="exclude",
        help="rows whose review has no criteria text: exclude (default), keep with empty criteria, or fail",
    )
    parser.add_argument(
        "--criteria-hashes",
        default=None,
        help="withheld-criteria hash manifest used to verify criteria you supply yourself "
        "(default: the released manifest; an explicitly named file must exist)",
    )
    parser.add_argument(
        "--strict-criteria-hashes",
        action="store_true",
        help="fail, writing no CSV, if a supplied withheld passage differs from its recorded hash "
        "or the hash manifest is unavailable (use for reproduction runs)",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--cache",
        default=None,
        help="persistent SQLite cache (default: OUT.pubmed-cache.sqlite3)",
    )
    parser.add_argument("--audit", default=None, help="audit JSON (default: OUT.audit.json)")
    parser.add_argument("--batch", type=int, default=200)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument(
        "--missing-abstract",
        choices=("exclude", "keep", "error"),
        default="exclude",
        help="handling for successfully fetched PubMed records with no abstract",
    )
    parser.add_argument(
        "--refresh-missing",
        action="store_true",
        help="retry cached PubMed IDs whose prior status was not_returned",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="write rows available from cache/successful batches despite failed network batches",
    )
    args = parser.parse_args()
    if not 1 <= args.batch <= 200:
        parser.error("--batch must be between 1 and 200")
    if args.retries < 1:
        parser.error("--retries must be positive")
    if args.criteria_hashes is not None and not os.path.exists(args.criteria_hashes):
        parser.error(f"--criteria-hashes file not found: {args.criteria_hashes}")

    cache_path = args.cache or f"{args.out}.pubmed-cache.sqlite3"
    audit_path = args.audit or f"{args.out}.audit.json"
    fields, label_rows = read_rows(args.labels)
    required = {"review_id", "candidate_pmid", "label"}
    if missing := required.difference(fields):
        parser.error(f"labels manifest is missing columns: {sorted(missing)}")
    criteria, criteria_sources = merge_criteria(args.criteria)
    label_sources = {}
    for row in label_rows:
        review_id = row["review_id"]
        source = (row.get("source") or "").strip().lower()
        if label_sources.setdefault(review_id, source) != source:
            raise ValueError(
                f"review_id {review_id!r} occurs under two sources in the labels manifest; "
                "criteria are joined on review_id and would be ambiguous"
            )
        expected = criteria_sources.get(review_id)
        if source and expected and source != expected:
            raise ValueError(
                f"criteria for review {review_id!r} belong to source {expected!r}, "
                f"but its label rows are source {source!r}"
            )
    hashes_path = args.criteria_hashes or str(DEFAULT_CRITERIA_HASHES)
    hashes = withheld_criteria_hashes(hashes_path)
    withheld_check = check_withheld_criteria(criteria, hashes)
    if hashes is None:
        print("warning: withheld-criteria hash manifest not found; supplied passages are unverified", flush=True)
    if withheld_check["withheld_reviews_hash_mismatch"]:
        print(
            f"warning: {withheld_check['withheld_reviews_hash_mismatch']} supplied criteria passages differ "
            "from the recorded text (see audit)",
            flush=True,
        )
    cache_connection = connect_cache(cache_path)

    pmids = sorted(
        {
            (row.get("candidate_pmid") or "").strip()
            for row in label_rows
            if valid_pmid((row.get("candidate_pmid") or "").strip())
            and (args.missing_criteria == "keep" or row["review_id"] in criteria)
        },
        key=int,
    )
    statuses = cache_statuses(cache_connection, pmids)
    initially_cached = {
        pmid
        for pmid in pmids
        if pmid in statuses and not (args.refresh_missing and statuses[pmid] == "not_returned")
    }
    pending = [pmid for pmid in pmids if pmid not in initially_cached]
    failed_batches = []
    api_key = os.environ.get("NCBI_API_KEY")
    email = os.environ.get("NCBI_EMAIL")
    request_interval = 0.11 if api_key else 0.35

    for start in range(0, len(pending), args.batch):
        batch = pending[start : start + args.batch]
        try:
            parsed = parse_pubmed_xml(
                fetch_batch(
                    batch,
                    api_key=api_key,
                    email=email,
                    retries=args.retries,
                    timeout=args.timeout,
                )
            )
            unexpected = set(parsed).difference(batch)
            if unexpected:
                raise ValueError(f"PubMed returned unexpected PMIDs: {sorted(unexpected)[:5]}")
            fetched_at = datetime.now(timezone.utc).isoformat()
            batch_records = {}
            for pmid in batch:
                record = parsed.get(
                    pmid,
                    {"title": "", "abstract": "", "status": "not_returned"},
                )
                record["fetched_utc"] = fetched_at
                batch_records[pmid] = record
            upsert_cache(cache_connection, batch_records)
            statuses.update({pmid: record["status"] for pmid, record in batch_records.items()})
        except Exception as exc:
            failed_batches.append(
                {
                    "first_pmid": batch[0],
                    "last_pmid": batch[-1],
                    "n_pmids": len(batch),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        completed = min(start + len(batch), len(pending))
        print(f"fetched/resolved {completed}/{len(pending)} uncached PMIDs", flush=True)
        if start + args.batch < len(pending):
            time.sleep(request_interval)

    output_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    temporary_output = f"{output_path}.tmp.{os.getpid()}"
    output_fields = [
        "review_id",
        "candidate_pmid",
        "criteria",
        "title",
        "abstract",
        "label",
        "source",
    ]
    output_count = 0
    excluded = Counter()
    excluded_positive = Counter()
    used_fetch_times = []
    output_label_counts = Counter()

    def exclude(reason, row):
        excluded[reason] += 1
        if (row.get("label") or "").strip() in ("1", "1.0"):
            excluded_positive[reason] += 1

    missing_criteria_reviews = set()
    with open(temporary_output, "w", encoding="utf-8", newline="") as output_handle:
        writer = csv.DictWriter(output_handle, fieldnames=output_fields)
        writer.writeheader()
        for row in label_rows:
            review_id = row["review_id"]
            if review_id not in criteria:
                missing_criteria_reviews.add(review_id)
                if args.missing_criteria == "exclude":
                    exclude("missing_criteria", row)
                    continue
                if args.missing_criteria == "error":
                    exclude("missing_criteria_error", row)
                    continue
            pmid = (row.get("candidate_pmid") or "").strip()
            if not valid_pmid(pmid):
                exclude("invalid_or_missing_pmid", row)
                continue
            record = cached_record_with_time(cache_connection, pmid)
            if record is None:
                exclude("unavailable_after_fetch_failure", row)
                continue
            if record.get("status") == "not_returned":
                exclude("not_returned_by_pubmed", row)
                continue
            if not record.get("abstract"):
                if args.missing_abstract == "error":
                    exclude("missing_abstract_error", row)
                    continue
                if args.missing_abstract == "exclude":
                    exclude("no_abstract", row)
                    continue
            label = (row.get("label") or "").strip()
            if label not in ("0", "1", "0.0", "1.0"):
                raise ValueError(f"invalid binary label {label!r} for PMID {pmid}")
            writer.writerow(
                {
                    "review_id": review_id,
                    "candidate_pmid": pmid,
                    "criteria": criteria.get(review_id, ""),
                    "title": record.get("title", ""),
                    "abstract": record.get("abstract", ""),
                    "label": str(int(float(label))),
                    "source": row.get("source", ""),
                }
            )
            output_count += 1
            output_label_counts[str(int(float(label)))] += 1
            if record.get("fetched_utc"):
                used_fetch_times.append(record["fetched_utc"])

    requested_status = Counter(statuses[pmid] for pmid in pmids if pmid in statuses)
    fatal_reasons = []
    if failed_batches and not args.allow_partial:
        fatal_reasons.append(f"{len(failed_batches)} PubMed batch(es) failed")
    if excluded["missing_criteria_error"]:
        fatal_reasons.append(
            f"{excluded['missing_criteria_error']} rows have no criteria under --missing-criteria error"
        )
    if args.strict_criteria_hashes and hashes is None:
        fatal_reasons.append("withheld-criteria hash manifest unavailable under --strict-criteria-hashes")
    if args.strict_criteria_hashes and withheld_check["withheld_reviews_hash_mismatch"]:
        fatal_reasons.append(
            f"{withheld_check['withheld_reviews_hash_mismatch']} supplied criteria passages differ from "
            "their recorded hash under --strict-criteria-hashes"
        )
    if excluded["missing_abstract_error"]:
        fatal_reasons.append(
            f"{excluded['missing_abstract_error']} rows have no abstract under --missing-abstract error"
        )
    audit = {
        "schema_version": 2,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {"labels": args.labels, "criteria": args.criteria},
        "input_sha256": {
            "labels": sha256_file(args.labels),
            "criteria": [sha256_file(path) for path in args.criteria],
            "criteria_hashes": sha256_file(hashes_path) if hashes is not None else None,
        },
        "output_sha256": None if fatal_reasons else sha256_file(temporary_output),
        "retrieval_utc_range": [min(used_fetch_times), max(used_fetch_times)] if used_fetch_times else None,
        "outputs": {"csv": args.out, "cache": cache_path, "audit": audit_path},
        "input_rows": len(label_rows),
        "unique_valid_pmids": len(pmids),
        "cache_hits_at_start": len(initially_cached),
        "pmids_requested_this_run": len(pending),
        "requested_pmid_status": dict(sorted(requested_status.items())),
        "output_rows": output_count,
        "output_rows_by_label": dict(sorted(output_label_counts.items())),
        "excluded_rows_by_reason": dict(sorted(excluded.items())),
        "excluded_positive_rows_by_reason": {reason: excluded_positive[reason] for reason in sorted(excluded)},
        "strict_criteria_hashes": args.strict_criteria_hashes,
        "missing_criteria_policy": args.missing_criteria,
        "withheld_criteria_check": withheld_check,
        "reviews_missing_criteria": len(missing_criteria_reviews),
        "reviews_missing_criteria_examples": sorted(missing_criteria_reviews)[:20],
        "failed_batches": failed_batches,
        "allow_partial": args.allow_partial,
        "missing_abstract_policy": args.missing_abstract,
        "output_committed": not fatal_reasons,
        "fatal_reasons": fatal_reasons,
    }
    save_json_atomic(audit_path, audit)
    cache_connection.close()

    if fatal_reasons:
        os.remove(temporary_output)
        raise SystemExit("; ".join(fatal_reasons) + f"; see audit: {audit_path}")

    os.replace(temporary_output, output_path)
    print(
        f"wrote {output_count} rows -> {args.out}; cache={cache_path}; audit={audit_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
