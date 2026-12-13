"""Score citations with a local TITAN-SR weighted ensemble.

Every run writes a provenance sidecar (``OUT.provenance.json``) recording the
ensemble variant, normalized weights, max_length, the SHA-256 of the input and
of every file in each member directory, and the positive-class index used.
``--verify-reference-hashes`` checks each member's ``model.safetensors``
against ``reference_sha256`` and, where the config lists them, every other file
in ``reference_files``; files without a reference hash are reported as
unverified rather than silently trusted.
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForSequenceClassification, AutoTokenizer

csv.field_size_limit(10**9)


def num_labels(path):
    safetensor_files = glob.glob(os.path.join(path, "*.safetensors"))
    if not safetensor_files:
        return 1
    with safe_open(safetensor_files[0], framework="pt") as handle:
        for key in handle.keys():
            if key.endswith("classifier.weight"):
                return handle.get_slice(key).get_shape()[0]
    return 1


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_hashes(path):
    """SHA-256 of every regular file in a member directory, keyed by relative path."""

    hashes = {}
    for root, _, files in os.walk(path):
        for name in files:
            full = os.path.join(root, name)
            hashes[os.path.relpath(full, path)] = sha256_file(full)
    return dict(sorted(hashes.items()))


def verify_reference_hash(path, expected):
    model_files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if len(model_files) != 1:
        raise ValueError(
            f"hash verification expects exactly one .safetensors file in {path}; found {len(model_files)}"
        )
    actual = sha256_file(model_files[0])
    if actual.lower() != expected.lower():
        raise ValueError(
            f"reference weight hash mismatch for {model_files[0]}: expected {expected}, got {actual}"
        )


def verify_reference_files(path, member, hashes):
    """Verify weights plus any ``reference_files``; return the files left unverified."""

    verify_reference_hash(path, member["reference_sha256"])
    model_file = os.path.basename(sorted(glob.glob(os.path.join(path, "*.safetensors")))[0])
    expected_files = member.get("reference_files") or {}
    for name, expected in expected_files.items():
        actual = hashes.get(name)
        if actual is None:
            raise ValueError(f"member {member['name']!r} is missing reference file {name!r}")
        if actual.lower() != expected.lower():
            raise ValueError(f"reference hash mismatch for {member['name']}/{name}: expected {expected}, got {actual}")
    return sorted(set(hashes) - set(expected_files) - {model_file})


def positive_class_index(width, member):
    """Column of the logits that scores inclusion. Only binary heads are accepted."""

    if width == 1:
        return None  # single-logit sigmoid head, as produced by src/train.py
    if width != 2:
        raise ValueError(
            f"member {member['name']!r} has a {width}-class head; only a single-logit or two-class head is supported"
        )
    index = member.get("positive_class_index", 1)
    if index not in (0, 1):
        raise ValueError(f"member {member['name']!r} has invalid positive_class_index {index!r}")
    return index


def select_ensemble(config, variant="primary"):
    """Select the primary ensemble or a named nested sensitivity variant."""

    if variant in (None, "", "primary"):
        selected = dict(config)
    else:
        if variant not in config or not isinstance(config[variant], dict):
            available = ["primary"] + [
                key for key, value in config.items() if isinstance(value, dict) and "members" in value
            ]
            raise ValueError(f"unknown ensemble variant {variant!r}; choose from {available}")
        selected = dict(config)
        selected.update(config[variant])
        selected["variant"] = variant

    members = selected.get("members")
    if not isinstance(members, list) or not members:
        raise ValueError("selected ensemble must contain a non-empty members list")
    names = [member.get("name") for member in members]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("ensemble member names must be present and unique")
    weights = np.asarray([member.get("weight") for member in members], dtype=float)
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("ensemble weights must be finite and positive")
    selected["weights"] = (weights / weights.sum()).tolist()
    return selected


def load_reviews(path, columns, allow_blank_criteria=False, id_column=None):
    try:
        review_col, criteria_col, title_col, abstract_col, label_col = columns.split(",")
    except ValueError as exc:
        raise ValueError("--cols must contain review_id,criteria,title,abstract,label") from exc

    reviews = {}
    with open(path, encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {
            col
            for col in (review_col, criteria_col, title_col, abstract_col, label_col)
            if col not in (reader.fieldnames or [])
        }
        if missing:
            raise ValueError(f"input is missing required columns: {sorted(missing)}")
        fields = reader.fieldnames or []
        if id_column is None:
            id_column = next((name for name in ("row_id", "candidate_pmid") if name in fields), None)
        elif id_column not in fields:
            raise ValueError(f"input has no record id column {id_column!r}")
        for row_number, row in enumerate(reader, start=2):
            review_id = (row.get(review_col) or "").strip()
            if not review_id:
                raise ValueError(f"empty review id at row {row_number}")
            label_text = (row.get(label_col) or "").strip()
            if label_text not in ("0", "1", "0.0", "1.0"):
                raise ValueError(f"invalid binary label {label_text!r} at row {row_number}")
            criteria = row.get(criteria_col, "") or ""
            title = row.get(title_col, "") or ""
            abstract = row.get(abstract_col, "") or ""
            if not criteria.strip() and not allow_blank_criteria:
                raise ValueError(
                    f"blank eligibility criteria for review {review_id!r} at row {row_number} "
                    "(pass --allow-blank-criteria for an explicit no-criteria run)"
                )
            if not (title.strip() or abstract.strip()):
                raise ValueError(f"row {row_number} has neither a title nor an abstract")
            review = reviews.setdefault(
                review_id,
                {"criteria": criteria, "texts": [], "titles": [], "labels": [], "ids": []},
            )
            if review["criteria"] != criteria:
                raise ValueError(f"review {review_id!r} has inconsistent eligibility criteria")
            review["texts"].append(f"{title}. {abstract}".strip())
            review["titles"].append(title)
            review["labels"].append(int(float(label_text)))
            review["ids"].append((row.get(id_column) or "").strip() if id_column else None)
    return reviews, id_column


@torch.no_grad()
def score(tokenizer, model, criteria, texts, max_length, device, batch_size=64, positive_index=1):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    output = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        encoded = tokenizer(
            [criteria] * len(chunk),
            chunk,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt",
        ).to(device)
        logits = model(**encoded).logits
        if logits.shape[-1] == 2:
            probabilities = torch.softmax(logits, dim=-1)[:, positive_index]
        elif logits.shape[-1] == 1:
            probabilities = torch.sigmoid(logits.squeeze(-1))
        else:
            raise ValueError(f"expected a binary head, got logits of width {logits.shape[-1]}")
        output.extend(probabilities.float().cpu().tolist())
    return np.asarray(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--variant",
        default="primary",
        help="primary, or a named nested ensemble block such as sensitivity_two_model_50_50",
    )
    parser.add_argument(
        "--models",
        required=True,
        help="directory containing one subdirectory per selected member, named by member 'name'",
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cols", default="review_id,criteria,title,abstract,label")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--allow-blank-criteria",
        action="store_true",
        help="score rows with empty eligibility criteria (an explicit no-criteria run); rejected by default",
    )
    parser.add_argument(
        "--id-col",
        default=None,
        help="record identifier column copied to the output (default: row_id, else candidate_pmid)",
    )
    parser.add_argument("--provenance", default=None, help="provenance sidecar (default: OUT.provenance.json)")
    parser.add_argument(
        "--verify-reference-hashes",
        action="store_true",
        help="verify model.safetensors against reference_sha256 values in the selected config",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    # Validate the input before loading any model.
    reviews, id_column = load_reviews(args.input, args.cols, args.allow_blank_criteria, args.id_col)

    with open(args.config, encoding="utf-8") as handle:
        config = select_ensemble(json.load(handle), args.variant)
    max_length = config.get("max_length", 512)
    weights = np.asarray(config["weights"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    members = []
    member_provenance = []
    for member in config["members"]:
        path = os.path.join(args.models, member["name"])
        if not os.path.isdir(path):
            raise FileNotFoundError(f"missing ensemble member directory: {path}")
        hashes = artifact_hashes(path)
        unverified = None
        if args.verify_reference_hashes:
            if not member.get("reference_sha256"):
                raise ValueError(f"member {member['name']!r} has no reference_sha256")
            unverified = verify_reference_files(path, member, hashes)
            if unverified:
                print(
                    f"warning: {member['name']}: no reference hash for {unverified}; "
                    "only the listed files are verified",
                    file=sys.stderr,
                )
        width = num_labels(path)
        positive_index = positive_class_index(width, member)
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=width).to(device).eval()
        members.append((tokenizer, model, positive_index))
        member_provenance.append(
            {
                "name": member["name"],
                "base": member.get("base"),
                "head_width": width,
                "positive_class_index": positive_index,
                "file_sha256": hashes,
                "reference_verified": bool(args.verify_reference_hashes),
                "files_without_reference_hash": unverified,
            }
        )

    result = {}
    for review_id, review in reviews.items():
        predictions = [
            score(
                tokenizer,
                model,
                review["criteria"],
                review["texts"],
                max_length,
                device,
                args.batch_size,
                positive_index if positive_index is not None else 1,
            )
            for tokenizer, model, positive_index in members
        ]
        result[review_id] = {
            "labels": review["labels"],
            "score": np.average(np.stack(predictions), axis=0, weights=weights).tolist(),
            "titles": review["titles"],
        }
        if id_column:
            result[review_id]["ids"] = review["ids"]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle)
        handle.write("\n")
    provenance_path = args.provenance or f"{args.out}.provenance.json"
    provenance = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "variant": args.variant,
        "config": args.config,
        "config_sha256": sha256_file(args.config),
        "member_names": [member["name"] for member in config["members"]],
        "normalized_weights": config["weights"],
        "max_length": max_length,
        "input": args.input,
        "input_sha256": sha256_file(args.input),
        "record_id_column": id_column,
        "allow_blank_criteria": args.allow_blank_criteria,
        "output": args.out,
        "output_sha256": sha256_file(args.out),
        "members": member_provenance,
        "torch": torch.__version__,
        "device": device,
    }
    with open(provenance_path, "w", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2)
        handle.write("\n")
    print(f"scored {len(result)} reviews with variant {args.variant!r} -> {args.out}; provenance: {provenance_path}")


if __name__ == "__main__":
    main()
