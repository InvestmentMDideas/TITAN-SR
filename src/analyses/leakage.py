"""Citation-title overlap and a within-review positive-control analysis.

Inputs are an inference ``scores.json`` (including ``titles``) and a JSON list
of training titles. Equal scores receive the same average percentile so the
analysis is deterministic under row reordering.

Titles are compared after Unicode normalization that keeps letters and digits
in every script, so "alpha" and "gamma" written as Greek letters stay distinct. A
title that is missing or normalizes to fewer than ten characters cannot be
matched; such records are reported separately and are counted as neither seen
nor unseen.

Two estimands are reported. The pooled seen/unseen medians use every positive
with a matchable title, so they can reflect differences between reviews. The
paired difference uses only reviews containing both seen and unseen positives.
The number of contributing reviews is printed for each.
"""

import argparse
import json
import re
import unicodedata

import numpy as np


def normalize_title(title):
    value = unicodedata.normalize("NFKC", title or "").casefold()
    value = re.sub(r"[\W_]+", " ", value).strip()
    return value if len(value) >= 10 else None


def validated_labels(review_id, labels, n):
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != n:
        raise ValueError(f"review {review_id!r} has mismatched labels, scores, and titles")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError(f"review {review_id!r} has labels that are not binary 0/1")
    return labels.astype(int)


def average_percentiles(scores):
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    if len(scores) <= 1:
        return np.ones(len(scores), dtype=float)
    unique, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    starts = np.cumsum(counts) - counts
    average_zero_based_rank = starts + (counts - 1) / 2
    return average_zero_based_rank[inverse] / (len(scores) - 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--train_titles", required=True, help="JSON list of training titles")
    args = parser.parse_args()

    with open(args.scores, encoding="utf-8") as handle:
        predictions = json.load(handle)
    with open(args.train_titles, encoding="utf-8") as handle:
        normalized = [normalize_title(value) for value in json.load(handle)]
    training_titles = {value for value in normalized if value is not None}

    seen_percentiles = []
    unseen_percentiles = []
    per_review = []
    pooled_reviews = set()
    n_overlap = n_total = n_overlap_positive = n_positive = 0
    n_unmatchable = n_unmatchable_positive = 0
    for review_id, review in predictions.items():
        scores = np.asarray(review["score"], dtype=float)
        if "titles" not in review:
            raise ValueError(
                f"review {review_id!r} has no titles; regenerate scores with src/inference.py"
            )
        titles = review["titles"]
        if len(scores) != len(titles):
            raise ValueError(f"review {review_id!r} has mismatched labels, scores, and titles")
        labels = validated_labels(review_id, review["labels"], len(scores))
        normalized_titles = [normalize_title(title) for title in titles]
        matchable = np.asarray([value is not None for value in normalized_titles], dtype=bool)
        overlap = np.asarray([value is not None and value in training_titles for value in normalized_titles], dtype=bool)
        included = labels == 1
        n_total += len(labels)
        n_overlap += int(overlap.sum())
        n_positive += int(included.sum())
        n_overlap_positive += int((included & overlap).sum())
        n_unmatchable += int((~matchable).sum())
        n_unmatchable_positive += int((included & ~matchable).sum())

        percentile = average_percentiles(scores)
        seen = included & overlap
        unseen = included & matchable & ~overlap
        if seen.sum() and unseen.sum():
            per_review.append(float(np.median(percentile[seen]) - np.median(percentile[unseen])))
        if seen.sum() or unseen.sum():
            pooled_reviews.add(review_id)
        seen_percentiles.extend(percentile[seen].tolist())
        unseen_percentiles.extend(percentile[unseen].tolist())

    print(
        f"overlap records {n_overlap}/{n_total} ({100 * n_overlap / max(n_total, 1):.1f}%); "
        f"overlap-includes {n_overlap_positive}/{n_positive} "
        f"({100 * n_overlap_positive / max(n_positive, 1):.1f}%)"
    )
    print(
        f"unmatchable titles (missing or <10 normalized characters; neither seen nor unseen): "
        f"{n_unmatchable} records, {n_unmatchable_positive} includes"
    )
    if seen_percentiles and unseen_percentiles and per_review:
        print(
            f"positive control: pooled seen include median pctile {np.median(seen_percentiles):.3f} "
            f"vs unseen {np.median(unseen_percentiles):.3f} ({len(pooled_reviews)} contributing reviews; "
            f"between-review composition can affect this); paired review-level median diff "
            f"{np.median(per_review):+.3f} ({len(per_review)} reviews with both seen and unseen includes; "
            f">0 would be consistent with memorization)"
        )
    else:
        print("positive control unavailable: no review contains both seen and unseen includes")


if __name__ == "__main__":
    main()
