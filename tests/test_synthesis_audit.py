"""Regression tests for the second Synthesis audit (Mahmood Ahmad, December 2026).

Each test reproduces one reported input and checks the corrected behaviour.
"""

import csv
import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evaluate  # noqa: E402
import fetch_abstracts  # noqa: E402
import llm_benchmark  # noqa: E402
import materialize_splits  # noqa: E402
from analyses import leakage, lock_threshold  # noqa: E402


def write_csv(path, fieldnames, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class ChatbotBenchmarkTests(unittest.TestCase):
    def benchmark_csv(self, directory, rows):
        path = Path(directory) / "in.csv"
        write_csv(path, ["review_id", "criteria", "title", "abstract", "label"], rows)
        return path

    def test_missing_and_fractional_labels_are_rejected(self):
        for bad in ("", "0.5", "1.9"):
            with tempfile.TemporaryDirectory() as directory:
                path = self.benchmark_csv(
                    directory,
                    [{"review_id": "r", "criteria": "RCT", "title": "t", "abstract": "a", "label": bad}],
                )
                with self.assertRaisesRegex(ValueError, "invalid binary label"):
                    llm_benchmark.load_reviews(path, "review_id,criteria,title,abstract,label")

    def test_inconsistent_criteria_within_a_review_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.benchmark_csv(
                directory,
                [
                    {"review_id": "r", "criteria": "RCT", "title": "t", "abstract": "a", "label": "1"},
                    {"review_id": "r", "criteria": "Cohort", "title": "u", "abstract": "b", "label": "0"},
                ],
            )
            with self.assertRaisesRegex(ValueError, "inconsistent eligibility criteria"):
                llm_benchmark.load_reviews(path, "review_id,criteria,title,abstract,label")

    def test_out_of_range_confidence_is_an_invalid_response(self):
        for content in ('{"decision":"INCLUDE","confidence":1.2}', '{"decision":"EXCLUDE","confidence":-0.1}',
                        '{"decision":"MAYBE","confidence":0.5}', '{"decision":"INCLUDE"}', "no json"):
            with self.assertRaises(llm_benchmark.InvalidResponse):
                llm_benchmark.parse_response(content)
        self.assertEqual(llm_benchmark.parse_response('{"decision":"include","confidence":0.8}'), ("INCLUDE", 0.8))
        with self.assertRaises(ValueError):
            llm_benchmark.rank_score("INCLUDE", 1.2)
        self.assertAlmostEqual(llm_benchmark.rank_score("EXCLUDE", 0.8), 0.2)

    def test_exhausted_retries_are_failures_not_neutral_scores(self):
        with mock.patch.dict("os.environ", {"OPENAI_API_KEY": "test"}), \
                mock.patch.object(llm_benchmark.urllib.request, "urlopen", side_effect=OSError("down")), \
                mock.patch.object(llm_benchmark.time, "sleep"):
            result = llm_benchmark.call("openai", "RCT", "t", "a", attempts=2)
        self.assertIn("error", result)
        self.assertNotIn("confidence", result)

    def test_failed_rows_are_recorded_and_rejected_by_the_evaluator(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.benchmark_csv(
                directory,
                [
                    {"review_id": "r", "criteria": "RCT", "title": "t1", "abstract": "a", "label": "1"},
                    {"review_id": "r", "criteria": "RCT", "title": "t2", "abstract": "a", "label": "0"},
                ],
            )
            out = Path(directory) / "scores.json"
            replies = iter([{"decision": "INCLUDE", "confidence": 0.9}, {"error": "request_error: down"}])
            argv = ["llm_benchmark.py", "--provider", "openai", "--input", str(path), "--out", str(out)]
            with mock.patch.object(llm_benchmark, "call", side_effect=lambda *a, **k: next(replies)), \
                    mock.patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit):
                    llm_benchmark.main()
            scores = json.loads(out.read_text())
            audit = json.loads(Path(f"{out}.audit.json").read_text())
        self.assertEqual(scores["r"]["score"], [0.9, None])
        self.assertEqual(scores["r"]["failed_rows"], [1])
        self.assertEqual(audit["failed_calls"], 1)
        with self.assertRaisesRegex(ValueError, "null"):
            evaluate.evaluate(scores, bootstrap=10)


class EvaluatorTests(unittest.TestCase):
    def test_out_of_range_scores_are_rejected(self):
        for bad in ([1.2, 0.1, 0.5], [-0.2, 0.1, 0.5]):
            with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
                evaluate.evaluate({"r": {"labels": [1, 1, 0], "score": bad}}, bootstrap=10)
            with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
                lock_threshold.holdout_counts({"r": {"labels": [1, 1, 0], "score": bad}}, 0.5)

    def test_per_review_metrics_keep_achieved_recall_and_threshold(self):
        result = evaluate.evaluate(
            {"r": {"labels": [1, 1, 0, 0], "score": [0.9, 0.5, 0.5, 0.1]}}, bootstrap=10
        )
        row = result["per_review"][0]
        self.assertEqual(row["achieved_recall_at_95_target"], 1.0)
        self.assertEqual(row["threshold_at_95_target"], 0.5)
        self.assertEqual(row["screened_at_99_target"], 3)


class LockThresholdTests(unittest.TestCase):
    def test_threshold_is_reported_at_full_precision(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data = {"r": {"labels": [1, 1, 0], "score": [0.9, 0.12345651, 0.1]}}
            (directory / "v.json").write_text(json.dumps(data))
            (directory / "h.json").write_text(json.dumps({**data, "z": {"labels": [0, 0], "score": [0.2, 0.3]}}))
            completed = subprocess.run(
                [sys.executable, str(ROOT / "src" / "analyses" / "lock_threshold.py"),
                 "--val_scores", str(directory / "v.json"), "--holdout_scores", str(directory / "h.json"),
                 "--target_recall", "1.0", "--bootstrap", "10", "--out", str(directory / "o.json")],
                check=True, capture_output=True, text=True,
            )
            result = json.loads((directory / "o.json").read_text())
        self.assertIn("tau=0.12345651", completed.stdout)
        self.assertEqual(result["threshold"], 0.12345651)
        self.assertEqual(result["holdout_reviews"], {"total": 2, "evaluable_for_recall": 1, "zero_positive": 1})
        self.assertIn("1 without positives", completed.stdout)


class LeakageTests(unittest.TestCase):
    def test_non_ascii_titles_stay_distinct(self):
        self.assertNotEqual(
            leakage.normalize_title("Treatment α versus β in adults"),
            leakage.normalize_title("Treatment γ versus δ in adults"),
        )
        self.assertEqual(leakage.normalize_title("Short"), None)

    def test_non_binary_labels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "not binary"):
            leakage.validated_labels("r", [1, 2], 2)

    def test_unmatchable_titles_are_reported_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            scores = {"r": {"labels": [1, 1, 1, 0], "score": [0.9, 0.8, 0.7, 0.1],
                            "titles": ["A long training title here", "An unseen long title", "", "Another title x"]}}
            (directory / "s.json").write_text(json.dumps(scores))
            (directory / "t.json").write_text(json.dumps(["A long training title here"]))
            completed = subprocess.run(
                [sys.executable, str(ROOT / "src" / "analyses" / "leakage.py"),
                 "--scores", str(directory / "s.json"), "--train_titles", str(directory / "t.json")],
                check=True, capture_output=True, text=True,
            )
        self.assertIn("unmatchable titles", completed.stdout)
        self.assertIn("1 records, 1 includes", completed.stdout)
        self.assertIn("1 reviews with both seen and unseen", completed.stdout)


class FetchAbstractTests(unittest.TestCase):
    def test_conflicting_rows_within_one_criteria_file_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "c.csv"
            write_csv(path, ["review_id", "eligibility_criteria"],
                      [{"review_id": "r", "eligibility_criteria": "RCT"},
                       {"review_id": "r", "eligibility_criteria": "Cohort"}])
            with self.assertRaisesRegex(ValueError, "conflicting criteria rows"):
                fetch_abstracts.merge_criteria([path])

    def test_whitespace_only_criteria_count_as_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "c.csv"
            write_csv(path, ["review_id", "eligibility_criteria"], [{"review_id": "r", "eligibility_criteria": "   "}])
            criteria, _ = fetch_abstracts.merge_criteria([path])
        self.assertNotIn("r", criteria)

    def test_missing_hash_manifest_is_unavailable_not_empty(self):
        self.assertIsNone(fetch_abstracts.withheld_criteria_hashes("/nonexistent/hashes.csv"))
        self.assertFalse(fetch_abstracts.check_withheld_criteria({"r": "x"}, None)["hash_manifest_available"])

    def test_error_responses_are_failed_batches(self):
        for xml in (b"<eFetchResult><ERROR>temporary error</ERROR></eFetchResult>",
                    b"<PubmedArticleSet><ERROR>Unable to obtain query</ERROR></PubmedArticleSet>"):
            with self.assertRaises(fetch_abstracts.PubMedResponseError):
                fetch_abstracts.parse_pubmed_xml(xml)

    def test_book_articles_are_parsed(self):
        xml = b"""<PubmedArticleSet><PubmedBookArticle><BookDocument><PMID>20301295</PMID>
        <ArticleTitle>A chapter</ArticleTitle><Abstract><AbstractText>Text.</AbstractText></Abstract>
        </BookDocument></PubmedBookArticle></PubmedArticleSet>"""
        self.assertEqual(fetch_abstracts.parse_pubmed_xml(xml)["20301295"]["abstract"], "Text.")

    def test_non_ascii_digit_pmids_are_invalid(self):
        self.assertTrue("²".isdigit())
        self.assertFalse(fetch_abstracts.valid_pmid("²"))
        self.assertTrue(fetch_abstracts.valid_pmid("123"))

    def run_fetch(self, directory, label_rows, criteria_rows, extra=()):
        directory = Path(directory)
        write_csv(directory / "labels.csv", ["review_id", "candidate_pmid", "label", "source"], label_rows)
        fields = sorted({key for row in criteria_rows for key in row})
        write_csv(directory / "criteria.csv", fields, criteria_rows)
        fetch_abstracts.save_cache(directory / "cache.sqlite3", {
            "1": {"title": "T1", "abstract": "A1", "status": "ok"},
            "2": {"title": "T2", "abstract": "", "status": "no_abstract"},
        })
        return subprocess.run(
            [sys.executable, str(ROOT / "src" / "fetch_abstracts.py"),
             "--labels", str(directory / "labels.csv"), "--criteria", str(directory / "criteria.csv"),
             "--out", str(directory / "out.csv"), "--cache", str(directory / "cache.sqlite3"),
             "--audit", str(directory / "audit.json"), *extra],
            capture_output=True, text=True,
        )

    def test_audit_has_positive_exclusions_and_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            completed = self.run_fetch(
                directory,
                [{"review_id": "r", "candidate_pmid": "1", "label": "1", "source": "pmc"},
                 {"review_id": "r", "candidate_pmid": "2", "label": "1", "source": "pmc"},
                 {"review_id": "r", "candidate_pmid": "²", "label": "0", "source": "pmc"}],
                [{"review_id": "r", "eligibility_criteria": "RCT"}],
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            audit = json.loads((Path(directory) / "audit.json").read_text())
        self.assertEqual(audit["excluded_positive_rows_by_reason"]["no_abstract"], 1)
        self.assertEqual(audit["excluded_rows_by_reason"]["invalid_or_missing_pmid"], 1)
        self.assertEqual(audit["output_rows_by_label"], {"1": 1})
        self.assertEqual(len(audit["output_sha256"]), 64)
        self.assertEqual(len(audit["input_sha256"]["labels"]), 64)
        self.assertIsNotNone(audit["retrieval_utc_range"])

    def test_criteria_from_another_source_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            completed = self.run_fetch(
                directory,
                [{"review_id": "r", "candidate_pmid": "1", "label": "1", "source": "trackb"}],
                [{"review_id": "r", "eligibility_criteria": "RCT", "source": "pmc"}],
            )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("belong to source", completed.stderr)

    def test_strict_hash_mode_fails_on_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            hashes = Path(directory) / "hashes.csv"
            write_csv(hashes, ["review_id", "text_sha256"], [{"review_id": "r", "text_sha256": "0" * 64}])
            rows = [{"review_id": "r", "candidate_pmid": "1", "label": "1", "source": "pmc"}]
            criteria = [{"review_id": "r", "eligibility_criteria": "RCT"}]
            lenient = self.run_fetch(directory, rows, criteria, ["--criteria-hashes", str(hashes)])
            strict = self.run_fetch(directory, rows, criteria,
                                    ["--criteria-hashes", str(hashes), "--strict-criteria-hashes"])
            missing = self.run_fetch(directory, rows, criteria, ["--criteria-hashes", str(hashes) + ".missing"])
        self.assertEqual(lenient.returncode, 0, lenient.stderr)
        self.assertNotEqual(strict.returncode, 0)
        self.assertIn("differ from their recorded hash", strict.stderr)
        self.assertNotEqual(missing.returncode, 0)


class MaterializeTests(unittest.TestCase):
    def test_each_input_header_is_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / "a.csv", Path(directory) / "b.csv"
            write_csv(first, ["review_id", "candidate_pmid", "label"], [])
            write_csv(second, ["review_id", "label"], [])
            with self.assertRaisesRegex(ValueError, "b.csv is missing columns"):
                materialize_splits.read_inputs([first, second], {"review_id", "label", "candidate_pmid"})

    def test_known_source_never_falls_back_to_another_prefix(self):
        assignments = {"tb_R": {"split": "train", "source": "trackb"}}
        self.assertIsNone(materialize_splits.resolve_assignment_id({"review_id": "R", "source": "pmc"}, assignments))
        both = {"pmc_R": {"split": "train", "source": "pmc"}, "tb_R": {"split": "test", "source": "trackb"}}
        self.assertEqual(materialize_splits.resolve_assignment_id({"review_id": "R", "source": "pmc"}, both), "pmc_R")
        self.assertEqual(materialize_splits.resolve_assignment_id({"review_id": " R ", "source": "trackb"}, both), "tb_R")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            materialize_splits.resolve_assignment_id({"review_id": "R", "source": ""}, both)
        contradictory = {"pmc_R": {"split": "train", "source": "trackb"}}
        with self.assertRaisesRegex(ValueError, "declares source"):
            materialize_splits.resolve_assignment_id({"review_id": "R", "source": "pmc"}, contradictory)

    def test_pmid_keys_are_canonical(self):
        self.assertEqual(materialize_splits.citation_key({"candidate_pmid": "000123"}, "candidate_pmid"), "123")
        self.assertEqual(materialize_splits.citation_key({"doi": "000123"}, "doi"), "000123")

    def materialize(self, directory, rows, assignments, extra=()):
        directory = Path(directory)
        fields = ["review_id", "candidate_pmid", "title", "abstract", "label", "source"]
        write_csv(directory / "in.csv", fields, rows)
        (directory / "splits.json").write_text(json.dumps({"assignments": assignments}))
        completed = subprocess.run(
            [sys.executable, str(ROOT / "src" / "materialize_splits.py"), "--input", str(directory / "in.csv"),
             "--splits", str(directory / "splits.json"), "--out-dir", str(directory / "out"), *extra],
            capture_output=True, text=True,
        )
        audit_path = directory / "out" / "materialization.audit.json"
        return completed, (json.loads(audit_path.read_text()) if audit_path.exists() else None)

    def test_deduplication_uses_canonical_ids_and_audits_cleaning(self):
        row = lambda rid, pmid, label, src="pmc", title="t": {
            "review_id": rid, "candidate_pmid": pmid, "title": title, "abstract": "a", "label": label, "source": src}
        assignments = {
            "pmc_R": {"split": "test", "source": "pmc", "n_items": 3},
            "tb_R": {"split": "train", "source": "trackb", "n_items": 1},
            "tb_123.pdf": {"split": "train", "source": "trackb", "n_items": 2},
            "pmc_E": {"split": "val", "source": "pmc", "n_items": 1},
        }
        rows = [
            row("R", "1", "1"), row(" R ", "0001", "1", title="different"),   # same key after canonicalization
            row("R", "2", "0"),
            row("R", "5", "1", src="trackb"),                                    # same raw ID, other source: not merged
            row("123.pdf", "123", "1", src="trackb"), row("123.pdf", "9", "0", src="trackb"),  # self-match
            row("E", "", "1"),                                                   # blank key
        ]
        with tempfile.TemporaryDirectory() as directory:
            completed, audit = self.materialize(directory, rows, assignments)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            strict, _ = self.materialize(directory, rows, assignments, ["--blank-keys", "error"])
        self.assertEqual(audit["duplicate_handling"]["duplicate_same_label_rows_removed"], 1)
        self.assertEqual(audit["duplicate_handling"]["same_label_duplicate_keys_with_differing_payload"], 1)
        self.assertEqual(audit["self_match_rows"], 1)
        self.assertEqual(audit["self_match_positive_rows"], 1)
        self.assertEqual(audit["blank_citation_keys"]["rows"], 1)
        self.assertEqual(audit["blank_citation_keys"]["positive_rows"], 1)
        self.assertEqual(audit["retained_by_split"]["train"]["reviews_retained"], 2)
        self.assertEqual(audit["retained_by_split"]["test"]["rows_retained"], 2)
        self.assertNotEqual(strict.returncode, 0)

    def test_review_emptied_by_cleaning_is_reported(self):
        assignments = {"pmc_A": {"split": "test", "source": "pmc"}, "pmc_B": {"split": "train", "source": "pmc"}}
        rows = [{"review_id": "A", "candidate_pmid": "1", "title": "t", "abstract": "a", "label": "1", "source": "pmc"},
                {"review_id": "B", "candidate_pmid": "1", "title": "t", "abstract": "a", "label": "1", "source": "pmc"}]
        with tempfile.TemporaryDirectory() as directory:
            completed, audit = self.materialize(directory, rows, assignments)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(audit["retained_by_split"]["train"]["reviews_emptied_by_cleaning"], 1)
        self.assertEqual(audit["retained_by_split"]["train"]["reviews_emptied_examples"], ["pmc_B"])


class ReleasedManifestTests(unittest.TestCase):
    """Facts about the released manifests that the reply to the audit relies on."""

    def test_track_b_conflicting_keys_match_the_report(self):
        groups = {}
        with gzip.open(ROOT / "data" / "manifests" / "trackb_train_labels.csv.gz", "rt", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                groups.setdefault((row["review_id"], row["candidate_pmid"]), set()).add(row["label"])
        conflicts = [key for key, labels in groups.items() if labels == {"0", "1"}]
        self.assertEqual(len(conflicts), 86)
        self.assertEqual(len({key[0] for key in conflicts}), 70)


try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    HAVE_TORCH = True
except ImportError:  # pragma: no cover - the documented environment has torch
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch/transformers not installed")
class ModelCodeTests(unittest.TestCase):
    def test_gradient_accumulation_flushes_the_remainder(self):
        import train
        plan = train.accumulation_groups(3, 2)
        self.assertEqual(plan, [(2, False), (2, True), (1, True)])
        self.assertEqual(sum(step for _, step in plan), 2)

    def test_training_loader_rejects_bad_labels_and_missing_columns(self):
        import train
        cmap = dict(criteria="criteria", title="title", abstract="abstract", label="label")
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "bad.csv"
            write_csv(bad, ["criteria", "title", "abstract", "label"],
                      [{"criteria": "c", "title": "t", "abstract": "a", "label": "2"}])
            with self.assertRaisesRegex(ValueError, "invalid binary label"):
                train.load(bad, cmap)
            missing = Path(directory) / "missing.csv"
            write_csv(missing, ["title", "abstract", "label"], [{"title": "t", "abstract": "a", "label": "1"}])
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                train.load(missing, cmap)

    def test_training_and_validation_must_be_disjoint(self):
        import train
        with self.assertRaisesRegex(ValueError, "overlap"):
            train.check_disjoint(("review_id", {"r1", "r2"}), ("review_id", {"r2"}), set(), set())
        with self.assertRaisesRegex(ValueError, "overlap"):
            train.check_disjoint(("review_id", {"r1"}), ("review_id", {"r2"}), {("x", "1")}, {("x", "1")})
        train.check_disjoint(("review_id", {"r1"}), ("review_id", {"r2"}), {("r1", "1")}, {("r2", "1")})

    def test_inference_rejects_blank_criteria_and_text_and_keeps_ids(self):
        import inference
        fields = ["review_id", "candidate_pmid", "criteria", "title", "abstract", "label"]
        cols = "review_id,criteria,title,abstract,label"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "in.csv"
            write_csv(path, fields, [{"review_id": "r", "candidate_pmid": "7", "criteria": " ", "title": "t",
                                      "abstract": "a", "label": "1"}])
            with self.assertRaisesRegex(ValueError, "blank eligibility criteria"):
                inference.load_reviews(path, cols)
            reviews, id_column = inference.load_reviews(path, cols, allow_blank_criteria=True)
            self.assertEqual((id_column, reviews["r"]["ids"]), ("candidate_pmid", ["7"]))
            write_csv(path, fields, [{"review_id": "r", "candidate_pmid": "7", "criteria": "RCT", "title": "",
                                      "abstract": "", "label": "1"}])
            with self.assertRaisesRegex(ValueError, "neither a title nor an abstract"):
                inference.load_reviews(path, cols)

    def test_inference_accepts_only_binary_heads(self):
        import inference
        member = {"name": "m"}
        self.assertIsNone(inference.positive_class_index(1, member))
        self.assertEqual(inference.positive_class_index(2, member), 1)
        self.assertEqual(inference.positive_class_index(2, {"name": "m", "positive_class_index": 0}), 0)
        with self.assertRaisesRegex(ValueError, "3-class head"):
            inference.positive_class_index(3, member)

    def test_inference_rejects_non_positive_batch_size(self):
        import inference
        with self.assertRaisesRegex(ValueError, "batch_size must be positive"):
            inference.score(None, None, "c", ["t"], 8, "cpu", batch_size=-1)

    def test_reference_files_are_verified_and_unverified_files_reported(self):
        import hashlib
        import inference
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "model.safetensors").write_bytes(b"weights")
            (directory / "vocab.txt").write_bytes(b"vocab")
            (directory / "config.json").write_bytes(b"{}")
            sha = lambda data: hashlib.sha256(data).hexdigest()
            member = {"name": "m", "reference_sha256": sha(b"weights"), "reference_files": {"vocab.txt": sha(b"vocab")}}
            hashes = inference.artifact_hashes(directory)
            self.assertEqual(inference.verify_reference_files(directory, member, hashes), ["config.json"])
            member["reference_files"]["vocab.txt"] = sha(b"other")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                inference.verify_reference_files(directory, member, hashes)


if __name__ == "__main__":
    unittest.main()
