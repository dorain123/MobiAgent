import json
from pathlib import Path
import tempfile
from unittest import TestCase

from auto_explore.eval.corpus_audit import audit_corpus


class CorpusAuditTests(TestCase):
    def trace(self, root, directory, meta=None):
        trace = root / directory
        trace.mkdir(parents=True)
        (trace / "actions.json").write_text(json.dumps({"task_type": "auto_search", "actions": [
            {"type": "click"}, {"type": "done", "status": "success"}]}), encoding="utf-8")
        (trace / "react.json").write_text("[]", encoding="utf-8")
        if meta is not None:
            (trace / "trace_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return trace

    def test_depth_complete_is_a_collection_status_not_semantic_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.trace(root, "single/run/paths/path_1", {"status": "depth_complete",
                       "semantic_completion": "unknown", "done_label_source": "controller"})
            result = audit_corpus(root)
            self.assertEqual(result["counts"]["trace_meta_status"], {"depth_complete": 1})
            self.assertEqual(result["counts"]["semantic_completion_label"], {"unknown": 1})
            self.assertEqual(result["counts"]["terminal_label"], {"success": 1})

    def test_legacy_leaves_and_derived_prefixes_remain_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.trace(root, "single/run/paths/path_1")
            self.trace(root, "single/run/postprocess/paths/path_1", {"derived_from": "source"})
            result = audit_corpus(root)
            self.assertEqual(result["counts"]["trace_role"], {"derived": 1, "path_leaf": 1})
            self.assertEqual(result["legacy_autosearch_success_stops_without_trace_meta"], 1)
            self.assertEqual(result["exact_duplicate_action_react_files"], 1)

    def test_parse_errors_are_reported_without_claiming_complete_coverage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trace = self.trace(root, "single/run/paths/path_1")
            (trace / "react.json").write_text("broken", encoding="utf-8")
            result = audit_corpus(root)
            self.assertEqual(result["status"], "completed_with_errors")
            self.assertEqual(result["trace_count"], 0)
            self.assertEqual(result["parse_error_count"], 1)

    def test_local_training_copies_are_excluded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.trace(root, "local_training/dataset/paths/path_1")
            self.assertEqual(audit_corpus(root)["trace_count"], 0)
