import tempfile
import unittest
from pathlib import Path

from scripts.segment_viewer import catalog, overview, summarize


class ViewerTest(unittest.TestCase):
    def test_nested_group_and_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "v3.2.3/g25/message_C/c0"
            path = base / "segment/model/SM"
            path.mkdir(parents=True)
            (base / "source").mkdir()
            (base / "source/_SUCCESS").touch()
            (path / "manifest.json").write_text('{"config":{"segment":{"search_radius":32}}}')
            self.assertEqual(catalog(root)[1], [])
            (path / "_SUCCESS").touch()
            paths, rows = catalog(root)
            overview(paths, rows)
            self.assertEqual(rows[0]["group"], "g25/message_C")
            self.assertEqual(rows[0]["summary"]["search_radius"], 32)

    def test_character_offsets_and_session_edges(self):
        session = dict(sid="D1", time="", text="😀.\nA: it's",
                       turns=[dict(span=[3, 10], speaker_span=[3, 4])])
        row = dict(bounds=[0, 3, 4, 7, 8, 10], initial=[], token_count=5,
                   nll_sum=0, valid_nll_count=0)
        counts = summarize(session, row)["counts"]
        self.assertEqual(counts["cuts"], 4)
        for name in ("turn", "colon", "punct", "aligned", "inside", "apostrophe"):
            self.assertEqual(counts[name], 1, name)
        row["bounds"] = [0, 10]
        self.assertEqual(summarize(session, row)["counts"]["cuts"], 0)

    def test_offsets_from_search_trace(self):
        from scripts.segment_viewer import cut_offsets

        row = dict(tokens=[dict(offset=[i, i+1]) for i in range(12)],
                   debug=[dict(start=2, search=[
                       dict(initial=3, selected=1), dict(initial=4, selected=5),
                       dict(initial=6, selected=6), dict(scores=[]),
                   ])], reasons=[dict(char=9, reasons=["max_block"]),
                                 dict(char=10, reasons=["surprise"])])
        self.assertEqual(cut_offsets(row, {3, 7, 8, 9, 10}),
                         {3: [-2], 7: [1], 8: [0], 10: [0]})

    def test_context_pilot_and_reset_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for group in ("context_pilot/recall", "v3.4.2/message_C", "unrelated/local"):
                base = root / group / "c0"
                path = base / "segment/llama3_8b_inst/SM"
                path.mkdir(parents=True)
                (base / "source").mkdir()
                (base / "source/_SUCCESS").touch()
                (path / "_SUCCESS").touch()
                (path / "manifest.json").touch()
            paths, rows = catalog(root)
            pilot = {r["group"]: paths[r["key"]] for r in rows if r["version"] == "context_pilot"}
            self.assertEqual(set(pilot), {"recall", "reset"})
            self.assertEqual(len(rows), 3)
            self.assertEqual(pilot["reset"], root / "v3.4.2/message_C/c0/segment/llama3_8b_inst/SM")

    def test_recall_counts(self):
        session = dict(sid="D1", time="", text="abc", turns=[])
        memory = dict(spans=[[2, 6], [6, 9]], updates=[{"available": 1}, {"available": 2}], n_mem=4)
        row = dict(bounds=[0, 3], initial=[], token_count=3, nll_sum=0, valid_nll_count=0,
                   event_kv=memory, rope_extrapolated=True)
        counts = summarize(session, row, sink=2)["counts"]
        self.assertEqual((counts["recall"], counts["ranked"], counts["extrapolated"]), (2, 1, 1))
