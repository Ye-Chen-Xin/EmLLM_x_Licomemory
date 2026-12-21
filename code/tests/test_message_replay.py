import unittest

from lico_events.common import sha
from lico_events.source import message_ranges, replay


class MessageReplayTest(unittest.TestCase):
    def setUp(self):
        text = "Aaa\nB猫🌿\nCcc"
        turns = [
            dict(span=[start, start + 3], dia_id=name, speaker=name)
            for start, name in zip((0, 4, 8), "ABC")
        ]
        self.session = dict(
            sid="D1", text=text, text_hash=sha(text), turns=turns, base=20, time="", date=""
        )
        chunk = dict(start=0, end=len(text), session_id="D1", chunk_id=0, text=text)
        self.source = dict(id="src", data=dict(sessions=[self.session], chunks=[chunk], hard=[]))

    def read(self, cuts, whole=True):
        row = dict(sid="D1", text_hash=self.session["text_hash"], bounds=[0, *cuts, 11])
        seg = dict(parents=dict(source="src"), data=[row])
        return replay(self.source, seg, whole_messages=whole)

    def test_interior_cuts_collapse_and_memberships_overlap(self):
        for cuts in ([5], [5, 6]):
            result = self.read(cuts)
            a, b = result["events"]
            self.assertEqual([a["text"], b["text"]], ["Aaa\nB猫🌿", "B猫🌿\nCcc"])
            self.assertEqual([a["dia_ids"], b["dia_ids"]], [["A", "B"], ["B", "C"]])
            self.assertEqual([m["span"] for m in result["memberships"]], [[0, 7], [4, 11]])
            self.assertEqual(b["global_span"], [24, 31])
            self.assertEqual(b["fragments"][0]["speakers"], ["B", "C"])
            self.assertEqual(result["forward_calls"], 0)

    def test_separators_and_consecutive_messages(self):
        for cuts, expected in [
            ([], ["ABC"]),
            ([3], ["A", "BC"]),
            ([4], ["A", "BC"]),
            ([3, 4], ["A", "BC"]),
            ([4, 5], ["A", "B", "BC"]),
            ([1, 5, 9], ["A", "AB", "BC", "C"]),
            ([4, 8], ["A", "B", "C"]),
        ]:
            events = self.read(cuts)["events"]
            self.assertEqual(["".join(e["dia_ids"]) for e in events], expected)

    def test_default_unchanged_and_empty_session(self):
        raw = self.read([5, 6], whole=False)
        self.assertEqual([e["text"] for e in raw["events"]], ["Aaa\nB", "猫", "🌿\nCcc"])
        self.assertEqual(message_ranges(dict(text="", turns=[]), [0]), [])
        self.assertEqual(len(replay(self.source)["events"]), 1)
        with self.assertRaises(ValueError):
            self.read([6, 5])
