import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lico_events.common import save
from scripts.viewer_graph import Graph, graph_catalog, read_graph


def fixture():
    ids = ["D1:1", "D1:10"]
    source = dict(
        sessions=[
            dict(
                sid="D1",
                time="May",
                turns=[dict(dia_id=mid, speaker="A", raw=dict(text="Hello")) for mid in ids],
            )
        ]
    )
    events = dict(
        events=[
            dict(event=name, sid="D1", dia_ids=[mid], text="A: Hello", date="May")
            for name, mid in zip(["first", "last"], ids)
        ]
    )
    paths = [dict(chunk_id=0, session_id=event["event"]) for event in events["events"]]
    graph = dict(
        nodes=[["A", dict(paths=paths, embedding=[1, 0])], ["B", dict(paths=[])]],
        rels=[
            dict(src="A", tgt="B", relation=name, triple_id=name, paths=paths, embedding=[0, 1])
            for name in ("met", "greeted")
        ],
        chunks=[
            dict(
                chunk_id=0,
                source_session="D1",
                session_time="May",
                dia_ids=ids,
                text="A: Hello\nA: Hello",
            )
        ],
        memberships=[dict(event=p["session_id"], chunk=0) for p in paths],
        summaries=[
            dict(session_id=p["session_id"], context=dict(summary_1="Greeting")) for p in paths
        ],
    )
    return graph, events, source


class GraphTest(unittest.TestCase):
    def test_search_and_paths(self):
        index = Graph(*fixture())
        self.assertEqual(index.search("D1:1", "event", 5, "keyword")["hits"], [[0, 25]])
        self.assertEqual(index.search("D1:11", "event", 5, "keyword")["total"], 0)
        self.assertEqual(index.search("Chunk 0", "all", 1, "keyword")["hits"], [[2, 25]])
        self.assertEqual(index.search("A", "all", 1, "keyword")["hits"][0][0], 3)
        self.assertEqual(index.search("greeting", "event", 1, "keyword")["total"], 2)
        self.assertEqual(index.nodes[3]["paths"], [(2, 0), (2, 1)])
        self.assertEqual(len([e for e in index.edges if e[2] == "主语"]), 2)
        self.assertNotIn("embedding", str(index.public()))
        with self.assertRaises(ValueError):
            index.search("A", "all", 101, "keyword")

    def test_original_session_and_blank_endpoint(self):
        graph, events, source = fixture()
        events["events"].pop()
        graph["summaries"] = [dict(session_id="D1", context={})]
        graph["memberships"] = [dict(event="D1", chunk=0)]
        graph["rels"][0]["tgt"] = ""
        graph["nodes"][0][1]["paths"][:] = [dict(chunk_id=0, session_id="D1")]
        index = Graph(graph, events, source)
        self.assertEqual(index.nodes[0]["ref"], "D1")
        self.assertEqual(index.nodes[4]["paths"], [(1, 0)])
        self.assertNotIn([4, 3, "宾语"], index.edges)

    def test_catalog_and_lineage(self):
        graph, events, source = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "v1" / "c0"
            sid = save(base / "source", "source", source, {}, {})
            eid = save(base / "E0/events", "events", events, {"source": sid}, {})
            folder = base / "E0/graph"
            self.assertEqual(graph_catalog(root), ({}, []))
            save(folder, "graph", graph, {"source": sid, "events": eid}, {})
            paths, rows = graph_catalog(root)
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(read_graph(paths[rows[0]["key"]]).nodes), 7)
            (folder / "_SUCCESS").write_text("changed")
            with self.assertRaises(ValueError):
                read_graph(paths[rows[0]["key"]])

    @patch("scripts.viewer_graph.SEMANTIC", True)
    @patch("scripts.viewer_graph.embed_query")
    def test_vector_propagation(self, embed):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional semantic search requires numpy")
        embed.return_value = np.array([1.0, 0.0])
        index = Graph(*fixture())
        self.assertEqual(index.search("who", "all", 1, "semantic")["hits"], [[3, 1.0]])
        self.assertEqual(index.search("who", "event", 2, "semantic")["hits"], [[0, 1.0], [1, 1.0]])
