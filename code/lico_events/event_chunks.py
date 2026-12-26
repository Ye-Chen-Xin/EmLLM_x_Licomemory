"""LiCoMemory v4: retain original sessions and use each postprocessed event as a chunk."""

from . import common as io
from .source import replay


def baseline_sessions(source, baseline, original, summaries):
    """Match the raw messages used for summarization, including media and quotes."""
    from dataset.locomo import parse_date

    io.require(original["parents"] == {"source": baseline["id"]}, "expected original sessions")
    io.require(
        summaries["parents"] == {"events": original["id"], "source": baseline["id"]},
        "unrelated baseline summaries",
    )
    io.require(source["data"]["cid"] == baseline["data"]["cid"], "different conversation")
    sessions = replay(source)
    for current, old, event, summary in zip(
        source["data"]["sessions"],
        baseline["data"]["sessions"],
        original["data"]["events"],
        summaries["data"],
        strict=True,
    ):
        sid = current["sid"]
        io.require(
            sid == old["sid"] == event["sid"] == summary["session_id"]
            and current["time"] == old["time"]
            and summary["session_time"] == parse_date(current["time"])
            and [t["raw"] for t in current["turns"]] == [t["raw"] for t in old["turns"]]
            and event["dia_ids"] == [t["dia_id"] for t in current["turns"]],
            f"baseline session mismatch: {sid}",
        )
    return sessions


def event_chunks(source, segments, events):
    """Use the complete event once, including shared messages on both sides of a cut."""
    from dataset.locomo import parse_date

    io.require(
        events["parents"] == {"source": source["id"], "segments": segments["id"]}
        and all("event_ranges" in s.get("message_postprocess", {}) for s in segments["data"]),
        "expected matching postprocessed events",
    )
    io.require(replay(source, segments) == events["data"], "event replay mismatch")
    sessions = {s["sid"]: s for s in source["data"]["sessions"]}
    chunks = []
    covered = set()
    for index, e in enumerate(events["data"]["events"]):
        s = sessions[e["sid"]]
        start, end = e["span"]
        turns = [t for t in s["turns"] if start <= t["span"][0] and t["span"][1] <= end]
        io.require(
            turns
            and turns[0]["span"][0] == start
            and turns[-1]["span"][1] == end
            and e["dia_ids"] == [t["dia_id"] for t in turns]
            and e["text"] == "\n".join(s["text"][slice(*t["span"])] for t in turns),
            "incomplete event messages",
        )
        sid = s["sid"]
        covered.update((sid, mid) for mid in e["dia_ids"])
        chunks.append(
            {
                "chunk_id": index,
                "doc_id": 0,
                "text": e["text"],
                "dia_ids": e["dia_ids"],
                "source_session": sid,
                "session_id": sid,
                "session_time": parse_date(s["time"]),
                # The graph's legacy event_ids field indexes the upper summary layer.
                "event_ids": [sid],
                "source_event": e["event"],
                "span": e["span"],
            }
        )
    expected = {(s["sid"], t["dia_id"]) for s in sessions.values() for t in s["turns"]}
    io.require(
        covered == expected and len({c["source_event"] for c in chunks}) == len(chunks),
        "missing messages or duplicate event",
    )
    return {"chunks": chunks, "session_ids": list(sessions)}
