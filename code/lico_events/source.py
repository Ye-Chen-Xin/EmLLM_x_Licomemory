import difflib
import re
from bisect import bisect_left, bisect_right

from .common import require, sha


def message_content(message):
    content = message.get("text", "")
    if message.get("blip_caption"):
        content += f" (attached is {message['blip_caption']})"
    return re.sub(r"\s+", " ", content.strip())


def prepare(row, cid):
    """Prepare message coordinates for segmentation without invoking LiCoMemory."""
    raw = row["conversation"]
    count = sum(bool(re.fullmatch("session_[0-9]+", k)) for k in raw)
    require(
        count and all(f"session_{i}" in raw for i in range(1, count + 1)),
        "nonconsecutive session ids",
    )
    sessions = []
    hard = []
    base = 0
    for i in range(1, count + 1):
        sid = f"D{i}"
        name = f"session_{i}"
        turns = []
        lines = []
        pos = 0
        for m in raw[name]:
            s = m["speaker"]
            content = message_content(m)
            line = s + ": " + content
            lines.append(line)
            end = pos + len(line)
            a = pos + len(s) + 2
            mapping = difflib.SequenceMatcher(
                None, m.get("text", ""), content, autojunk=False
            ).get_opcodes()
            turns.append(
                dict(
                    raw=m,
                    dia_id=m.get("dia_id"),
                    speaker=s,
                    span=[pos, end],
                    speaker_span=[pos, pos + len(s)],
                    content_span=[a, end],
                    edit_map=mapping,
                )
            )
            pos = end + 1
        text = "\n".join(lines)
        time = raw.get(name + "_date_time")
        if sessions:
            hard.append(
                dict(
                    left=sessions[-1]["sid"],
                    right=sid,
                    offset=base,
                    times=[sessions[-1]["time"], time],
                )
            )
        sessions.append(
            dict(
                sid=sid,
                time=time,
                base=base,
                text=text,
                text_hash=sha(text),
                empty=not text,
                turns=turns,
                separators=[t["span"][1] for t in turns[:-1]],
            )
        )
        base += len(text)
    source = dict(cid=cid, sessions=sessions, hard=hard)
    questions = [
        dict(qid=f"{cid}:{i}", question=q["question"], time=q.get("question_time", ""))
        for i, q in enumerate(row["qa"])
    ]
    gold = [dict(q, qid=r["qid"]) for q, r in zip(row["qa"], questions)]
    return source, questions, gold


def message_ranges(session, bounds):
    """Half-open turn ranges. A cut inside a turn includes it on both sides."""
    spans = [t["span"] for t in session["turns"]]
    text = session["text"]
    if not spans:
        require(not text, "missing message spans")
        return []
    starts, ends = zip(*spans)
    require(
        starts[0] == 0
        and ends[-1] == len(text)
        and all(a < z for a, z in spans)
        and all(a <= z and not text[a:z].strip() for a, z in zip(ends, starts[1:])),
        "invalid message spans",
    )
    ranges = []
    first = 0
    previous = None
    for p in bounds[1:-1]:
        # At a separator both indices coincide. Inside message i they are i+1 and i.
        stop, restart = bisect_left(starts, p), bisect_right(ends, p)
        if (stop, restart) == previous:
            continue
        ranges.append((first, stop))
        first = restart
        previous = stop, restart
    ranges.append((first, len(spans)))
    return ranges


def replay(source, seg=None, *, whole_messages=False):
    src = source["data"]
    rows = (
        seg["data"]
        if seg
        else [
            dict(
                sid=s["sid"],
                text_hash=s["text_hash"],
                bounds=sorted({0, len(s["text"])}),
            )
            for s in src["sessions"]
        ]
    )
    if seg:
        require(seg["parents"]["source"] == source["id"], "source mismatch")
    require(len(rows) == len(src["sessions"]), "session count")
    events = []
    for s, r in zip(src["sessions"], rows):
        sid = s["sid"]
        text = s["text"]
        b = r["bounds"]
        require(
            r["sid"] == sid
            and r["text_hash"] == sha(text) == s["text_hash"]
            and b
            and b == sorted(set(b))
            and all(type(x) == int for x in b)
            and b[0] == 0
            and b[-1] == len(text),
            "invalid bounds " + sid,
        )
        # Topic-transition results encode overlapping membership explicitly.
        saved = r.get("message_postprocess", {}).get("event_ranges")
        use_messages = whole_messages or saved is not None
        if use_messages:
            ranges = message_ranges(s, b)
            if saved is not None:
                require(saved == [list(x) for x in ranges], "inconsistent event ranges")
            spans = [t["span"] for t in s["turns"]]
            intervals = [(spans[i][0], spans[j - 1][1]) for i, j in ranges]
        else:
            intervals = zip(b, b[1:])
        for index, (a, z) in enumerate(intervals):
            identity = [source["id"], sid, b, a, z]
            if use_messages:
                identity.extend(["whole_messages", index])
            eid = sha(identity)
            turns = [t["dia_id"] for t in s["turns"] if t["span"][0] < z and t["span"][1] > a]
            events.append(
                dict(
                    event=eid,
                    sid=sid,
                    time=s["time"],
                    date=s.get("date", s["time"]),
                    span=[a, z],
                    global_span=[a + s["base"], z + s["base"]],
                    text=text[a:z],
                    text_hash=sha(text[a:z]),
                    dia_ids=turns,
                )
            )
        if use_messages:
            # Only separators can be omitted. Overlapping messages are counted once here.
            covered = 0
            for a, z in intervals:
                require(a < z and z >= covered and not text[covered:a].strip(), "lossy replay")
                covered = z
            require(covered == len(text), "lossy replay")
        else:
            require(
                "".join(e["text"] for e in events if e["sid"] == sid) == text,
                "lossy replay",
            )
    return dict(events=events, hard=src["hard"], forward_calls=0)
