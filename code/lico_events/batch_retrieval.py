"""Conversation-local vector cache for LiCoMemory QA. Keep ranking and prompt creation upstream."""

import re
from threading import Lock

import torch

from .common import require


def summary_keys(summary):
    value = summary.get("keys")
    if not isinstance(value, str) or not summary.get("session_id"):
        return []
    return [k.strip().lower() for k in value.split(",") if k.strip()]


class BatchIndex:
    """One graph per instance. Static embeddings are shared by the question workers."""

    def __init__(self, embed, graph, questions, batch_size=32):
        self.embed = embed
        self.device = embed.device
        self.batch_size = batch_size
        self.lock = Lock()
        self.cache = {}
        self.summaries = graph["summaries"]
        groups = [summary_keys(s) for s in self.summaries]
        keys = list(dict.fromkeys(k for group in groups for k in group))
        ids = {k: i for i, k in enumerate(keys)}
        self.groups = [[ids[k] for k in group] for group in groups]
        self.entities = [
            (name, node.get("entity_type", "unknown"))
            for name, node in graph["nodes"]
            if "entity_name" in node or "entity_type" in node
        ]
        nodes = dict(graph["nodes"])
        missing = [name for name, _ in self.entities if "embedding" not in nodes[name]]
        self.ensure([*keys, *(q["question"] for q in questions), *missing])
        self.key_matrix = self.vectors(keys) if keys else None
        self.entity_matrix = None
        if self.entities:
            self.entity_matrix = torch.stack(
                [
                    self.cache[name]
                    if name in missing
                    else torch.as_tensor(
                        nodes[name]["embedding"], dtype=torch.float32, device=self.device
                    )
                    for name, _ in self.entities
                ]
            )
        rels = [r["embedding"] for r in graph["rels"] if "embedding" in r]
        self.rel_idx = {id(row): i for i, row in enumerate(rels)}
        self.rel_matrix = embed.transfer_to_tensor(rels) if rels else None

    def ensure(self, texts):
        with self.lock:
            missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
            if missing:
                vectors = self.embed.client.encode(
                    missing,
                    batch_size=self.batch_size,
                    convert_to_tensor=True,
                    device=str(self.device),
                    show_progress_bar=False,
                )
                require(
                    len(vectors) == len(missing) and torch.isfinite(vectors).all().item(),
                    "invalid BGE embeddings",
                )
                self.cache.update(zip(missing, vectors.unbind()))

    def vectors(self, texts):
        return torch.stack([self.cache[t] for t in texts])

    async def get_embeddings(self, texts, need_tensor=False):
        self.ensure(texts)
        v = self.vectors(texts)
        return v if need_tensor else v.cpu().tolist()

    def transfer_to_tensor(self, rows):
        if self.rel_matrix is not None and all(id(r) in self.rel_idx for r in rows):
            return self.rel_matrix[[self.rel_idx[id(r)] for r in rows]]
        return self.embed.transfer_to_tensor(rows)

    def cosine_similarity_tensor(self, left, right):
        # The upstream triple loop reads individual scalars. Transfer them together.
        return self.embed.cosine_similarity_tensor(left, right).cpu()

    def similar_entities(self, question, typed, top_k):
        if self.entity_matrix is None:
            return []
        names = [e.get("entity", "") for e in typed] + [question]
        types = [e.get("type", "unknown") for e in typed] + ["unknown"]
        self.ensure(names + [n.lower().strip() for n in names[:-1]])
        sims = self.cosine_similarity_tensor(self.vectors(names), self.entity_matrix)
        matches = torch.tensor(
            [[kind == t for _, kind in self.entities] for t in types], dtype=sims.dtype
        )
        # max keeps the first occurrence on ties. The native loop starts at zero.
        combined, indices = (0.7 * sims + 0.3 * matches).max(dim=0)
        result = []
        for i, ((name, kind), score, j) in enumerate(
            zip(self.entities, combined.tolist(), indices.tolist())
        ):
            result.append(
                {
                    "name": name,
                    "type": kind,
                    "final_score": max(0.0, score),
                    "similarity_score": sims[j, i].item() if score > 0 else 0.0,
                    "type_match": matches[j, i].item() if score > 0 else 0.0,
                }
            )
        return sorted(result, key=lambda row: -row["final_score"])[:top_k]

    def summary_scores(self, question, names, top_k):
        query = names or [w for w in re.findall(r"\b\w+\b", question.lower()) if len(w) > 2]
        query = [n.lower().strip() for n in query]
        scores = {}
        if query and self.key_matrix is not None:
            self.ensure(query)
            sims = self.cosine_similarity_tensor(self.vectors(query), self.key_matrix).tolist()
        else:
            sims = []
        for s, indices in zip(self.summaries, self.groups):
            sid = s.get("session_id")
            if not sid:
                continue
            # Repeated keys and repeated names each contribute to the original top three.
            best = sorted((row[i] for row in sims for i in indices), reverse=True)[:3]
            scores[sid] = sum(best) / len(best) if best else 0.0
        selected = set(sorted(scores, key=scores.get, reverse=True)[:top_k])
        return scores, [s for s in self.summaries if s.get("session_id") in selected]
