"""Adapted from LiCoMemory query/query_processor.py:456-569. Key parallel edges by relation and retain upstream entity-bonus fallback."""

import time
from typing import Any

from init.logger import logger


async def _get_relevant_triples(
    self, question: str, entities: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if not self.dynamic_memory or not hasattr(self.dynamic_memory, "graph_builder"):
        return []

    graph = self.dynamic_memory.graph_builder.graph
    if graph is None:
        return []

    entity_ranking = {}
    for i, entity in enumerate(entities):
        if isinstance(entity, dict):
            entity_name = entity.get("name", str(entity))
        else:
            entity_name = str(entity)
        entity_ranking[entity_name] = i

    candidate_triples = []
    for src, tgt, data in graph.edges(data=True):
        if src in entity_ranking or tgt in entity_ranking:
            triple_text = f"{src} {data.get('relation_name', 'relates_to')} {tgt}"

            src_rank_bonus = 1.0 / (entity_ranking.get(src, len(entities)) + 1)
            tgt_rank_bonus = 1.0 / (entity_ranking.get(tgt, len(entities)) + 1)
            entity_bonus = max(src_rank_bonus, tgt_rank_bonus)

            # Extract and format timestamp (latest timestamp, converted to YYYY/MM/DD format)
            timestamp = self._extract_and_format_timestamp(data)

            candidate_triples.append(
                {
                    "src": src,
                    "tgt": tgt,
                    "relation": data.get("relation_name", "relates_to"),
                    "triple_text": triple_text,
                    "chunk_id": data.get("chunk_id", ""),
                    "chunk_ids": data.get("chunk_ids", []),
                    "session_id": data.get("session_id", ""),
                    "session_ids": data.get("session_ids", []),
                    "timestamp": timestamp,
                    "entity_bonus": entity_bonus,
                    "src_in_entities": src in entity_ranking,
                    "tgt_in_entities": tgt in entity_ranking,
                }
            )

    if not candidate_triples:
        logger.warning("No triples found for selected entities")
        return []

    logger.info(f"Found {len(candidate_triples)} candidate triples")

    if self.embedding_manager:
        try:
            t1 = time.time()
            question_embeddings = await self.embedding_manager.get_embeddings(
                [question], need_tensor=True
            )
            logger.info(f"Time taken to get question embedding: {time.time() - t1}s")
            if question_embeddings is None:
                raise ValueError("Failed to get question embedding")
            triple_embeddings = []
            texts_to_embed = []
            indices_to_compute = []

            for i, triple in enumerate(candidate_triples):
                src = triple["src"]
                tgt = triple["tgt"]

                if graph.has_edge(src, tgt):
                    edge_data = graph.edges[src, tgt, triple["relation"]]
                    if "embedding" in edge_data:
                        triple_embeddings.append(edge_data["embedding"])
                    else:
                        triple_embeddings.append(None)
                        texts_to_embed.append(triple["triple_text"])
                        indices_to_compute.append(i)
                else:
                    triple_embeddings.append(None)
                    texts_to_embed.append(triple["triple_text"])
                    indices_to_compute.append(i)

            if texts_to_embed:
                computed_embeddings = await self.embedding_manager.get_embeddings(texts_to_embed)
                if computed_embeddings and len(computed_embeddings) == len(texts_to_embed):
                    for idx, computed_emb in zip(indices_to_compute, computed_embeddings):
                        triple_embeddings[idx] = computed_emb

            triple_embeddings = self.embedding_manager.transfer_to_tensor(triple_embeddings)
            similarities = self.embedding_manager.cosine_similarity_tensor(
                question_embeddings, triple_embeddings
            )

            for i, triple in enumerate(candidate_triples):
                similarity_score = similarities[0][i]

                final_score = similarity_score + (0.2 * triple["entity_bonus"])

                triple["similarity_score"] = similarity_score
                triple["final_score"] = final_score
        except Exception as exc:
            logger.warning("Triple embedding failed, using entity bonus: %s", exc)
            self.fallbacks.append("triple_entity_bonus")
            for triple in candidate_triples:
                triple["similarity_score"] = 0.0
                triple["final_score"] = triple["entity_bonus"]
    candidate_triples.sort(key=lambda x: x["final_score"], reverse=True)
    top_k = (
        getattr(self.config.retriever, "top_k_triples", 10)
        if hasattr(self.config, "retriever")
        else 10
    )
    rerank_pool_size = max(top_k * 2, 20)

    selected_triples = candidate_triples[:rerank_pool_size]
    logger.info(
        f"Selected top {len(selected_triples)} triples for reranking (target: {top_k} final triples):"
    )
    for i, triple in enumerate(selected_triples[:5]):
        logger.info(f"  {i + 1}. {triple['triple_text']} (score: {triple['final_score']:.3f})")
    return selected_triples
