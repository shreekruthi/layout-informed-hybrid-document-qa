# scorer.py
import numpy as np
import faiss
import regex as re

from sentence_transformers import SentenceTransformer, CrossEncoder
from nltk.corpus import stopwords
from rank_bm25 import BM25Okapi

STOPWORDS = set(stopwords.words("english"))
RRF_K = 60


class Scorer:

    def __init__(self, model_name):
        self.model = SentenceTransformer(model_name)
        self.cross_encoder = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        self.index = None
        self.text_vecs = None
        self.bm25 = None
        self.corpus = None
        self._query_vec_cache = {}  # cache encoded queries

    def _structural_score(self, region_type):
        return {
            "Title": 1.0,
            "Section-header": 1.0,
            "Text": 0.9,
            "List-item": 0.7,
            "Table": 0.95,
            "Caption": 0.4,
            "Footnote": 0.1
        }.get(region_type, 0.5)

    def _lexical_score(self, q_tokens: list[str], text: str) -> float:
        if not q_tokens:
            return 0.0
        t_tokens = set(re.findall(r"\w+", text.lower()))
        overlap = len(set(q_tokens) & t_tokens)
        return overlap / len(q_tokens)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode query once and cache it for the pipeline run."""
        if query not in self._query_vec_cache:
            self._query_vec_cache[query] = self.model.encode(
                query, normalize_embeddings=True
            )
        return self._query_vec_cache[query]

    def build_index(self, units: list[dict], batch_size: int = 64):
        texts = [u["text"] for u in units]
        self.corpus = texts

        self.text_vecs = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=batch_size
        )

        for i, unit in enumerate(units):
            unit["embedding"] = self.text_vecs[i]

        dim = self.text_vecs.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.text_vecs)

        tokenized_corpus = [
            re.findall(r"\w+", text.lower())
            for text in texts
        ]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, units: list[dict], query: str, top_k: int = 200):
        if not units:
            return []

        q_tokens = re.findall(r"\w+", query.lower())
        query_vec = self.encode_query(query)  # cached

        _, faiss_indices = self.index.search(
            query_vec.reshape(1, -1), min(top_k, len(units))
        )
        faiss_ranking = {
            int(idx): rank for rank, idx in enumerate(faiss_indices[0])
        }

        bm25_scores = self.bm25.get_scores(q_tokens)
        bm25_order = np.argsort(bm25_scores)[::-1][:top_k]
        bm25_ranking = {
            int(idx): rank for rank, idx in enumerate(bm25_order)
        }

        all_indices = set(faiss_ranking.keys()) | set(bm25_ranking.keys())
        rrf_scores = {}
        for idx in all_indices:
            faiss_rrf = 1.0 / (RRF_K + faiss_ranking[idx]) if idx in faiss_ranking else 0.0
            bm25_rrf = 1.0 / (RRF_K + bm25_ranking[idx]) if idx in bm25_ranking else 0.0
            rrf_scores[idx] = faiss_rrf + bm25_rrf

        sorted_indices = sorted(
            rrf_scores, key=lambda i: rrf_scores[i], reverse=True
        )

        seen = set()
        unique = []
        for idx in sorted_indices:
            if idx >= len(units):
                continue
            unit = units[idx]
            key = (unit["doc_filename"], unit["page_number"], unit["text"])
            if key not in seen:
                unique.append(unit)
                seen.add(key)
            if len(unique) >= top_k:
                break

        return unique

    def score_and_rank(
        self,
        units: list[dict],
        query: str,
        query_vec: np.ndarray = None
    ):
        if not units:
            return []

        # Use cached vector — never re-encode if already done in retrieve
        if query_vec is None:
            query_vec = self.encode_query(query)

        text_vecs = np.array([u["embedding"] for u in units])
        sims = np.matmul(text_vecs, query_vec)

        q_tokens = [
            t for t in re.findall(r"\w+", query.lower())
            if t not in STOPWORDS
        ]

        gran_boost = {
            "sentence": 1.2,
            "paragraph": 1.1,
            "block": 1.0,
        }

        scored = []
        for i, unit in enumerate(units):
            s_embed = float(sims[i])
            s_struct = self._structural_score(unit["region_type"])
            s_conf = unit.get("confidence", 0.9)
            s_lex = self._lexical_score(q_tokens, unit["text"])
            g = gran_boost.get(unit.get("granularity", "block"), 1.0)

            score = (
                0.65 * s_embed +
                0.20 * s_lex +
                0.10 * s_struct +
                0.05 * s_conf
            ) * g

            unit["score"] = score
            unit["s_embed"] = s_embed
            scored.append(unit)

        return sorted(scored, key=lambda x: x["score"], reverse=True)

    def cross_encoder_rerank(
        self,
        units: list[dict],
        query: str,
        top_k: int = 30
    ) -> list[dict]:
        if not units:
            return []

        pairs = [(query, u["text"]) for u in units]
        scores = self.cross_encoder.predict(pairs)

        for i, unit in enumerate(units):
            unit["cross_score"] = float(scores[i])

        return sorted(
            units, key=lambda x: x["cross_score"], reverse=True
        )[:top_k]