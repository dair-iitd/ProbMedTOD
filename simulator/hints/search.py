import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple

import numpy as np
from pydantic import Field, create_model

from rag_index import (
    CHUNKS_FILE,
    EMBEDDINGS_FILE,
    MANIFEST_FILE,
    SCHEMA_VERSION,
    RAGIndexError,
    rebuild_command,
    sha256_file,
)


SEARCH_QUERY_PROMPT = """You are a diagnostic retrieval assistant supporting a RAG-based clinical agent.

### KNOWLEDGE BASE

Documents cover the following diseases: {{diseases}}
Available evidence groupings: {{sections}}

---

### TASK

Analyze the complete conversation and generate:

1. **Hypotheses** — 3-5 candidate diseases from the list above, most likely first.
2. **Queries** — exactly three concise, complementary retrieval queries:
   - one describing the patient's clinical phenotype, including important positives and negatives;
   - one comparing the candidate diagnoses using their most discriminating features;
   - one targeting the most important unresolved clinical concept, risk factor, or red flag.

Each query must be independently meaningful. Do not produce synonyms or paraphrases of
the same query, and seek diagnostic evidence rather than treatment information.

---

### OUTPUT

```json
{
  "hypotheses": ["Disease A", "Disease B", "Disease C"],
  "queries": [
    "persistent productive cough, exertional dyspnea, smoking history, no fever or orthopnea",
    "features distinguishing chronic bronchitis, asthma, and heart failure",
    "episodic versus persistent symptoms, triggers, and nocturnal variation"
  ]
}
```

### CONVERSATION

{{history}}
"""


def build_query_output_model(diagnoses: List[str]):
    if not diagnoses:
        raise ValueError("diagnoses cannot be empty")

    diagnoses_list = sorted(set(diagnoses))
    DiagnosesLiteral = Literal.__getitem__(tuple(diagnoses_list))
    minimum_hypotheses = min(3, len(diagnoses_list))
    return create_model(
        "QueryOutput",
        hypotheses=(
            List[DiagnosesLiteral],
            Field(..., min_length=minimum_hypotheses, max_length=5),
        ),
        queries=(List[str], Field(..., min_length=3, max_length=3)),
    )


class SearchAgent:
    def __init__(
        self,
        index_dir: str = None,
        top_k: int = 5,
        client=None,
        query_client=None,
        temperature=0.0,
        max_tokens=512,
        enable_thinking=False,
        chunk_size: int = 400,
        chunk_overlap: int = 64,
        rag_token_budget: int = 4096,
    ):
        assert query_client is not None, "query_client must be provided"
        assert client is not None, "client must be provided"
        if not index_dir:
            raise ValueError("index_dir must be provided")
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        self.index_dir = Path(index_dir)
        self.client = client
        self.query_client = query_client
        self._session_id = str(uuid.uuid4())
        self.top_k = top_k
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.BUDGET = 5000  # Legacy whole-document index budget, in words.
        self.rag_token_budget = rag_token_budget
        self.candidate_k = 12
        self.max_chunks_per_disease = 2
        self.tokenizer = None

        if (self.index_dir / MANIFEST_FILE).is_file():
            self.index_kind = "persistent_chunks"
            self._load_persistent_index(chunk_size, chunk_overlap)
        elif any(
            (self.index_dir / filename).exists()
            for filename in (CHUNKS_FILE, EMBEDDINGS_FILE)
        ):
            raise RAGIndexError(
                "Persistent RAG payload exists without a manifest and is incomplete. "
                f"Rebuild it with: {rebuild_command(self.index_dir)}"
            )
        else:
            self.index_kind = "legacy"
            self._load_legacy_index()

        self.diseases = sorted(set(entry["name"] for entry in self.index))
        self.sections = sorted(set(entry["section"] for entry in self.index))
        self.output_type = build_query_output_model(self.diseases)
        print(f"Loaded {len(self.index)} entries from {self.index_kind} RAG index.")

    def _load_legacy_index(self) -> None:
        index_file = self.index_dir / "_index.json"
        with index_file.open("r", encoding="utf-8") as handle:
            self.index = json.load(handle)
        for entry in self.index:
            filename = entry["file"]
            with (self.index_dir / filename).open("r", encoding="utf-8") as handle:
                content = handle.read()
            entry["content"] = content
            entry["word_cnt"] = len(content.split())
            if "section" not in entry:
                raise RAGIndexError(
                    f"Legacy index entry {filename!r} has no 'section'. Build a persistent "
                    f"chunk index with: {rebuild_command(self.index_dir)}"
                )
        contents = [entry["content"] for entry in self.index]
        self.embeds = np.asarray(self.client.sync_embed(contents))

    def _load_persistent_index(self, chunk_size: int, chunk_overlap: int) -> None:
        manifest_path = self.index_dir / MANIFEST_FILE
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RAGIndexError(f"Cannot read persistent RAG manifest: {exc}") from exc
        command = rebuild_command(self.index_dir, manifest)

        required = {
            "schema_version",
            "retriever_model",
            "tokenizer",
            "chunk_size",
            "chunk_overlap",
            "embedding_dimension",
            "chunk_count",
            "source_rag_dir",
            "source_hashes",
        }
        missing = sorted(required - manifest.keys())
        if missing:
            raise RAGIndexError(
                f"Persistent RAG manifest is missing {missing}. Rebuild it with: {command}"
            )
        expected_model = getattr(self.client, "model_name", None)
        mismatches = []
        if manifest["schema_version"] != SCHEMA_VERSION:
            mismatches.append("schema version")
        if expected_model and manifest["retriever_model"] != expected_model:
            mismatches.append("retriever model")
        if manifest["tokenizer"] != manifest["retriever_model"]:
            mismatches.append("tokenizer")
        if manifest["chunk_size"] != chunk_size:
            mismatches.append("chunk size")
        if manifest["chunk_overlap"] != chunk_overlap:
            mismatches.append("chunk overlap")
        if mismatches:
            raise RAGIndexError(
                f"Persistent RAG index has incompatible {', '.join(mismatches)}. "
                f"Rebuild it with: {command}"
            )

        source_dir = Path(manifest["source_rag_dir"])
        for filename, expected_hash in manifest["source_hashes"].items():
            source_path = source_dir / filename
            if not source_path.is_file() or sha256_file(source_path) != expected_hash:
                raise RAGIndexError(
                    f"Persistent RAG index is stale because {source_path} changed or is "
                    f"missing. Rebuild it with: {command}"
                )

        chunks_path = self.index_dir / CHUNKS_FILE
        embeddings_path = self.index_dir / EMBEDDINGS_FILE
        try:
            with chunks_path.open("r", encoding="utf-8") as handle:
                chunks = [json.loads(line) for line in handle if line.strip()]
            embeddings = np.load(embeddings_path, allow_pickle=False)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise RAGIndexError(
                f"Persistent RAG index payload is unreadable. Rebuild it with: {command}"
            ) from exc

        chunk_count = manifest["chunk_count"]
        dimension = manifest["embedding_dimension"]
        if (
            len(chunks) != chunk_count
            or embeddings.ndim != 2
            or embeddings.shape != (chunk_count, dimension)
            or embeddings.dtype != np.float32
            or not np.isfinite(embeddings).all()
        ):
            raise RAGIndexError(
                f"Persistent RAG chunks and embeddings are misaligned or corrupt. "
                f"Rebuild them with: {command}"
            )
        norms = np.linalg.norm(embeddings, axis=1)
        if not np.allclose(norms, 1.0, rtol=1e-4, atol=1e-5):
            raise RAGIndexError(
                f"Persistent RAG embeddings are not normalized. Rebuild them with: {command}"
            )
        expected_ids = [f"chunk-{index:06d}" for index in range(chunk_count)]
        if [chunk.get("chunk_id") for chunk in chunks] != expected_ids:
            raise RAGIndexError(
                f"Persistent RAG chunk IDs are not deterministic and aligned. "
                f"Rebuild them with: {command}"
            )

        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(manifest["tokenizer"])
        self.manifest = manifest
        self.index = [
            {
                **chunk,
                "name": chunk["disease"],
                "section": f"reference document {chunk['reference_number']}",
                "content": chunk["text"],
            }
            for chunk in chunks
        ]
        self.embeds = embeddings

    async def get_queries(
        self, history: List[Tuple[str, str]], diseases: List[str] = None
    ) -> Dict[str, Any]:
        if diseases is not None:
            diseases_str = " | ".join(diseases)
            output_type = build_query_output_model(diseases)
        else:
            diseases_str = " | ".join(self.diseases)
            output_type = self.output_type

        sections_str = " | ".join(self.sections)
        history_str = "\n".join(f"{role}: {text}" for role, text in history)
        prompt = SEARCH_QUERY_PROMPT.replace("{{diseases}}", diseases_str)
        prompt = prompt.replace("{{sections}}", sections_str)
        prompt = prompt.replace("{{history}}", history_str)
        return await self.query_client.generate_with_retries(
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            output_type=output_type,
            max_tokens=self.max_tokens,
            enable_thinking=self.enable_thinking,
            output_context=None,
            session_id=self._session_id,
        )

    @staticmethod
    def _normalized_query_embedding(vector: Any) -> np.ndarray:
        result = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(result)
        if result.ndim != 1 or not np.isfinite(result).all() or norm == 0:
            raise RAGIndexError("Query embedding is zero, non-finite, or malformed")
        return result / norm

    @staticmethod
    def _overlaps(first: dict[str, Any], second: dict[str, Any]) -> bool:
        return (
            first["source_file"] == second["source_file"]
            and first["reference_number"] == second["reference_number"]
            and first["start_token"] < second["end_token"]
            and second["start_token"] < first["end_token"]
        )

    @staticmethod
    def _format_chunk(entry: dict[str, Any]) -> str:
        return (
            f"[Retrieved evidence: {entry['chunk_id']}]\n"
            f"Disease: {entry['disease']}\n"
            f"Source: {entry['source_file']}, reference document "
            f"{entry['reference_number']}\n\n{entry['text']}"
        )

    def _token_count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _trim_to_budget(self, text: str) -> str:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= self.rag_token_budget:
            return text
        return self.tokenizer.decode(
            ids[: self.rag_token_budget], skip_special_tokens=True
        ).strip()

    def _select_chunks(self, ranked_indices: np.ndarray) -> List[str]:
        selected_entries: list[dict[str, Any]] = []
        selected_texts: list[str] = []
        disease_counts: dict[str, int] = {}
        final_k = min(max(self.top_k, 0), 8)

        for idx in ranked_indices[: self.candidate_k]:
            entry = self.index[int(idx)]
            disease = entry["disease"]
            if disease_counts.get(disease, 0) >= self.max_chunks_per_disease:
                continue
            if any(self._overlaps(entry, prior) for prior in selected_entries):
                continue
            formatted = self._format_chunk(entry)
            # DDX uses the longer separator; measuring the exact joined string keeps
            # both doctor prompts inside the same hard evidence budget.
            proposed = "\n----\n".join([*selected_texts, formatted])
            if self._token_count(proposed) > self.rag_token_budget:
                continue
            selected_entries.append(entry)
            selected_texts.append(formatted)
            disease_counts[disease] = disease_counts.get(disease, 0) + 1
            if len(selected_texts) >= final_k:
                break

        if not selected_texts and len(ranked_indices):
            selected_texts.append(
                self._trim_to_budget(self._format_chunk(self.index[int(ranked_indices[0])]))
            )
        return selected_texts

    def _rank_chunks(self, query_vectors: np.ndarray) -> np.ndarray:
        """Fuse three complementary rankings without max-score domination."""
        similarities = np.dot(query_vectors, self.embeds.T)
        per_query_rankings = np.argsort(-similarities, axis=1, kind="stable")
        candidate_indices = set()
        for ranking in per_query_rankings:
            candidate_indices.update(int(idx) for idx in ranking[: self.candidate_k])

        # Reciprocal-rank fusion is insensitive to score-scale differences among
        # queries and rewards chunks that are useful for more than one intent.
        rrf_constant = 60.0
        fused_scores = {idx: 0.0 for idx in candidate_indices}
        for ranking in per_query_rankings:
            positions = np.empty(len(ranking), dtype=np.int64)
            positions[ranking] = np.arange(len(ranking))
            for idx in candidate_indices:
                fused_scores[idx] += 1.0 / (rrf_constant + positions[idx] + 1.0)
        return np.asarray(
            sorted(candidate_indices, key=lambda idx: (-fused_scores[idx], idx)),
            dtype=np.int64,
        )

    async def get_documents(
        self, history: List[Tuple[str, str]], diseases=None
    ) -> List[str]:
        output = await self.get_queries(history, diseases)
        if output is None:
            print("Falling back to heuristic query generation.")
            queries = ["\n".join(f"{role}: {text}" for role, text in history)]
        else:
            queries = output.queries

        embedded_queries = self.client.sync_embed(queries)
        if embedded_queries is None or len(embedded_queries) != len(queries):
            raise RAGIndexError("Embedding server returned an unexpected query count")
        query_vectors = np.stack(
            [self._normalized_query_embedding(vector) for vector in embedded_queries]
        )
        if self.embeds.ndim != 2 or self.embeds.shape[1] != query_vectors.shape[1]:
            raise RAGIndexError("Query and index embedding dimensions do not match")
        ranked_indices = self._rank_chunks(query_vectors)

        if self.index_kind == "persistent_chunks":
            return self._select_chunks(ranked_indices)

        topk_indices = ranked_indices[: self.top_k]
        consumption = 0
        kept = []
        for idx in topk_indices:
            word_count = self.index[int(idx)]["word_cnt"]
            if kept and consumption + word_count > self.BUDGET:
                break
            kept.append(int(idx))
            consumption += word_count
            if consumption >= self.BUDGET:
                break
        return [self.index[idx]["content"] for idx in kept]
