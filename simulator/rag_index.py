"""Build and validate persistent, token-chunked RAG indexes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SCHEMA_VERSION = 1
MANIFEST_FILE = "manifest.json"
CHUNKS_FILE = "chunks.jsonl"
EMBEDDINGS_FILE = "embeddings.npy"
_REFERENCE_RE = re.compile(
    r"<!--\s*DOCUMENT\s+(\d+)\s+START\s*-->(.*?)"
    r"<!--\s*DOCUMENT\s+\1\s+END\s*-->",
    re.IGNORECASE | re.DOTALL,
)


class RAGIndexError(ValueError):
    """Raised when a persistent RAG index is missing or incompatible."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reference_documents(text: str) -> list[tuple[int, str]]:
    """Return existing reference-document blocks, or the whole file as reference 1."""
    matches = [(int(number), body.strip()) for number, body in _REFERENCE_RE.findall(text)]
    return matches or [(1, text.strip())]


def chunk_reference(
    text: str,
    tokenizer: Any,
    chunk_size: int,
    chunk_overlap: int,
) -> Iterable[dict[str, Any]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= overlap < chunk_size")

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    step = chunk_size - chunk_overlap
    for start in range(0, len(token_ids), step):
        end = min(start + chunk_size, len(token_ids))
        ids = token_ids[start:end]
        if not ids:
            break
        yield {
            "start_token": start,
            "end_token": end,
            "token_count": len(ids),
            "text": tokenizer.decode(ids, skip_special_tokens=True).strip(),
        }
        if end == len(token_ids):
            break


def make_chunks(
    rag_dir: Path,
    tokenizer: Any,
    chunk_size: int = 400,
    chunk_overlap: int = 64,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    index_path = rag_dir / "_index.json"
    try:
        source_index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RAGIndexError(f"Cannot read source RAG index {index_path}: {exc}") from exc
    if not isinstance(source_index, list) or not source_index:
        raise RAGIndexError(f"Source RAG index must be a nonempty JSON list: {index_path}")

    chunks: list[dict[str, Any]] = []
    hashes = {"_index.json": sha256_file(index_path)}
    for entry in source_index:
        disease = entry.get("name")
        filename = entry.get("file")
        if not disease or not filename:
            raise RAGIndexError("Every source _index.json entry needs 'name' and 'file'")
        source_path = rag_dir / filename
        if not source_path.is_file():
            raise RAGIndexError(f"Source RAG document does not exist: {source_path}")
        hashes[filename] = sha256_file(source_path)
        source_text = source_path.read_text(encoding="utf-8")
        for reference_number, reference_text in reference_documents(source_text):
            for part in chunk_reference(
                reference_text, tokenizer, chunk_size, chunk_overlap
            ):
                chunk_id = f"chunk-{len(chunks):06d}"
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "disease": disease,
                        "source_file": filename,
                        "reference_number": reference_number,
                        **part,
                    }
                )
    if not chunks:
        raise RAGIndexError(f"No nonempty chunks were produced from {rag_dir}")
    return chunks, hashes


def embedding_text(chunk: dict[str, Any]) -> str:
    return (
        f"Disease: {chunk['disease']}\n"
        f"Source: {chunk['source_file']}\n"
        f"Reference document: {chunk['reference_number']}\n\n"
        f"{chunk['text']}"
    )


def embed_chunks(chunks: list[dict[str, Any]], client: Any, batch_size: int) -> np.ndarray:
    if batch_size <= 0:
        raise ValueError("embedding_batch_size must be positive")
    batches = []
    for start in range(0, len(chunks), batch_size):
        texts = [embedding_text(chunk) for chunk in chunks[start : start + batch_size]]
        embedded = client.sync_embed(texts)
        if embedded is None or len(embedded) != len(texts):
            raise RAGIndexError("Embedding server returned an unexpected number of vectors")
        batches.append(np.asarray(embedded, dtype=np.float32))
    embeddings = np.concatenate(batches, axis=0)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise RAGIndexError("Embedding output must be a two-dimensional matrix")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(embeddings).all():
        raise RAGIndexError("Embedding output contains zero or non-finite vectors")
    return (embeddings / norms).astype(np.float32)


def _atomic_write_text(path: Path, text: str) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_write_npy(path: Path, embeddings: np.ndarray) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    try:
        with open(temporary, "wb") as handle:
            np.save(handle, embeddings, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def write_index(
    output_dir: Path,
    rag_dir: Path,
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
    source_hashes: dict[str, str],
    retriever_model: str,
    tokenizer_name: str,
    chunk_size: int,
    chunk_overlap: int,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    # The manifest is the validity marker and is replaced only after both payloads.
    manifest_path = output_dir / MANIFEST_FILE
    if manifest_path.exists():
        manifest_path.unlink()
    _atomic_write_text(
        output_dir / CHUNKS_FILE,
        "".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks),
    )
    _atomic_write_npy(output_dir / EMBEDDINGS_FILE, embeddings)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "retriever_model": retriever_model,
        "tokenizer": tokenizer_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_dimension": int(embeddings.shape[1]),
        "chunk_count": len(chunks),
        "source_rag_dir": str(rag_dir.resolve()),
        "source_hashes": source_hashes,
    }
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")
    return manifest


def rebuild_command(index_dir: Path, manifest: dict[str, Any] | None = None) -> str:
    manifest = manifest or {}
    rag_dir = manifest.get("source_rag_dir", "/path/to/rag_docs")
    model = manifest.get("retriever_model", "BAAI/bge-m3")
    chunk_size = manifest.get("chunk_size", 400)
    overlap = manifest.get("chunk_overlap", 64)
    return (
        "python src/build_rag_index.py "
        f"--rag-dir {rag_dir} --output-dir {index_dir} "
        f"--retriever-url http://127.0.0.1:8000 --retriever-model {model} "
        f"--chunk-size {chunk_size} --chunk-overlap {overlap}"
    )

