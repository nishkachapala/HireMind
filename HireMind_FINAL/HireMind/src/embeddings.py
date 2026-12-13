"""Local Hugging Face embeddings and train-only FAISS candidate retrieval."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import (
    ARTIFACTS_DIR,
    BANNED_PII_FIELDS,
    CANDIDATES_FILE,
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_DIR,
    TEST_SPLIT_IDS_FILE,
)

LOCAL_EMBEDDING_DIR = ARTIFACTS_DIR / "all-MiniLM-L6-v2"

_PII_PATTERNS = [
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?){1,2}\d{4}\b"),
    re.compile(r"\b(?:age|aged)\s*[:=]?\s*\d{2}\b", re.IGNORECASE),
    re.compile(r"\b(?:gender|sex|religion|caste)\s*[:=]\s*[A-Za-z]+\b", re.IGNORECASE),
]

_MODEL_CACHE: Optional[SentenceTransformer] = None


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load and cache the local Hugging Face SentenceTransformer model."""
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        source = str(LOCAL_EMBEDDING_DIR) if LOCAL_EMBEDDING_DIR.exists() else model_name
        _MODEL_CACHE = SentenceTransformer(source)
    return _MODEL_CACHE


def sanitize_candidate_record(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of a candidate record with all PII fields and patterns stripped."""
    cleaned = {
        k: v for k, v in candidate.items() if k.lower() not in BANNED_PII_FIELDS
    }
    resume_text = str(cleaned.get("resume_text") or "")
    for pattern in _PII_PATTERNS:
        resume_text = pattern.sub("[REDACTED]", resume_text)
    cleaned["resume_text"] = resume_text.strip()
    return cleaned


def candidate_to_document(candidate: Dict[str, Any]) -> str:
    """Build a deterministic, PII-free text representation for embedding."""
    safe = sanitize_candidate_record(candidate)
    skills = ", ".join(safe.get("skills") or []) or "none"
    exp = safe.get("experience_years")
    exp_str = "missing" if exp is None else f"{exp} years"
    projects = "; ".join(safe.get("projects") or []) or "none"
    resume = safe.get("resume_text") or "none"
    return (
        f"Skills: {skills}. Experience: {exp_str}. "
        f"Projects: {projects}. Summary: {resume}"
    )


def embed_texts(
    texts: Sequence[str],
    model: Optional[SentenceTransformer] = None,
) -> np.ndarray:
    """Encode texts into L2-normalized float32 embeddings."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    encoder = model or load_embedding_model()
    vectors = encoder.encode(
        list(texts),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def compute_max_project_similarity(
    candidate_projects: Sequence[str],
    preferred_projects: Sequence[str],
    model: Optional[SentenceTransformer] = None,
) -> Tuple[float, Tuple[str, str]]:
    """Compute highest cosine similarity between candidate and preferred projects."""
    cand_list = [p.strip() for p in candidate_projects if p and p.strip()]
    pref_list = [p.strip() for p in preferred_projects if p and p.strip()]
    if not cand_list or not pref_list:
        return 0.0, ("", "")

    cand_vecs = embed_texts(cand_list, model=model)
    pref_vecs = embed_texts(pref_list, model=model)
    sim_matrix = np.matmul(cand_vecs, pref_vecs.T)
    best_idx = np.unravel_index(np.argmax(sim_matrix), sim_matrix.shape)
    best_score = float(np.clip(sim_matrix[best_idx], -1.0, 1.0))
    return round(best_score, 4), (cand_list[best_idx[0]], pref_list[best_idx[1]])


def build_train_faiss_index(
    candidates_path: Path = CANDIDATES_FILE,
    split_ids_path: Path = TEST_SPLIT_IDS_FILE,
    index_dir: Path = FAISS_INDEX_DIR,
    model: Optional[SentenceTransformer] = None,
) -> Dict[str, Any]:
    """Build and persist a FAISS IndexFlatIP exclusively from training candidates."""
    candidates: List[Dict[str, Any]] = json.loads(
        candidates_path.read_text(encoding="utf-8")
    )
    split_data: Dict[str, Any] = json.loads(
        split_ids_path.read_text(encoding="utf-8")
    )

    train_ids = set(split_data["train_candidate_ids"])
    test_ids = set(split_data["test_candidate_ids"])
    eval_ids = set(split_data["eval_candidate_ids"])

    # Safety assertions: never leak test or evaluation candidates into FAISS
    assert train_ids.isdisjoint(test_ids), "Train and test IDs overlap!"
    assert train_ids.isdisjoint(eval_ids), "Train and eval IDs overlap!"

    train_candidates = [
        sanitize_candidate_record(c)
        for c in candidates
        if c["candidate_id"] in train_ids
        and c.get("resume_text")
        and c.get("skills")
    ]
    indexed_ids = [c["candidate_id"] for c in train_candidates]
    assert set(indexed_ids).isdisjoint(test_ids), "Test candidate leaked into FAISS!"
    assert set(indexed_ids).isdisjoint(eval_ids), "Eval candidate leaked into FAISS!"

    docs = [candidate_to_document(c) for c in train_candidates]
    vectors = embed_texts(docs, model=model)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "candidates.index"))

    metadata = [
        {
            "candidate_id": c["candidate_id"],
            "skills": c["skills"],
            "experience_years": c["experience_years"],
            "projects": c["projects"],
            "summary": c["resume_text"][:200],
            "source": "faiss_train_index",
        }
        for c in train_candidates
    ]
    (index_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (index_dir / "indexed_ids.json").write_text(
        json.dumps(indexed_ids, indent=2), encoding="utf-8"
    )

    return {
        "index_size": index.ntotal,
        "embedding_dim": dim,
        "indexed_candidate_ids": indexed_ids,
        "test_excluded": set(indexed_ids).isdisjoint(test_ids),
        "eval_excluded": set(indexed_ids).isdisjoint(eval_ids),
        "index_dir": str(index_dir),
    }


def query_similar_candidates(
    query_text: str,
    top_k: int = 3,
    index_dir: Path = FAISS_INDEX_DIR,
    model: Optional[SentenceTransformer] = None,
    exclude_candidate_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieve top-k similar training candidates from the persisted FAISS index."""
    index = faiss.read_index(str(index_dir / "candidates.index"))
    metadata: List[Dict[str, Any]] = json.loads(
        (index_dir / "metadata.json").read_text(encoding="utf-8")
    )

    query_vec = embed_texts([query_text], model=model)
    fetch_k = min(len(metadata), top_k + (1 if exclude_candidate_id else 0))
    scores, indices = index.search(query_vec, fetch_k)

    results: List[Dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        item = dict(metadata[idx])
        if exclude_candidate_id and item["candidate_id"] == exclude_candidate_id:
            continue
        item["similarity"] = round(float(score), 4)
        results.append(item)
        if len(results) >= top_k:
            break
    return results


def verify_faiss_isolation(
    index_dir: Path = FAISS_INDEX_DIR,
    split_ids_path: Path = TEST_SPLIT_IDS_FILE,
) -> Dict[str, Any]:
    """Verify saved FAISS index contains zero test or evaluation candidates."""
    indexed_ids = set(
        json.loads((index_dir / "indexed_ids.json").read_text(encoding="utf-8"))
    )
    split_data = json.loads(split_ids_path.read_text(encoding="utf-8"))
    test_ids = set(split_data["test_candidate_ids"])
    eval_ids = set(split_data["eval_candidate_ids"])
    train_ids = set(split_data["train_candidate_ids"])

    test_overlap = sorted(indexed_ids & test_ids)
    eval_overlap = sorted(indexed_ids & eval_ids)
    non_train = sorted(indexed_ids - train_ids)

    return {
        "indexed_count": len(indexed_ids),
        "test_overlap": test_overlap,
        "eval_overlap": eval_overlap,
        "non_train_in_index": non_train,
        "passed": not test_overlap and not eval_overlap and not non_train,
    }
