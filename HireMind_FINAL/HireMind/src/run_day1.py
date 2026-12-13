"""Day 1 orchestrator: runs Phase 1 (Data Gen), Phase 2 (Validation), Phase 3 (FAISS)."""

from __future__ import annotations

import json

from src.config import CANDIDATES_FILE
from src.data_gen import generate_all_day1_data
from src.data_validate import validate_all_data
from src.embeddings import (
    build_train_faiss_index,
    candidate_to_document,
    load_embedding_model,
    query_similar_candidates,
    verify_faiss_isolation,
)


def main() -> None:
    print("=== PHASE 1: SYNTHETIC DATA GENERATION ===")
    p1 = generate_all_day1_data(overwrite=False)
    print(json.dumps({"files_generated": p1["files_generated"], "counts": p1["counts"]}, indent=2))

    print("\n=== PHASE 2: DATA VALIDATION ===")
    p2 = validate_all_data(
        split_notes=p1["split_notes"],
        fit_noisy_rows=p1["fit_noisy_rows"],
        fb_noisy_rows=p1["fb_noisy_rows"],
        overwrite_metadata=True,
    )
    print(json.dumps(p2, indent=2))
    if not p2["passed"]:
        raise RuntimeError(f"Phase 2 validation failed: {p2['errors']}")

    print("\n=== PHASE 3: EMBEDDINGS AND FAISS ===")
    model = load_embedding_model()
    build_info = build_train_faiss_index(model=model)
    isolation = verify_faiss_isolation()

    candidates = json.loads(CANDIDATES_FILE.read_text(encoding="utf-8"))
    eval_sample = next(c for c in candidates if c["candidate_id"] == "C145")
    query_doc = candidate_to_document(eval_sample)
    neighbors = query_similar_candidates(query_doc, top_k=3, model=model)

    p3 = {
        "embedding_model_loaded": True,
        "index_build": {
            "index_size": build_info["index_size"],
            "embedding_dim": build_info["embedding_dim"],
            "index_dir": build_info["index_dir"],
        },
        "isolation_verification": isolation,
        "sample_query_candidate": "C145",
        "top_3_similar_train_candidates": [
            {
                "candidate_id": n["candidate_id"],
                "similarity": n["similarity"],
                "skills": n["skills"],
                "experience_years": n["experience_years"],
                "source": n["source"],
            }
            for n in neighbors
        ],
        "passed": isolation["passed"] and len(neighbors) == 3,
    }
    print(json.dumps(p3, indent=2))
    if not p3["passed"]:
        raise RuntimeError("Phase 3 FAISS verification failed!")


if __name__ == "__main__":
    main()
