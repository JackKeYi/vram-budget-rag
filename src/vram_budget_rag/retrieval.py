import json
import numpy as np
from collections import defaultdict
from vram_budget_rag.embedding_client import get_embedding
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

with open(DATA_DIR / "chunks.json", encoding="utf-8") as f:
    chunk_records = json.load(f)
index_matrix = np.load(DATA_DIR / "index.npy")

# 建立「類別 -> 該類別所有 chunk」的對照表，供 search() 做同類別自動補齊使用
category_to_chunks = defaultdict(list)
for chunk in chunk_records:
    category_to_chunks[chunk["category"]].append(chunk)

def search(query: str, k: int = 3) -> list[dict]:
    query_vec = np.array(get_embedding(query))
    sims = index_matrix @ query_vec / (np.linalg.norm(index_matrix, axis=1) * np.linalg.norm(query_vec))
    top_k_idx = np.argsort(-sims)[:k]
    top_k_chunks = [chunk_records[i] for i in top_k_idx]

    seen_ids = {chunk["id"] for chunk in top_k_chunks}
    augmented_results = list(top_k_chunks)
    for chunk in top_k_chunks:
        same_category_chunks = category_to_chunks[chunk["category"]]
        if len(same_category_chunks) > 1:   # 這個類別本來就有多個型號版本，不是共用的就一次補齊這個類別的所有型號資料
            for candidate in same_category_chunks:
                if candidate["id"] not in seen_ids:
                    augmented_results.append(candidate)
                    seen_ids.add(candidate["id"])
    return augmented_results