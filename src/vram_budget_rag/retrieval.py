import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from vram_budget_rag.embedding_client import get_embedding

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

with open(DATA_DIR / "chunks.json", encoding="utf-8") as f:
    chunk_records = json.load(f)
index_matrix = np.load(DATA_DIR / "index.npy")

all_product_types = ["BZH", "BYH", "BXH"]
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
    # 若查詢中明確出現已知型號代號，且該代號對應的類別本身就是「因型號而異」的類別，才強制加入該型號在該類別下的 chunk
    for product_type in all_product_types:
        if product_type in query:
            for chunk in chunk_records:
                same_category_chunks = category_to_chunks[chunk["category"]]
                if len(same_category_chunks) > 1 and product_type in chunk["product_types"] and chunk["id"] not in seen_ids:
                    augmented_results.append(chunk)
                    seen_ids.add(chunk["id"])

    return augmented_results