import json
import numpy as np
from vram_budget_rag.embedding_client import get_embedding
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

with open(DATA_DIR / "chunks.json", encoding="utf-8") as f:
    chunk_records = json.load(f)
index_matrix = np.load(DATA_DIR / "index.npy")

def search(query: str, k: int = 3) -> list[dict]:
    query_vec = np.array(get_embedding(query))
    sims = index_matrix @ query_vec / (np.linalg.norm(index_matrix, axis=1) * np.linalg.norm(query_vec))
    top_k_idx = np.argsort(-sims)[:k]
    return [chunk_records[i] for i in top_k_idx]