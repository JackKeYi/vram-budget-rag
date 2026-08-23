import json
import numpy as np
import httpx
from vram_budget_rag.embedding_client import get_embedding
with open("../data/processed/chunks.json", encoding="utf-8") as f:
    chunk_records = json.load(f)

vectors = []

for chunk in chunk_records:
    vec = get_embedding(chunk["text"])
    vectors.append(vec)
    print(f"{chunk['id']} 完成,向量長度 {len(vec)}")

index_matrix = np.array(vectors, dtype=np.float32)
np.save("../data/processed/index.npy", index_matrix)
print(f"\nindex 形狀: {index_matrix.shape}")