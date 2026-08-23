import httpx

EMBED_URL = "http://127.0.0.1:30001/embedding"

def get_embedding(text: str) -> list[float]:
    resp = httpx.post(EMBED_URL, json={"content": text}, timeout=30).json()
    return resp[0]["embedding"][0]