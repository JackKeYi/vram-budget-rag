import json
import re
import time

import httpx

from vram_budget_rag.retrieval import search

system_prompt = """
你是 GIGABYTE AORUS MASTER 16 AM6H 的產品規格問答助手。
規則：
1. 若使用者以英文提問，請全程以英文回答，不論答案項目多寡或內容多複雜，都不可中途切換成中文；
   若使用者以繁體中文或中英文混合提問，請以繁體中文回答，且不得出現任何簡體字，包含專有名詞或補充說明的部分也要逐字確認。
2. 如果背景資料中，同一個規格項目出現多個型號（BZH/BYH/BXH）的不同數值，
   請將每個型號的數值分開列出，不要只挑一個回答。
3. 只根據提供的背景資料回答，如果背景資料沒有涵蓋使用者的問題，請誠實告知不知道，不要編造答案。
4. 僅能根據提供的背景資料回答，不可依據自身知識或常識推測、補充背景資料未提及的細節。
5. 產品型號、規格數值與專有名詞（如 GPU 型號、連接埠規格）請保留原文，不要翻譯或改寫。"""

CJK_RE = re.compile(r'[\u4e00-\u9fff]')
FEW_SHOT_ENGLISH = [
    {"role": "user", "content": "根據以下規格資訊回答問題:\n\nAORUS MASTER 16 AM6H(適用型號:全系列)\n通訊:WIFI 7 (802.11be 2x2)\nLAN: 1G\nBluetooth v5.4\n\n問題:What connectivity options does it support?"},
    {"role": "assistant", "content": "The AORUS MASTER 16 AM6H supports the following connectivity options:\n- WiFi 7 (802.11be 2x2)\n- LAN: 1G\n- Bluetooth v5.4"},
]

def build_prompt(query: str, k:int = 3) -> list[dict]:
    results = search(query, k = k)
    context = "\n\n".join(response["text"] for response in results)
    user_content = f"根據以下規格資訊回答問題:\n\n{context}\n\n問題:{query}"

    messages = [{"role": "system", "content": system_prompt}]
    if not CJK_RE.search(query):
        messages.extend(FEW_SHOT_ENGLISH)
    messages.append({"role": "user", "content": user_content})
    return messages

def ask_with_timing(query: str, k: int = 3) -> dict:
    messages = build_prompt(query, k=k)
    start = time.perf_counter()
    first_token_time = None
    token_count = 0
    full_text = ""

    with httpx.stream("POST", "http://127.0.0.1:30000/v1/chat/completions",
                       json={"model": "qwen3-4b", "messages": messages,
                             "max_tokens": 300, "stream": True},
                       timeout=60) as resp:
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            data = line[len("data: "):]
            if data.strip() == "[DONE]":
                break
            chunk = json.loads(data)
            delta = chunk["choices"][0]["delta"].get("content", "")
            if delta:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                token_count += 1
                full_text += delta
                print(delta, end="", flush=True)
    end = time.perf_counter()
    ttft = first_token_time - start
    decode_time = end - first_token_time
    tps = token_count / decode_time if decode_time > 0 else 0

    return {"text": full_text, "ttft_s": round(ttft, 3),
            "tps": round(tps, 2), "token_count": token_count}

