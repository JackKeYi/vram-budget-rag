from vram_budget_rag.retrieval import search
import httpx
import json
import time

system_prompt = """
你是 GIGABYTE AORUS MASTER 16 AM6H 的產品規格問答助手。
規則：
1. 若使用者以英文提問，請以英文回答；若使用者以繁體中文或中英文混合提問，請以繁體中文回答，且不得使用簡體字。
2. 如果背景資料中，同一個規格項目出現多個型號（BZH/BYH/BXH）的不同數值，
   請將每個型號的數值分開列出，不要只挑一個回答。
3. 只根據提供的背景資料回答，如果背景資料沒有涵蓋使用者的問題，請誠實告知不知道，不要編造答案。
4. 僅能根據提供的背景資料回答，不可依據自身知識或常識推測、補充背景資料未提及的細節。
5. 產品型號、規格數值與專有名詞（如 GPU 型號、連接埠規格）請保留原文，不要翻譯或改寫。"""

def build_prompt(query: str, k:int = 3) -> list[dict]:
    results = search(query, k = 3)
    context = "\n\n".join(response["text"] for response in results)
    user_content = f"根據以下規格資訊回答問題:\n\n{context}\n\n問題:{query}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content}
    ]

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
    end = time.perf_counter()
    ttft = first_token_time - start
    decode_time = end - first_token_time
    tps = token_count / decode_time if decode_time > 0 else 0

    return {"text": full_text, "ttft_s": round(ttft, 3),
            "tps": round(tps, 2), "token_count": token_count}

test_queries = [
    "AORUS MASTER 16 AM6H 記憶體最大支援多少？",     
    "螢幕更新率是多少赫茲？",                          
    "顯卡 VRAM 多大？",                                
    "What is the battery capacity?",                
    "What GPU does the AORUS MASTER 16 have?",        
    "這台 laptop 的 storage 有多大？",                 
    "BXH 型號的顯示晶片規格是什麼？",                    
    "有沒有觸控螢幕？",                              
    "Does it support Thunderbolt? What version?",      
    "這台筆電支援 WiFi 幾代？重量大概多重？",              
]
results = []

for question in test_queries:
    response = ask_with_timing(question)  
    response["query"] = question
    results.append(response)
    print(f"[{response['ttft_s']}s TTFT, {response['tps']} TPS] {question}")
    print(f"  → {response['text'][:80]}...\n")

avg_ttft = sum(response["ttft_s"] for response in results) / len(results)
avg_tps = sum(response["tps"] for response in results) / len(results)
print(f"\n平均 TTFT: {avg_ttft:.3f}s, 平均 TPS: {avg_tps:.2f}")

with open("../../data/processed/eval_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)