import json
from pathlib import Path

from vram_budget_rag.generation import ask_with_timing

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_RESULTS_PATH = PROJECT_ROOT / "data" / "processed" / "eval_results.json"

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

avg_ttft = sum(r["ttft_s"] for r in results) / len(results)
avg_tps = sum(r["tps"] for r in results) / len(results)
print(f"\n平均 TTFT: {avg_ttft:.3f}s, 平均 TPS: {avg_tps:.2f}")

with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)