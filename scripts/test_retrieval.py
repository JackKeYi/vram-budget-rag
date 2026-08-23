from vram_budget_rag.retrieval import search

for q in ["顯卡 VRAM 多大", "What GPU does the AORUS MASTER 16 have?", "記憶體最大多少"]:
    print(f"\n問題: {q}")
    for r in search(q, k=3):
        print(f"  [{r['category']}] {r['text'][:40]}...")