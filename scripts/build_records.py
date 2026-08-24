import json


# 從「HTML 結構」變成「跨型號值比對」)。相同 → 這個類別產生 1 筆 (類別, 值, ["BZH","BYH","BXH"]);不同 → 產生 3 筆，各自帶自己的型號。
def build_records(by_sku: dict) -> list[tuple[str, str, list[str]]]: # 輸出(類別, 值, ["BZH","BYH","BXH"]) 格式
    product_types = list(by_sku.keys()) # ["BZH", "BYH", "BXH"]
    categories = list(by_sku[product_types[0]].keys())
    records = []
    for category in categories:
        values = [by_sku[product_type][category] for product_type in product_types]
        if len(set(values)) == 1:
            records.append([category, values[0], product_types])
        else:
            for i, product_type in enumerate(product_types):
                records.append([category, values[i], [product_type]])
    return records

with open("../data/processed/raw_by_sku.json", encoding="utf-8") as f:
    by_sku = json.load(f)

records = build_records(by_sku)
print(f"total: {len(records)}筆")
with open("../data/processed/records.json", "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)