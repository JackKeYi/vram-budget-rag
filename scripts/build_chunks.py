import json

all_product_types = ["BZH", "BYH", "BXH"]
with open("../data/processed/records.json", encoding="utf-8") as f:
    records = json.load(f)

def record_to_chunk(category, value, product_types):
    product_label = "全系列 BZH/BYH/BXH" if len(product_types) == len(all_product_types) else "/".join(product_types)
    return f"AORUS MASTER 16 AM6H(適用型號:{product_label})\n{category}:{value}"

chunk_records = []
for i, (category, value, product_types) in enumerate(records):
    text = record_to_chunk(category, value, product_types)
    chunk_records.append({
        "id": f"chunk_{i:03d}",
        "text": text,
        "category": category,
        "product_types": product_types,
    })

with open("../data/processed/chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunk_records, f, ensure_ascii=False, indent=2)

print(f"共產生 {len(chunk_records)}個 chunk")