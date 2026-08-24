import json
import re
from html.parser import HTMLParser
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

RAW_HTML_PATH = PROJECT_ROOT / "data" / "raw" / "aorus_master_16_am6h.html"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "raw_by_sku.json"

NUXT_DATA_RE = re.compile(
    r'<script[^>]*id="__NUXT_DATA__"[^>]*>(.*?)</script>', re.DOTALL
)

SKU_TITLE_MAP = {
    "AORUS MASTER 16 BZH": "BZH",
    "AORUS MASTER 16 BYH": "BYH",
    "AORUS MASTER 16 BXH": "BXH",
}


class HTMLToText(HTMLParser):
    """Converts <br> to newlines and drops all other tags, keeping text."""

    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "br":
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag == "br":
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)

    def get_text(self):
        return "".join(self.parts)


def clean_html_fragment(fragment: str) -> str:
    parser = HTMLToText()
    parser.feed(fragment)
    parser.close()
    text = parser.get_text()
    # Collapse repeated blank lines / trailing whitespace left by stripped tags.
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def load_nuxt_payload(html_path: Path) -> list:
    html = html_path.read_text(encoding="utf-8")
    match = NUXT_DATA_RE.search(html)
    if not match:
        raise ValueError(f"Could not find __NUXT_DATA__ script tag in {html_path}")
    return json.loads(match.group(1))


def resolve(payload: list, value):
    """Resolve an index reference into its value; ints in this payload are
    always references into the top-level array."""
    if isinstance(value, int) and 0 <= value < len(payload):
        return payload[value]
    return value


def find_sku_blocks(payload: list) -> list:
    """Find every object in the payload with productId/title/specItem keys."""
    blocks = []
    for item in payload:
        if (
            isinstance(item, dict)
            and "productId" in item
            and "title" in item
            and "specItem" in item
        ):
            blocks.append(item)
    return blocks


def extract_specs_for_block(payload: list, block: dict) -> dict:
    spec_indices = resolve(payload, block["specItem"])
    specs = {}
    for spec_idx in spec_indices:
        spec_obj = resolve(payload, spec_idx)
        title = resolve(payload, spec_obj["itemTitle"])
        content = resolve(payload, spec_obj["itemContent"])
        specs[title] = clean_html_fragment(content)
    return specs


def main():
    payload = load_nuxt_payload(RAW_HTML_PATH)
    blocks = find_sku_blocks(payload)

    if len(blocks) != len(SKU_TITLE_MAP):
        raise ValueError(
            f"Expected {len(SKU_TITLE_MAP)} SKU blocks, found {len(blocks)}"
        )

    result = {}
    for block in blocks:
        title = resolve(payload, block["title"])
        if title not in SKU_TITLE_MAP:
            raise ValueError(f"Unrecognized SKU title: {title!r}")
        sku = SKU_TITLE_MAP[title]
        if sku in result:
            raise ValueError(f"Duplicate SKU block for {sku} ({title!r})")
        result[sku] = extract_specs_for_block(payload, block)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Wrote {OUTPUT_PATH}\n")
    category_lists = {}
    for sku, specs in result.items():
        categories = list(specs.keys())
        category_lists[sku] = categories
        print(f"{sku}: {len(categories)} spec categories")

    print()
    skus = list(category_lists.keys())
    reference = category_lists[skus[0]]
    all_match = all(category_lists[sku] == reference for sku in skus)
    print(f"Category names identical across all SKUs (order + naming): {all_match}\n")

    for sku, categories in category_lists.items():
        print(f"[{sku}] categories:")
        for c in categories:
            print(f"  - {c}")
        print()


if __name__ == "__main__":
    main()
