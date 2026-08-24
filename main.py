from vram_budget_rag.generation import ask_with_timing


def main():
    print("=== AORUS MASTER 16 AM6H 規格問答助手 ===")
    print("輸入問題（中文/英文皆可），輸入 exit 離開。\n")
    while True:
        query = input("問題 > ").strip()
        if query.lower() in ("exit", "quit"):
            break
        if not query:
            continue
        print()
        ask_with_timing(query)
        print("\n")


if __name__ == "__main__":
    main()