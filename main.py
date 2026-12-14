"""
AeroVantage X9 RAG Technical Assistant - command line entry point.

    python main.py setup              # add / change your Gemini API key (saved to .env)
    python main.py ingest [--rebuild] # PDF -> chunks -> embeddings -> ChromaDB (once)
    python main.py ask "question"     # one question, prints the answer() dict
    python main.py chat               # interactive chat
    python main.py eval               # run Q1-Q5, compare with expected, save results/
"""

import argparse
import getpass
import json
import sys
import time
from datetime import datetime

import config

NOT_FOUND = config.NOT_FOUND
RESULTS_DIR = config.BASE_DIR / "results"
QUESTIONS_FILE = config.BASE_DIR / "questions.json"


# --------------------------------------------------------------------------- setup
def set_env_value(key: str, value: str) -> None:
    """Create or update one KEY=value line in .env, keeping the other lines."""
    lines = config.ENV_FILE.read_text().splitlines() if config.ENV_FILE.exists() else []
    lines = [line for line in lines if not line.split("=", 1)[0].strip() == key]
    lines.append(f"{key}={value}")
    config.ENV_FILE.write_text("\n".join(lines) + "\n")
    config.ENV_FILE.chmod(0o600)


def cmd_setup(_args) -> None:
    print("Gemini API key setup (get a key at https://aistudio.google.com/apikey)")
    print(f"Current key: {'set' if config.GEMINI_API_KEY else 'not set'}")
    key = getpass.getpass("Paste your GEMINI_API_KEY (input hidden, Enter to keep current): ").strip()
    if key:
        set_env_value("GEMINI_API_KEY", key)
        print("Saved GEMINI_API_KEY to .env (this file is git-ignored).")

    if config.GEMINI_API_KEY or key:
        use = input("Use Gemini for answers and embeddings? [Y/n]: ").strip().lower()
        if use in ("", "y", "yes"):
            set_env_value("LLM_PROVIDER", "gemini")
            set_env_value("EMBEDDING_PROVIDER", "gemini")
            print("Providers set to Gemini. Now run: python main.py ingest")
            return
    set_env_value("LLM_PROVIDER", "ollama")
    set_env_value("EMBEDDING_PROVIDER", "local")
    print("Providers set to offline mode (Ollama + local embeddings). Now run: python main.py ingest")


# --------------------------------------------------------------------------- ingest / ask
def cmd_ingest(args) -> None:
    from ingest import build_index

    build_index(rebuild=args.rebuild)


def print_answer(result: dict) -> None:
    print(f"Answer : {result['answer']}")
    print(f"Sources: {', '.join(result['sources']) if result['sources'] else '-'}")


def cmd_ask(args) -> None:
    from rag import answer

    question = " ".join(args.question)
    result = answer(question)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print_answer(result)


def cmd_chat(_args) -> None:
    from rag import answer

    print(f"AeroVantage X9 Technical Assistant  [LLM: {config.LLM_PROVIDER}, "
          f"embeddings: {config.EMBEDDING_PROVIDER}]  - type 'quit' to exit")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"quit", "exit", "q"}:
            break
        if question:
            print_answer(answer(question))


# --------------------------------------------------------------------------- eval
def is_correct(item: dict, result: dict) -> bool:
    if item["expected_answer"] == NOT_FOUND:
        return result["answer"] == NOT_FOUND and not result["sources"]
    text = result["answer"].lower()
    facts_ok = all(fact.lower() in text for fact in item["key_facts"])
    page_ok = any(f"page {item['expected_page']} " in s for s in result["sources"])
    return facts_ok and page_ok


def cmd_eval(_args) -> None:
    from rag import answer

    questions = json.loads(QUESTIONS_FILE.read_text())
    model = config.GEMINI_CHAT_MODEL if config.LLM_PROVIDER == "gemini" else config.OLLAMA_CHAT_MODEL
    print("=" * 78)
    print(" AeroVantage X9 RAG Assistant - Assessment Run")
    print(f" LLM: {config.LLM_PROVIDER} ({model}) | embeddings: {config.EMBEDDING_PROVIDER}"
          f" | vector DB: ChromaDB ({config.COLLECTION_NAME})")
    print("=" * 78)

    rows, passed = [], 0
    for item in questions:
        start = time.time()
        result = answer(item["question"])
        seconds = time.time() - start
        ok = is_correct(item, result)
        passed += ok
        rows.append({**item, "result": result, "correct": ok, "seconds": round(seconds, 1)})
        print(f"\n{item['id']}. {item['question']}")
        print(f"   Answer  : {result['answer']}")
        print(f"   Sources : {', '.join(result['sources']) if result['sources'] else '-'}")
        print(f"   Expected: {item['expected_answer']}")
        print(f"   Result  : {'PASS' if ok else 'FAIL'}  ({seconds:.1f}s)")

    print("\n" + "=" * 78)
    print(f" Score: {passed}/{len(questions)} correct")
    print("=" * 78)

    RESULTS_DIR.mkdir(exist_ok=True)
    run_info = {"run_at": datetime.now().isoformat(timespec="seconds"),
                "llm": f"{config.LLM_PROVIDER} ({model})",
                "embeddings": config.EMBEDDING_PROVIDER,
                "score": f"{passed}/{len(questions)}"}
    (RESULTS_DIR / "answers.json").write_text(json.dumps(
        {**run_info, "answers": {r["id"]: r["result"] for r in rows}}, indent=2, ensure_ascii=False))

    md = [f"# Assessment results\n",
          f"Run at {run_info['run_at']} - LLM: {run_info['llm']} - "
          f"embeddings: {run_info['embeddings']} - score **{run_info['score']}**\n",
          "| # | Question | Expected answer | Generated answer | Sources | Match |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        cells = [r["id"], r["question"], r["expected_answer"], r["result"]["answer"],
                 "<br>".join(r["result"]["sources"]) or "-", "✅" if r["correct"] else "❌"]
        md.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    (RESULTS_DIR / "answers.md").write_text("\n".join(md) + "\n")
    print(f" Saved results/answers.json and results/answers.md")
    if passed != len(questions):
        sys.exit(1)


# --------------------------------------------------------------------------- CLI
def main() -> None:
    parser = argparse.ArgumentParser(description="AeroVantage X9 RAG technical assistant")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="add your Gemini API key to .env").set_defaults(func=cmd_setup)
    p = sub.add_parser("ingest", help="build the ChromaDB vector store from the PDF")
    p.add_argument("--rebuild", action="store_true", help="re-embed even if the store exists")
    p.set_defaults(func=cmd_ingest)
    p = sub.add_parser("ask", help="answer one question")
    p.add_argument("question", nargs="+")
    p.add_argument("--json", action="store_true", help="print the raw answer() dict")
    p.set_defaults(func=cmd_ask)
    sub.add_parser("chat", help="interactive chat").set_defaults(func=cmd_chat)
    sub.add_parser("eval", help="run the five assessment questions").set_defaults(func=cmd_eval)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
