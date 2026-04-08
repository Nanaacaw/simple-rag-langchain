from __future__ import annotations

import argparse
from pathlib import Path

from .rag import SimpleRAG, unique_sources


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ask questions over a local RAG index.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/knowledge_base"),
        help="Directory containing .md or .txt files.",
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Question to ask. If omitted, starts interactive mode.",
    )
    parser.add_argument(
        "--hide-sources",
        action="store_true",
        help="Do not print retrieved sources.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rag = SimpleRAG(args.data_dir)

    print(
        f"Indexed {rag.source_count} source files into {rag.chunk_count} chunks from "
        f"{args.data_dir}"
    )

    if args.question:
        run_once(rag, args.question, not args.hide_sources)
        return

    run_repl(rag, not args.hide_sources)


def run_once(rag: SimpleRAG, question: str, show_sources: bool) -> None:
    result = rag.ask(question)
    print("\nAnswer:\n")
    print(result.answer)

    if show_sources:
        print("\nSources:")
        for source in unique_sources(result.documents):
            print(f"- {source}")


def run_repl(rag: SimpleRAG, show_sources: bool) -> None:
    print("Enter a question. Type 'exit' or 'quit' to stop.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit"}:
            return
        if not question:
            continue
        run_once(rag, question, show_sources)


if __name__ == "__main__":
    main()
