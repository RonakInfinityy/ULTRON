"""Command line: ultron-kb add|search|ask|list|remove."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from .store import DEFAULT_DB, KnowledgeBase


def main(argv: list[str] | None = None) -> int:
    try:
        from dotenv import find_dotenv, load_dotenv

        load_dotenv(find_dotenv(usecwd=True))  # pick up GROQ_API_KEY etc. from .env
    except ImportError:
        pass
    p = argparse.ArgumentParser(prog="ultron-kb", description="Ultron knowledge base")
    p.add_argument("--db", default=os.environ.get("ULTRON_KB", DEFAULT_DB), help="database file")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", help="add files or folders")
    a.add_argument("paths", nargs="+")
    s = sub.add_parser("search", help="keyword search (no API call)")
    s.add_argument("query", nargs="+")
    s.add_argument("-k", type=int, default=5)
    q = sub.add_parser("ask", help="answer a question with Claude, citing sources")
    q.add_argument("question", nargs="+")
    q.add_argument("-k", type=int, default=6, help="passages to give the AI")
    sub.add_parser("list", help="list documents")
    r = sub.add_parser("remove", help="remove a document")
    r.add_argument("source")

    args = p.parse_args(argv)
    with KnowledgeBase(Path(args.db).expanduser()) as kb:
        if args.cmd == "add":
            for path in args.paths:
                try:
                    results = kb.add_path(path)
                except FileNotFoundError:
                    print(f"not found: {path}", file=sys.stderr)
                    continue
                for res in results:
                    extra = f" ({res.chunks} chunks)" if res.chunks else (f" — {res.reason}" if res.reason else "")
                    print(f"{res.status:9} {res.source}{extra}")

        elif args.cmd == "search":
            hits = kb.search(" ".join(args.query), k=args.k)
            if not hits:
                print("no matches")
            for h in hits:
                snippet = " ".join(h.text.split())[:240]
                print(f"{h.source} (part {h.idx + 1})\n    {snippet}\n")

        elif args.cmd == "ask":
            from .answer import ask

            ans = ask(kb, " ".join(args.question), k=args.k)
            print(ans.text)
            if ans.citations:
                print("\nSources:")
                for i, c in enumerate(ans.citations, 1):
                    quote = " ".join(c.quote.split())
                    print(f"  [{i}] {c.source}\n      “{quote[:200]}”")

        elif args.cmd == "list":
            docs = kb.documents()
            if not docs:
                print("knowledge base is empty — add files with: ultron-kb add <path>")
            for d in docs:
                when = time.strftime("%Y-%m-%d %H:%M", time.localtime(d["added_at"]))
                print(f"{when}  {d['chunks']:4} chunks  {d['source']}")

        elif args.cmd == "remove":
            if kb.remove(args.source):
                print(f"removed {args.source}")
            else:
                print(f"not in knowledge base: {args.source}", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
