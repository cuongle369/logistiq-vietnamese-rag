"""
main.py
=======
LogistiQ CLI entry point.

Commands:
  python main.py ingest --csv         Load CSV orders → PostgreSQL
  python main.py ingest --policy      Load policy docs (DOCX+PDF) → Qdrant
  python main.py ingest --conv        Load conversation PDFs → Qdrant
  python main.py ingest --images      Load price/invoice images → Qdrant (Gemini)
  python main.py ingest --all         Run all ingestion steps

  python main.py chat                 Start interactive chat session
  python main.py chat --verbose       Chat with debug output

  python main.py status               Check services and collection stats
"""

from __future__ import annotations

import argparse
import sys
import time

from colorama import Fore, Style, init as colorama_init

colorama_init(autoreset=True)


# ── Banner ────────────────────────────────────────────────────────────────────

_BANNER = f"""
{Fore.CYAN}╔══════════════════════════════════════════════════════════╗
║        🚀  LogistiQ — Domain-Specific RAG System         ║
║        Vietnamese Logistics Intelligence Platform         ║
╚══════════════════════════════════════════════════════════╝{Style.RESET_ALL}
"""


# ── Ingestion commands ────────────────────────────────────────────────────────

def cmd_ingest(args: argparse.Namespace) -> None:
    run_csv    = args.csv    or args.all
    run_policy = args.policy or args.all
    run_conv   = args.conv   or args.all
    run_images = args.images or args.all

    if not any([run_csv, run_policy, run_conv, run_images]):
        print("⚠️  Chỉ định ít nhất một flag: --csv | --policy | --conv | --images | --all")
        sys.exit(1)

    results = {}

    if run_csv:
        print(f"\n{Fore.YELLOW}{'─'*50}")
        print(f"1️⃣  CSV Orders → PostgreSQL")
        print(f"{'─'*50}{Style.RESET_ALL}")
        from ingestion.csv_ingestor import CSVIngestor
        results["csv"] = CSVIngestor().ingest()

    if run_policy:
        print(f"\n{Fore.YELLOW}{'─'*50}")
        print(f"2️⃣  Policy Docs (DOCX+PDF) → Qdrant")
        print(f"{'─'*50}{Style.RESET_ALL}")
        from ingestion.docling_ingestor import DoclingIngestor
        results["policy"] = DoclingIngestor().ingest_policies()

    if run_conv:
        print(f"\n{Fore.YELLOW}{'─'*50}")
        print(f"3️⃣  Conversation PDFs → Qdrant")
        print(f"{'─'*50}{Style.RESET_ALL}")
        from ingestion.docling_ingestor import DoclingIngestor
        results["conv"] = DoclingIngestor().ingest_conversations()

    if run_images:
        print(f"\n{Fore.YELLOW}{'─'*50}")
        print(f"4️⃣  Images (Gemini Vision) → Qdrant")
        print(f"{'─'*50}{Style.RESET_ALL}")
        skip = getattr(args, "resume_from", 0)
        from ingestion.image_ingestor import ImageIngestor
        results["images"] = ImageIngestor().ingest(resume_from=skip)

    # Summary
    print(f"\n{Fore.GREEN}{'═'*50}")
    print(f"✅  INGESTION COMPLETE")
    print(f"{'═'*50}{Style.RESET_ALL}")
    for key, val in results.items():
        print(f"   {key}: {val}")


# ── Status command ────────────────────────────────────────────────────────────

def cmd_status(_args: argparse.Namespace) -> None:
    print(f"\n{Fore.CYAN}🔍 Checking services...{Style.RESET_ALL}")

    # PostgreSQL
    try:
        from database.postgres_manager import PostgresManager
        db = PostgresManager()
        rows = db.execute_sql("SELECT COUNT(*) AS total FROM orders")
        count = rows[0]["total"] if rows else 0
        print(f"   ✅ PostgreSQL: {count:,} orders")
    except Exception as e:
        print(f"   ❌ PostgreSQL: {e}")

    # Qdrant
    try:
        from qdrant_client import QdrantClient
        import config
        client = QdrantClient(url=config.QDRANT_URL)
        collections = client.get_collections().collections
        print(f"   ✅ Qdrant: {len(collections)} collections")
        for col in collections:
            info = client.get_collection(col.name)
            print(f"      • {col.name}: {info.points_count:,} points")
    except Exception as e:
        print(f"   ❌ Qdrant: {e}")


# ── Chat command ──────────────────────────────────────────────────────────────

def cmd_chat(args: argparse.Namespace) -> None:
    from agent.logistiq_agent import LogistiQAgent

    agent = LogistiQAgent()

    print(_BANNER)
    print(f"{Fore.GREEN}Nhập câu hỏi của bạn (Ctrl+C hoặc 'exit' để thoát){Style.RESET_ALL}\n")

    _ROUTE_COLORS = {
        "sql":  Fore.BLUE,
        "rag":  Fore.MAGENTA,
        "both": Fore.YELLOW,
    }

    while True:
        try:
            query = input(f"{Fore.CYAN}You › {Style.RESET_ALL}").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{Fore.YELLOW}👋 Tạm biệt!{Style.RESET_ALL}")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit", "thoát", "bye"):
            print(f"{Fore.YELLOW}👋 Tạm biệt!{Style.RESET_ALL}")
            break
        if query.lower() == "/reset":
            agent.reset_memory()
            print(f"{Fore.GREEN}✅ Đã xóa lịch sử hội thoại.{Style.RESET_ALL}")
            continue
        if query.lower() == "/status":
            cmd_status(args)
            continue

        start = time.time()
        result = agent.chat(query, verbose=args.verbose)
        elapsed = time.time() - start

        route = result["route"]
        route_color = _ROUTE_COLORS.get(route, Fore.WHITE)

        print(f"\n{route_color}[Route: {route.upper()}]{Style.RESET_ALL}")
        print(f"{Fore.GREEN}LogistiQ › {Style.RESET_ALL}{result['answer']}")
        print(f"{Fore.WHITE}({elapsed:.1f}s){Style.RESET_ALL}\n")


# ── CLI setup ─────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="logistiq",
        description="LogistiQ — Domain-Specific RAG for Vietnamese Logistics",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ingest
    ingest_parser = subparsers.add_parser("ingest", help="Run data ingestion pipeline")
    ingest_parser.add_argument("--csv",     action="store_true", help="Ingest CSV orders → PostgreSQL")
    ingest_parser.add_argument("--policy",  action="store_true", help="Ingest policy docs → Qdrant")
    ingest_parser.add_argument("--conv",    action="store_true", help="Ingest conversation PDFs → Qdrant")
    ingest_parser.add_argument("--images",  action="store_true", help="Ingest images via Gemini → Qdrant")
    ingest_parser.add_argument("--all",     action="store_true", help="Run all ingestion steps")
    ingest_parser.add_argument("--resume-from", type=int, default=0,
                               help="Skip first N images (resume interrupted image ingestion)")

    # chat
    chat_parser = subparsers.add_parser("chat", help="Start interactive chat session")
    chat_parser.add_argument("--verbose", action="store_true", help="Show agent reasoning steps")

    # status
    subparsers.add_parser("status", help="Check service health and collection stats")

    args = parser.parse_args()

    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "chat":
        cmd_chat(args)
    elif args.command == "status":
        cmd_status(args)


if __name__ == "__main__":
    main()
