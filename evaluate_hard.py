"""Harder test: two PDFs, evidence on several pages, follow-up questions.

Needs evaluate.py beside it. Stop the FastAPI server, then run:
    uv run python evaluate_hard.py --delay 4
"""
import argparse, json, time, uuid
from pathlib import Path

import evaluate as ev
import main
import retrieval
from langchain_core.messages import HumanMessage

ROOT = Path(__file__).resolve().parent
JUDGE_PROMPT = """You grade a document Q&A answer against a reference answer.
If the reference is "Not covered in the documents", the answer is correct only if it says so.
Otherwise it is correct only if EVERY key fact and number in the reference is present and
nothing contradicts them. A partly complete answer is incorrect. Ignore wording and citations.
Give a one-sentence reason that names any missing fact."""


def evidence_found(telemetry, evidence):
    """True if every page that holds evidence was retrieved in some search."""
    if not evidence:
        return None
    seen = {(source, page) for call in telemetry.retrieval_calls for source, page, _ in call}
    return all((e["source"], e["page"]) in seen for e in evidence)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=float, default=4.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--plain-top-k", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT / "eval_results_hard.csv")
    args = parser.parse_args()

    ev.JUDGE_SYSTEM_PROMPT = JUDGE_PROMPT
    main.GROUNDING_DIAGNOSTICS = False
    ev.os.environ["DOCUMIND_GROUNDING_DIAGNOSTICS"] = "0"
    retrieval.DEFAULT_RETRIEVAL_CONFIG = retrieval.RetrievalConfig(top_k=args.plain_top_k)

    items = json.loads((ROOT / "eval_set_hard.json").read_text(encoding="utf-8"))[: args.limit]
    documents = []
    for name in ("climate_change.pdf", "global_warming.pdf"):
        documents += ev.load_pdf_documents(ROOT / "pdfs" / name)
    print("Indexing both PDFs (slow the first time)...", flush=True)
    graph, chunk_count = main.build_agent(documents)
    store, _ = main.open_or_build_qdrant_index(
        main.get_qdrant_client(str(main.PROJECT_DATA_DIR)),
        ev.GoogleGenerativeAIEmbeddings(model=ev.EMBEDDING_MODEL_NAME),
        main.chunk_documents(documents), main.document_set_id(documents))
    model = ev.init_chat_model(model=ev.MODEL_ID)
    print(f"{chunk_count} chunks, {len(items)} questions", flush=True)

    rows, found, correct = [], {}, {}
    for number, item in enumerate(items, 1):
        judge_item = dict(item, source=None, page=None)
        for system in ("plain_rag", "agentic_rag"):
            if system == "plain_rag":  # a basic chatbot searches with the last message only
                answer, seconds, tel, error, detail = ev.run_plain_rag(item["question"], store, model)
                fallback = False
            else:
                thread = {"configurable": {"thread_id": str(uuid.uuid4())}}
                for earlier in item.get("history", []):  # not timed or costed
                    graph.invoke({"messages": [HumanMessage(content=earlier, id=str(uuid.uuid4()))]}, config=thread)
                    time.sleep(args.delay)
                real_invoke = graph.invoke
                graph.invoke = lambda state, config: real_invoke(state, config=thread)
                try:
                    answer, seconds, tel, fallback, error, detail = ev.run_agentic_rag(item["question"], graph)
                finally:
                    graph.invoke = real_invoke
            verdict = ev.judge_answer(model, judge_item, answer, error)
            row = ev.build_result_row(number, system, judge_item, answer, verdict,
                                      seconds, tel, fallback, error, detail)
            hit = evidence_found(tel, item["evidence"])
            row["retrieval_hit_at_4"] = row["retrieval_hit_any"] = hit  # here: all evidence pages found
            row["expected_source"] = "; ".join(f"{e['source']} p{e['page']}" for e in item["evidence"])
            rows.append(row)
            key = (system, item["category"])
            correct.setdefault(key, []).append(verdict.correct)
            if hit is not None:
                found.setdefault(key, []).append(hit)
            print(f"{number}/{len(items)} {item['category']:12} {system:11} "
                  f"correct={verdict.correct} evidence={hit} {seconds:.1f}s error={error}", flush=True)
            time.sleep(args.delay)
        ev.write_results_csv(rows, args.output)

    ev.print_summary_table([ev.summarize_system(rows, s) for s in ("plain_rag", "agentic_rag")])
    print(f"Here Hit@4 means: all evidence pages retrieved. Plain top_k={args.plain_top_k}.\n")
    print("category      system       correct  evidence found")
    for category in dict.fromkeys(i["category"] for i in items):
        for system in ("plain_rag", "agentic_rag"):
            c, f = correct[(system, category)], found.get((system, category))
            print(f"{category:13} {system:12} {sum(c)}/{len(c):<6} {f'{sum(f)}/{len(f)}' if f else '-'}")


if __name__ == "__main__":
    run()
    