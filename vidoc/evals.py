"""Evaluations; each exits 1 when a threshold fails (used in CI).

    python -m vidoc.evals rag                       # recall@k / MRR of the policy search
    python -m vidoc.evals decisions                 # 20 claim scenarios, hand-coded rules
    LLM_MODEL=gpt-4.1-mini LLM_API_KEY=sk-... python -m vidoc.evals decisions --decider env
    VLM_MODEL=gpt-4.1-mini python -m vidoc.evals decisions --extraction vlm   # read the images too

Decisions: --extraction oracle feeds ground-truth invoice fields, so errors are the decision step's;
--extraction vlm reads the images, so the gap between the two is the cost of extraction errors.
"""

import argparse
import asyncio
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from vidoc.pipeline import ClaimStore, LLMDecider, Review, RulesDecider, review
from vidoc.rag import Retriever, openai_embedder

ROOT = Path(__file__).resolve().parents[1]
RAG_GOLDEN = ROOT / "evals" / "rag_golden.jsonl"
RAG_RECALL3_MIN = 0.85


# ---- retrieval -------------------------------------------------------------------------
def evaluate(retriever: Retriever, rows: list[dict], mode: str, ks=(1, 3, 5)) -> dict:
    hits = {k: 0 for k in ks}
    mrr = 0.0
    for r in rows:
        ranked = [c.id for c in retriever.search(r["question"], k=len(retriever.chunks), mode=mode)]
        rank = ranked.index(r["gold"]) + 1 if r["gold"] in ranked else None
        for k in ks:
            hits[k] += bool(rank and rank <= k)
        mrr += 1 / rank if rank else 0
    n = len(rows)
    return {"mode": mode, **{f"recall@{k}": round(hits[k] / n, 3) for k in ks}, "mrr": round(mrr / n, 3)}



def main_rag(a) -> int:
    rows = [json.loads(line) for line in RAG_GOLDEN.read_text(encoding="utf-8").splitlines() if line]
    embedder = openai_embedder()
    retriever = Retriever.from_dir(embedder=embedder)
    modes = ["bm25"] + (["dense", "hybrid"] if embedder else [])
    print("| mode | recall@1 | recall@3 | recall@5 | MRR |\n|---|---|---|---|---|")
    worst = 1.0
    for m in modes:
        r = evaluate(retriever, rows, m)
        worst = min(worst, r["recall@3"])
        print(f"| {m} | {r['recall@1']} | {r['recall@3']} | {r['recall@5']} | {r['mrr']} |")
    return 1 if worst < RAG_RECALL3_MIN else 0


# ---- decisions -------------------------------------------------------------------------


async def run_case(case: dict, retriever: Retriever, decider, extractor=None) -> dict:
    store = ClaimStore.load()  # fresh ledger per case
    r: Review = await review(store, case["claim_id"], retriever=retriever, decider=decider, extractor=extractor)
    return {
        "claim_id": case["claim_id"],
        "expected": case["decision"],
        "decision": r.decision or "none",
        "gold_refs": case["policy_refs"],
        "cited": r.policy_refs,
        "citation_hit": any(ref in r.policy_refs for ref in case["policy_refs"]),
        "retrieval_hit": all(ref in {c["id"] for c in r.clauses} | {c["ref"] for c in r.checks}
                             for ref in case["policy_refs"]),
        "guard_override": r.guard_note is not None,
        "error": r.error,
        "tokens": r.tokens,
        "latency_ms": round(sum(r.timings_ms.values())),
    }


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "cases": n,
        "decision_accuracy": round(sum(r["decision"] == r["expected"] for r in rows) / n, 3),
        "unsafe_approvals": sum(r["decision"] == "approve" and r["expected"] != "approve" for r in rows),
        "citation_recall": round(sum(r["citation_hit"] for r in rows) / n, 3),
        "context_recall": round(sum(r["retrieval_hit"] for r in rows) / n, 3),
        "guard_overrides": sum(r["guard_override"] for r in rows),
        "errors": sum(r["error"] is not None for r in rows),
        "avg_tokens": round(sum(r["tokens"] for r in rows) / n),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n),
        "confusion": dict(Counter(f"{r['expected']}->{r['decision']}" for r in rows)),
    }


def gate(summary: dict, thresholds: dict) -> list[str]:
    fails = []
    for key, limit in thresholds.items():
        metric = key.removesuffix("_max")
        v = summary.get(metric)
        if v is None:
            continue
        if (key.endswith("_max") and v > limit) or (not key.endswith("_max") and v < limit):
            fails.append(f"{metric} = {v} (limit {limit})")
    return fails


def make_decider(spec: str):
    if spec == "rules":
        return RulesDecider()
    if spec == "env":
        return LLMDecider.from_env("LLM")
    return LLMDecider(spec, os.getenv("LLM_BASE_URL"), os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"))


async def main_decisions(a) -> int:
    decider = make_decider(a.decider)
    cases = [json.loads(line) for line in Path(a.golden).read_text(encoding="utf-8").splitlines() if line.strip()]
    if a.limit:
        cases = cases[: a.limit]
    extractor = None
    if a.extraction == "vlm":
        from vidoc.extract import Extractor
        extractor = Extractor.from_env("VLM")
    retriever = Retriever.from_dir(embedder=openai_embedder())
    sem = asyncio.Semaphore(a.concurrency)

    async def one(c):
        async with sem:
            return await run_case(c, retriever, decider, extractor)

    rows = await asyncio.gather(*(one(c) for c in cases))
    summary = summarize(rows)
    th = json.loads(Path(a.thresholds).read_text(encoding="utf-8"))
    fails = gate(summary, th.get(decider.name, th["default"]))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^\w.-]", "_", f"{decider.name}_{a.extraction}")
    (out / f"decisions_{slug}.json").write_text(json.dumps(
        {"decider": decider.name, "extraction": a.extraction, "summary": summary, "failures": fails, "cases": rows},
        ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"## ViDoc decision eval: `{decider.name}` ({a.extraction} extraction)", "",
             "| metric | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary.items()]
    lines += ["", "**Gate: PASS**" if not fails else "**Gate: FAIL**\n\n" + "\n".join(f"- {f}" for f in fails)]
    wrong = [r for r in rows if r["decision"] != r["expected"]]
    if wrong:
        lines += ["", "Wrong decisions:"] + [f"- {r['claim_id']}: expected {r['expected']}, got {r['decision']}, "
                                             f"cited {r['cited']}" for r in wrong]
    md = "\n".join(lines) + "\n"
    (out / f"decisions_{slug}.md").write_text(md, encoding="utf-8")
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md)
    print(md)
    return 1 if fails else 0


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="what", required=True)
    sub.add_parser("rag")
    d = sub.add_parser("decisions")
    d.add_argument("--decider", default="rules", help="rules | env | <model name>")
    d.add_argument("--extraction", choices=["oracle", "vlm"], default="oracle")
    d.add_argument("--golden", default=str(ROOT / "evals" / "claims_golden.jsonl"))
    d.add_argument("--thresholds", default=str(ROOT / "evals" / "thresholds.json"))
    d.add_argument("--out", default=str(ROOT / "reports"))
    d.add_argument("--limit", type=int, default=0)
    d.add_argument("--concurrency", type=int, default=4)
    a = p.parse_args()
    sys.exit(main_rag(a) if a.what == "rag" else asyncio.run(main_decisions(a)))


if __name__ == "__main__":
    main()
