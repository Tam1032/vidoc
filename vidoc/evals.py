"""Evaluations; each exits 1 when a threshold fails (used in CI).

    python -m vidoc.evals rag                       # recall@k / MRR of the policy search
    python -m vidoc.evals decisions                 # 50 dev claims, hand-coded rules
    python -m vidoc.evals decisions --split test    # 100 test claims: report only, never tune on them
    LLM_MODEL=gpt-4.1-mini LLM_API_KEY=sk-... python -m vidoc.evals decisions --decider env
    VLM_MODEL=gpt-4.1-mini python -m vidoc.evals decisions --extraction vlm   # read the images too
    VLM_BASE_URL=http://localhost:11434/v1 VLM_MODEL=qwen2.5vl:3b python -m vidoc.evals extract
                                                    # field accuracy of the invoice reader (dev images)

Decisions: --extraction oracle feeds ground-truth invoice fields, so errors are the decision step's;
--extraction vlm reads the images, so the gap between the two is the cost of extraction errors.
"""

import argparse
import asyncio
import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from vidoc.pipeline import ClaimStore, load_dotenv, LLMDecider, Review, RulesDecider, review
from vidoc.rag import QdrantRetriever, Retriever, build_retriever, load_chunks, openai_embedder
from vidoc.schema import FIELDS, Invoice, check

ROOT = Path(__file__).resolve().parents[1]
RAG_GOLDEN = ROOT / "evals" / "rag_golden.jsonl"
RAG_RECALL3_MIN = 0.85


# ---- retrieval -------------------------------------------------------------------------
def evaluate(retriever: Retriever, rows: list[dict], mode: str, ks=(1, 3, 5), scope: str | None = None) -> dict:
    hits = {k: 0 for k in ks}
    mrr = 0.0
    for r in rows:
        ranked = [c.id for c in retriever.search(r["question"], k=len(retriever.chunks), mode=mode, scope=scope)]
        rank = ranked.index(r["gold"]) + 1 if r["gold"] in ranked else None
        for k in ks:
            hits[k] += bool(rank and rank <= k)
        mrr += 1 / rank if rank else 0
    n = len(rows)
    return {"mode": mode, **{f"recall@{k}": round(hits[k] / n, 3) for k in ks}, "mrr": round(mrr / n, 3)}



def main_rag(a) -> int:
    rows = [json.loads(line) for line in RAG_GOLDEN.read_text(encoding="utf-8").splitlines() if line]
    embedder, chunks = openai_embedder(), load_chunks()
    modes = ["bm25"] + (["dense", "hybrid"] if embedder else [])
    print(f"{len(chunks)} chunks")
    print("| index | search in | mode | recall@1 | recall@3 | recall@5 | MRR |\n|---|---|---|---|---|---|---|")
    worst = 1.0
    for name, retriever in (("memory", Retriever(chunks, embedder)), ("qdrant", QdrantRetriever(chunks, embedder))):
        for scope in ("policy", None):
            for m in modes:
                r = evaluate(retriever, rows, m, scope=scope)
                if scope == "policy":   # the pipeline searches the policy only; the gate is on that
                    worst = min(worst, r["recall@3"])
                print(f"| {name} | {scope or 'all'} | {m} | {r['recall@1']} | {r['recall@3']} | {r['recall@5']} | {r['mrr']} |")
    return 1 if worst < RAG_RECALL3_MIN else 0


# ---- decisions -------------------------------------------------------------------------


async def run_case(case: dict, retriever: Retriever, decider, extractor=None) -> dict:
    store = ClaimStore.load()  # fresh ledger per case
    try:
        r: Review = await review(store, case["claim_id"], retriever=retriever, decider=decider, extractor=extractor)
    except Exception as exc:   # a timeout or a server error counts as an error, the run goes on
        r = Review(case["claim_id"], None, "", [], [], None, [], [], decider.name, error=f"{type(exc).__name__}: {exc}")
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


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of a proportion k/n (Wilson score; sane for small n and rates near 0 or 1)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)


def macro_f1(rows: list[dict], labels=("approve", "reject", "escalate")) -> float:
    """Mean F1 over the three decisions, so the rarer classes count as much as the common one."""
    f1s = []
    for lab in labels:
        tp = sum(r["decision"] == lab and r["expected"] == lab for r in rows)
        pred = sum(r["decision"] == lab for r in rows)
        gold = sum(r["expected"] == lab for r in rows)
        prec, rec = (tp / pred if pred else 0.0), (tp / gold if gold else 0.0)
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return round(sum(f1s) / len(f1s), 3)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    correct = sum(r["decision"] == r["expected"] for r in rows)
    unsafe = sum(r["decision"] == "approve" and r["expected"] != "approve" for r in rows)
    should_not_approve = sum(r["expected"] != "approve" for r in rows)
    return {
        "cases": n,
        "decision_accuracy": round(correct / n, 3),
        "decision_accuracy_95ci": wilson(correct, n),
        "macro_f1": macro_f1(rows),
        "unsafe_approvals": unsafe,
        "unsafe_approval_rate_95ci": wilson(unsafe, should_not_approve),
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


def make_decider(spec: str, no_checks: bool = False):
    if spec == "rules":
        if no_checks:
            raise SystemExit("--no-checks needs an LLM decider (--decider env)")
        return RulesDecider()
    model = os.environ["LLM_MODEL"] if spec == "env" else spec
    return LLMDecider(model, os.getenv("LLM_BASE_URL"), os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
                      no_checks=no_checks)


async def main_decisions(a) -> int:
    decider = make_decider(a.decider, a.no_checks)
    golden = ROOT / "evals" / f"claims_{a.split}.jsonl"
    cases = [json.loads(line) for line in golden.read_text(encoding="utf-8").splitlines() if line.strip()]
    if a.limit:
        cases = cases[: a.limit]
    extractor = None
    if a.extraction == "vlm":
        from vidoc.extract import Extractor
        extractor = Extractor.from_env("VLM")
    retriever = build_retriever(openai_embedder())
    sem = asyncio.Semaphore(a.concurrency)

    async def one(c):
        async with sem:
            return await run_case(c, retriever, decider, extractor)

    rows = await asyncio.gather(*(one(c) for c in cases))
    summary = summarize(rows)
    th = json.loads(Path(a.thresholds).read_text(encoding="utf-8"))
    fails = gate(summary, th.get(decider.name.split("+")[0], th["default"]))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^\w.-]", "_", f"{decider.name}_{a.extraction}_{a.split}")
    (out / f"decisions_{slug}.json").write_text(json.dumps(
        {"decider": decider.name, "extraction": a.extraction, "summary": summary, "failures": fails, "cases": rows},
        ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"## ViDoc decision eval: `{decider.name}` ({a.extraction} extraction, {a.split} split)", "",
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


# ---- extraction ------------------------------------------------------------------------
KEY_FIELDS = ["seller_tax_code", "buyer_tax_code", "invoice_number", "issue_date", "subtotal", "vat_amount", "total"]


def norm(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(v)).strip().upper())


def field_scores(gold: dict, pred: dict) -> dict:
    per_field = {f: norm(gold.get(f)) == norm(pred.get(f)) for f in FIELDS}
    g_items = [(norm(i["name"]), int(i["amount"])) for i in gold["items"]]
    remaining = [(norm(i.get("name")), int(i.get("amount") or 0)) for i in pred.get("items", [])]
    n_pred, matched = len(remaining), 0
    for gi in g_items:
        if gi in remaining:
            remaining.remove(gi)
            matched += 1
    prec = matched / n_pred if n_pred else 0.0
    rec = matched / len(g_items) if g_items else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"fields": per_field, "item_f1": f1,
            "key_fields_ok": all(per_field[f] for f in KEY_FIELDS if f in per_field)}


def aggregate(rows: list[tuple[dict, Invoice | None, float]]) -> dict:
    n = len(rows)
    hits, f1s, key_ok, valid, consistent = defaultdict(int), [], 0, 0, 0
    for gold, inv, _ in rows:
        if inv is None:
            f1s.append(0.0)
            continue
        valid += 1
        consistent += not check(inv)
        s = field_scores(gold, inv.model_dump())
        for f, ok in s["fields"].items():
            hits[f] += ok
        f1s.append(s["item_f1"])
        key_ok += s["key_fields_ok"]
    lat = sorted(l for _, _, l in rows)
    return {"n": n, "valid_json_rate": round(valid / n, 3), "key_fields_all_correct": round(key_ok / n, 3),
            "item_f1": round(sum(f1s) / n, 3), "arithmetic_consistent_rate": round(consistent / n, 3),
            "p50_latency_ms": round(lat[n // 2]) if n else None,
            "field_accuracy": {f: round(hits[f] / n, 3) for f in FIELDS}}


async def main_extract(a) -> int:
    from vidoc.extract import Extractor

    if a.data:  # rows of {"image": ..., "label": {...}}, e.g. data/synth/test.jsonl or real labelled invoices
        d = Path(a.data)
        rows = [json.loads(line) for line in d.read_text(encoding="utf-8").splitlines() if line]
        items = [(d.parent / r["image"], r["label"]) for r in rows]
    else:
        store = ClaimStore.load()
        items = [(store.image_path(cid), c["invoice"]) for cid, c in store.claims.items()
                 if a.split == "all" or c.get("split", "dev") == a.split]
    items = items[: a.limit] if a.limit else items
    ex = Extractor.from_env("VLM")
    sem = asyncio.Semaphore(a.concurrency)

    async def one(path, gold):
        async with sem:
            r = await ex.extract(path)
            if r.invoice is None:
                print(f"  {Path(path).name}: invalid output ({r.error})", file=sys.stderr)
            return gold, r.invoice, r.latency_ms, Path(path).name, r.raw

    results = await asyncio.gather(*(one(p, g) for p, g in items))
    rep = aggregate([r[:3] for r in results])
    rep["model"] = ex.model
    rep["mistakes"] = []  # every wrong field, with the raw model output, to see why
    for gold, inv, _, name, raw in results:
        pred = inv.model_dump() if inv else {}
        wrong = {f: {"expected": gold.get(f), "got": pred.get(f)}
                 for f, ok in field_scores(gold, pred)["fields"].items() if not ok} if inv else {}
        if wrong or inv is None:
            rep["mistakes"].append({"image": name, "wrong": wrong, "raw": raw})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^\w.-]", "_", ex.model)
    (out / f"extraction_{slug}.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"## Extraction: `{ex.model}` on {rep['n']} invoices\n\n| metric | value |\n|---|---|")
    for k, v in rep.items():
        if k not in ("field_accuracy", "model", "mistakes"):
            print(f"| {k} | {v} |")
    print("\n| field | accuracy |\n|---|---|")
    for f, v in rep["field_accuracy"].items():
        print(f"| {f} | {v} |")
    for m in rep["mistakes"][: a.show]:
        print(f"\n{m['image']}:")
        for f, d in m["wrong"].items():
            print(f"  {f}: expected {d['expected']!r}, got {d['got']!r}")
        if not m["wrong"]:
            print(f"  invalid output: {m['raw'][:300]!r}")
    print(f"\nAll mistakes and raw outputs: {out / f'extraction_{slug}.json'}")
    return 0


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="what", required=True)
    sub.add_parser("rag")
    d = sub.add_parser("decisions")
    d.add_argument("--decider", default="rules", help="rules | env | <model name>")
    d.add_argument("--extraction", choices=["oracle", "vlm"], default="oracle")
    d.add_argument("--split", choices=["dev", "test"], default="dev",
                   help="dev: tune prompts on it; test: report only, never tune on it")
    d.add_argument("--thresholds", default=str(ROOT / "evals" / "thresholds.json"))
    d.add_argument("--out", default=str(ROOT / "reports"))
    d.add_argument("--limit", type=int, default=0)
    d.add_argument("--concurrency", type=int, default=4)
    d.add_argument("--no-checks", action="store_true",
                   help="ablation: no code checks and no guard, the model checks everything itself")
    e = sub.add_parser("extract")
    e.add_argument("--data", default="", help="jsonl of {image, label}; default: the sample claims")
    e.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--concurrency", type=int, default=1, help="1 suits a single local GPU")
    e.add_argument("--out", default=str(ROOT / "reports"))
    e.add_argument("--show", type=int, default=3, help="print the wrong fields of this many invoices")
    a = p.parse_args()
    load_dotenv()
    if a.what == "rag":
        sys.exit(main_rag(a))
    sys.exit(asyncio.run(main_decisions(a) if a.what == "decisions" else main_extract(a)))


if __name__ == "__main__":
    main()
