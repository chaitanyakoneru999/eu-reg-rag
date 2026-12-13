"""Retrieval evaluation on the golden set (article level).

    uv run python -m eu_reg_rag.eval.run_eval                     # dev split, all modes
    uv run python -m eu_reg_rag.eval.run_eval --mode hybrid -k 5
    uv run python -m eu_reg_rag.eval.run_eval --split test        # final numbers only, run rarely

How a question is scored:
  1. search returns the top `--depth` chunks
  2. chunks are collapsed to their parent article/annex, keeping first-seen order
  3. that ranked list of distinct articles is compared with the question's `relevant` labels
     Precision@k = relevant articles in the top k / k
     Recall@k    = relevant articles in the top k / all relevant articles
     Hit@k       = 1 if at least one relevant article is in the top k
     MRR         = 1 / rank of the first relevant article (0 if none in the list)
Unanswerable questions have no relevant articles: they are skipped here and used later for
the refusal rate (Phase 5/7).
"""

import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from eu_reg_rag.config import settings
from eu_reg_rag.index import store
from eu_reg_rag.index.search import MODES, search

EVAL_DIR = Path(__file__).parent


def load_golden(split: str) -> list[dict]:
    path = EVAL_DIR / f"golden_{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ranked_parents(question: str, mode: str, depth: int) -> list[str]:
    """Distinct parent ids in the order their first chunk was retrieved."""
    seen: dict[str, None] = {}
    for hit in search(question, mode, depth):
        seen.setdefault(hit.payload["parent_id"], None)
    return list(seen)


def score(ranked: list[str], relevant: set[str], k: int) -> dict[str, float]:
    top = ranked[:k]
    found = sum(p in relevant for p in top)
    first = next((rank for rank, p in enumerate(ranked, start=1) if p in relevant), None)
    return {
        f"P@{k}": found / k,
        f"R@{k}": found / len(relevant),
        f"Hit@{k}": float(found > 0),
        "MRR": 1 / first if first else 0.0,
    }


def mean(rows: list[dict], key: str) -> float:
    return statistics.fmean(r[key] for r in rows) if rows else 0.0


def evaluate(questions: list[dict], mode: str, k: int, depth: int) -> dict:
    per_question = []
    for q in questions:
        if not q["relevant"]:
            continue
        start = time.perf_counter()
        ranked = ranked_parents(q["question"], mode, depth)
        latency = time.perf_counter() - start
        metrics = score(ranked, set(q["relevant"]), k)
        per_question.append({"id": q["id"], "type": q["type"], **metrics, "latency_s": latency,
                             "relevant": q["relevant"], "retrieved": ranked[:k],
                             "missed": [p for p in q["relevant"] if p not in ranked[:k]]})

    keys = [f"P@{k}", f"R@{k}", f"Hit@{k}", "MRR"]
    by_type = {}
    for qtype in dict.fromkeys(r["type"] for r in per_question):
        rows = [r for r in per_question if r["type"] == qtype]
        by_type[qtype] = {"n": len(rows), **{key: mean(rows, key) for key in keys}}
    latencies = sorted(r["latency_s"] for r in per_question)
    return {
        "mode": mode,
        "n": len(per_question),
        **{key: mean(per_question, key) for key in keys},
        "p50_latency_s": statistics.median(latencies) if latencies else 0.0,
        "by_type": by_type,
        "questions": per_question,
    }


def print_report(results: list[dict], k: int) -> None:
    keys = [f"P@{k}", f"R@{k}", f"Hit@{k}", "MRR"]
    print(f"\n{'mode':<8}" + "".join(f"{key:>8}" for key in keys) + f"{'p50 s':>8}")
    for r in results:
        print(f"{r['mode']:<8}" + "".join(f"{r[key]:>8.3f}" for key in keys) + f"{r['p50_latency_s']:>8.2f}")

    print(f"\nR@{k} by question type")
    types = list(results[0]["by_type"])
    print(f"{'mode':<8}" + "".join(f"{t[:15]:>17}" for t in types))
    for r in results:
        print(f"{r['mode']:<8}" + "".join(
            f"{r['by_type'][t][f'R@{k}']:>11.3f} (n={r['by_type'][t]['n']})" for t in types))

    best = max(results, key=lambda r: r[f"R@{k}"])
    misses = [q for q in best["questions"] if q["missed"]]
    if misses:
        print(f"\nMissed articles for the best mode ({best['mode']}):")
        for q in misses:
            print(f"  {q['id']:<4} {q['type']:<16} missed {q['missed']}  got {q['retrieved']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval evaluation on the golden set")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--mode", choices=(*MODES, "all"), default="all")
    parser.add_argument("-k", type=int, default=5, help="cut-off for P@k / R@k / Hit@k")
    parser.add_argument("--depth", type=int, default=30, help="chunks retrieved before collapsing to articles")
    args = parser.parse_args()

    if args.split == "test":
        print("⚠️  Test split: use it for final reported numbers only, never for tuning.")
    questions = load_golden(args.split)
    modes = MODES if args.mode == "all" else (args.mode,)
    answerable = sum(bool(q["relevant"]) for q in questions)
    print(f"📋 {args.split}: {len(questions)} questions ({answerable} answerable, "
          f"{len(questions) - answerable} unanswerable skipped)   k={args.k}  depth={args.depth}")

    try:
        search("warm-up", "hybrid", 1)            # load models once so latency is fair
        results = [evaluate(questions, mode, args.k, args.depth) for mode in modes]
    finally:
        store.close()
    print_report(results, args.k)

    out_dir = settings.data_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{args.split}_k{args.k}.json"
    out.write_text(json.dumps({"split": args.split, "k": args.k, "depth": args.depth,
                               "collection": settings.collection, "results": results},
                              indent=2), encoding="utf-8")
    print(f"\n📦 saved to {out}")


if __name__ == "__main__":
    main()
