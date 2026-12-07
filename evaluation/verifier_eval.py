"""Compare grounding checkers on hand-labeled claims (evaluation/verifier_pairs.jsonl).

The question the verifier answers for each cited sentence is "should this be
flagged?" (anything but supported). This reports, per checker:
- flag recall: the share of not-supported claims it flagged (wrong citations
  and altered facts must be caught);
- false flags: the share of supported claims it flagged (each one is a wrong
  warning shown to the reader);
- 3-way accuracy, recall per kind, and time per claim.

    python -m evaluation.verifier_eval                 # both checkers
    python -m evaluation.verifier_eval --checker nli

The LLM checker uses the fast LLM (LLM_FAST_MODEL), sending claims in batches of
--batch, as it would for the sentences of one answer. Reports go to
evaluation/reports/<time>_verifier.{md,json}.
"""

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.llm import LLMFactory
from app.services.grounding_verifier import Claim, ClaimChecker, LLMClaimChecker, NLIClaimChecker

PAIRS = Path(__file__).resolve().parent / "verifier_pairs.jsonl"
REPORTS = Path(__file__).resolve().parent / "reports"


def load_pairs(path: Path = PAIRS) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@dataclass
class CheckerResult:
    checker: str
    claims: int
    accuracy: float
    flag_recall: float  # not-supported claims flagged
    false_flags: float  # supported claims flagged
    recall_by_kind: dict[str, float]
    seconds_per_claim: float
    misses: list[dict[str, str]] = field(default_factory=list)


def score(
    pairs: list[dict[str, Any]], verdicts: list[str], checker: str, seconds: float
) -> CheckerResult:
    """Metrics for one checker's verdicts on *pairs* (same order)."""
    should_flag = [p["label"] != "supported" for p in pairs]
    flagged = [v != "supported" for v in verdicts]
    positives = sum(should_flag)
    negatives = len(pairs) - positives
    hits = sum(1 for s, f in zip(should_flag, flagged) if s and f)
    false = sum(1 for s, f in zip(should_flag, flagged) if not s and f)
    by_kind: dict[str, list[bool]] = defaultdict(list)
    for pair, verdict in zip(pairs, verdicts):
        by_kind[pair["kind"]].append((verdict != "supported") == (pair["label"] != "supported"))
    misses = [
        {"id": p["id"], "kind": p["kind"], "label": p["label"], "verdict": v, "claim": p["claim"]}
        for p, v in zip(pairs, verdicts)
        if (v != "supported") != (p["label"] != "supported")
    ]
    return CheckerResult(
        checker=checker,
        claims=len(pairs),
        accuracy=round(sum(p["label"] == v for p, v in zip(pairs, verdicts)) / len(pairs), 3),
        flag_recall=round(hits / positives, 3) if positives else 1.0,
        false_flags=round(false / negatives, 3) if negatives else 0.0,
        recall_by_kind={k: round(sum(v) / len(v), 3) for k, v in sorted(by_kind.items())},
        seconds_per_claim=round(seconds / len(pairs), 3),
        misses=misses,
    )


def batches(pairs: list[dict[str, Any]], size: int) -> list[list[Claim]]:
    """Claims in groups, each citing its own evidence as one numbered source per text."""
    groups = []
    for start in range(0, len(pairs), size):
        chunk = pairs[start : start + size]
        sources: dict[str, int] = {}
        claims = []
        for pair in chunk:
            number = sources.setdefault(pair["evidence"], len(sources) + 1)
            claims.append(
                Claim(sentence=pair["claim"], markers=[number], evidence=[pair["evidence"]])
            )
        groups.append(claims)
    return groups


async def run_checker(
    checker: ClaimChecker, pairs: list[dict[str, Any]], batch: int
) -> tuple[list[str], float]:
    verdicts: list[str] = []
    start = time.perf_counter()
    for i, claims in enumerate(batches(pairs, batch)):
        checks = await checker.check(claims, f"verifier-eval-{i}")
        verdicts += [c.verdict for c in checks]
    return verdicts, time.perf_counter() - start


def render(results: list[CheckerResult], pairs: int) -> str:
    lines = [f"# Grounding checkers on {pairs} labeled claims", ""]
    lines += [
        "| checker | flag recall | false flags | 3-way accuracy | s/claim |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.checker} | {r.flag_recall:.2f} | {r.false_flags:.2f} | {r.accuracy:.2f} | "
            f"{r.seconds_per_claim:.2f} |"
        )
    for r in results:
        lines += [
            "",
            f"## {r.checker}",
            "",
            "Agreement by kind: " + ", ".join(f"{k} {v:.2f}" for k, v in r.recall_by_kind.items()),
        ]
        if r.misses:
            lines += ["", "Disagreements:"]
            lines += [
                f"- {m['id']} ({m['kind']}, expected {m['label']}, got {m['verdict']}): {m['claim']}"
                for m in r.misses
            ]
    return "\n".join(lines) + "\n"


def build(name: str, settings: Settings) -> ClaimChecker:
    if name == "llm":
        return LLMClaimChecker(LLMFactory(settings).get("fast"), settings)
    return NLIClaimChecker(settings)


async def _main(names: list[str], batch: int, save: bool) -> int:
    settings = get_settings()
    pairs = load_pairs()
    results = []
    for name in names:
        checker = build(name, settings)
        verdicts, seconds = await run_checker(checker, pairs, batch)
        results.append(score(pairs, verdicts, checker.name, seconds))
    text = render(results, len(pairs))
    print(text)
    if save:
        REPORTS.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
        (REPORTS / f"{stamp}_verifier.md").write_text(text, encoding="utf-8")
        (REPORTS / f"{stamp}_verifier.json").write_text(
            json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8"
        )
        print(f"Saved evaluation/reports/{stamp}_verifier.md")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checker", choices=["llm", "nli", "both"], default="both")
    parser.add_argument("--batch", type=int, default=8, help="claims per LLM call")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    names = ["llm", "nli"] if args.checker == "both" else [args.checker]
    return asyncio.run(_main(names, args.batch, not args.no_save))


if __name__ == "__main__":
    sys.exit(main())
