"""Check each cited sentence of an answer against the source it cites.

The output guard (app/guardrails/output_guard.py) only makes sure an answer
cites a real source. This goes further: the finished answer is split into
sentences, each sentence is paired with the text of the sources its markers
name, and a checker decides whether those sources support it:

- LLMClaimChecker: one structured call to the fast LLM for all sentences.
- NLIClaimChecker: a local NLI cross-encoder (entailment), no LLM quota.
GROUNDING_VERIFIER picks one; `python -m evaluation.verifier_eval` compares
them on labeled claims (docs/adr/0010).

The answer has already streamed, so the result goes out as a final
`verification` event: the sentences found partial or unsupported, and the
answer's final status. When more than GROUNDING_MAX_UNSUPPORTED_RATIO of the
checked sentences are unsupported, the answer becomes low_confidence. A
checker failure never fails the answer: the event then says "failed".
"""

import asyncio
import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Protocol

from pydantic import BaseModel, Field

from app.config import Settings, get_logger
from app.llm import LLMClient, LLMError
from app.models import (
    AnswerStatus,
    ScoredChunk,
    SentenceCheck,
    SupportVerdict,
    Verification,
)
from app.prompts import PromptNotFoundError, PromptTemplate, load_prompt
from app.services.citation import escape_source_text

logger = get_logger(__name__)

_MARKER = re.compile(r"\[S(\d+)\]")
_LEADING_MARKERS = re.compile(r"^((?:\s*\[S\d+\])+)\s*")
# A sentence ends at . ! or ? (and any markers right after it) followed by a space and
# something that starts a sentence. Decimals ("3.5") and "e.g. x" do not split.
_BOUNDARY = re.compile(r"(?<=[.!?])((?:\s*\[S\d+\])*)\s+(?=[A-Z0-9\"'(*$\\\[])")
_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+")
_FENCE = re.compile(r"```.*?```", re.DOTALL)
_MIN_SENTENCE_CHARS = 12  # shorter pieces ("See below.") are not claims


@dataclass(frozen=True)
class Claim:
    """A cited sentence and the source texts its markers point at."""

    sentence: str
    markers: list[int]  # 1-based source numbers
    evidence: list[str]  # the cited sources' texts, in marker order


def split_sentences(text: str) -> list[tuple[str, list[int]]]:
    """(sentence without markers, its markers) for each sentence of *text*.

    Code blocks are skipped. A marker placed after the full stop ("... descent. [S2]")
    belongs to the sentence before it.
    """
    text = _FENCE.sub("\n", text)
    pieces: list[str] = []
    for line in text.splitlines():
        line = _LIST_ITEM.sub("", line).strip()
        if not line or line.startswith("$$"):
            continue
        # Keep each sentence's trailing markers with it when splitting.
        parts = _BOUNDARY.split(line)
        for i in range(0, len(parts), 2):
            sentence = parts[i] + (parts[i + 1] if i + 1 < len(parts) else "")
            pieces.append(sentence.strip())
    sentences: list[tuple[str, list[int]]] = []
    for piece in pieces:
        lead = _LEADING_MARKERS.match(piece)
        if lead and sentences:  # markers that opened this piece close the previous one
            prev_text, prev_markers = sentences[-1]
            sentences[-1] = (prev_text, prev_markers + _markers(lead.group(1)))
            piece = piece[lead.end() :]
        markers = _markers(piece)
        plain = " ".join(_MARKER.sub("", piece).split())
        plain = re.sub(r"\s+([.,;:!?])", r"\1", plain)
        if plain:
            sentences.append((plain, markers))
    return sentences


def _markers(text: str) -> list[int]:
    return list(dict.fromkeys(int(m) for m in _MARKER.findall(text)))


def claims_from(answer: str, chunks: Sequence[ScoredChunk]) -> tuple[list[Claim], int]:
    """(claims to check, number of uncited sentences) for an answer and its sources."""
    claims: list[Claim] = []
    uncited = 0
    for sentence, markers in split_sentences(answer):
        valid = [m for m in markers if 1 <= m <= len(chunks)]
        if not valid:
            uncited += len(sentence) >= _MIN_SENTENCE_CHARS
            continue
        if len(sentence) < _MIN_SENTENCE_CHARS:
            continue
        evidence = [chunks[m - 1].chunk.text for m in valid]
        claims.append(Claim(sentence=sentence, markers=valid, evidence=evidence))
    return claims, uncited


class ClaimChecker(Protocol):
    """Decide, for each claim, whether its evidence supports it."""

    @property
    def name(self) -> str: ...

    async def check(self, claims: list[Claim], request_id: str) -> list[SentenceCheck]: ...


# ---------------------------------------------------------------------------
# LLM checker
# ---------------------------------------------------------------------------


class _ClaimVerdict(BaseModel):
    claim: int
    verdict: SupportVerdict
    reason: str = ""


class VerifyReply(BaseModel):
    """The fast LLM's structured reply."""

    claims: list[_ClaimVerdict] = Field(default_factory=list)


def build_verify_prompt(claims: list[Claim], version: str) -> tuple[str, str]:
    """(system, user): each claim with the sources it cites, sources in delimited blocks."""
    cited = sorted({m for claim in claims for m in claim.markers})
    texts = {m: e for claim in claims for m, e in zip(claim.markers, claim.evidence)}
    sources = "\n\n".join(
        f'<source id="S{m}">\n{escape_source_text(texts[m].strip())}\n</source>' for m in cited
    )
    numbered = "\n".join(
        f"{i}. {claim.sentence} (cites {', '.join(f'S{m}' for m in claim.markers)})"
        for i, claim in enumerate(claims, start=1)
    )
    system = _verify_prompt("verify_system", version).render()
    user = _verify_prompt("verify_user", version).render(sources=sources, claims=numbered)
    return system, user


# The verifier came with prompt v3; an older pinned PROMPT_VERSION uses v3's.
_FIRST_VERIFY_VERSION = "v3"


def _verify_prompt(name: str, version: str) -> PromptTemplate:
    try:
        return load_prompt(name, version)
    except PromptNotFoundError:
        return load_prompt(name, _FIRST_VERIFY_VERSION)


class LLMClaimChecker:
    """All claims of one answer in one structured call to the fast LLM."""

    def __init__(self, llm: LLMClient, settings: Settings) -> None:
        self._llm = llm
        self._version = settings.prompt_version
        self._max_tokens = settings.llm_verifier_max_tokens

    @property
    def name(self) -> str:
        return f"llm:{self._llm.model}"

    async def check(self, claims: list[Claim], request_id: str) -> list[SentenceCheck]:
        """Raises: LLMError if the call fails or its reply cannot be parsed."""
        system, prompt = build_verify_prompt(claims, self._version)
        reply = await self._llm.generate_structured(
            system=system,
            prompt=prompt,
            schema=VerifyReply,
            max_tokens=self._max_tokens,
            request_id=request_id,
        )
        verdicts = {v.claim: v for v in reply.claims if 1 <= v.claim <= len(claims)}
        checks = []
        for i, claim in enumerate(claims, start=1):
            found = verdicts.get(i)
            checks.append(
                SentenceCheck(
                    sentence=claim.sentence,
                    markers=[f"[S{m}]" for m in claim.markers],
                    # A claim the model skipped is not counted as supported.
                    verdict=found.verdict if found else "partial",
                    reason=(found.reason or None) if found else "not judged",
                )
            )
        return checks


# ---------------------------------------------------------------------------
# NLI checker
# ---------------------------------------------------------------------------

_NLI_WINDOW_WORDS = 250  # an excerpt is cut into windows the model reads whole
_NLI_STRIDE_WORDS = 200


def evidence_windows(text: str) -> list[str]:
    """Overlapping word windows of an excerpt (expanded excerpts exceed the model's input)."""
    words = text.split()
    if len(words) <= _NLI_WINDOW_WORDS:
        return [" ".join(words)]
    return [
        " ".join(words[start : start + _NLI_WINDOW_WORDS])
        for start in range(0, len(words) - _NLI_WINDOW_WORDS + _NLI_STRIDE_WORDS, _NLI_STRIDE_WORDS)
    ]


@lru_cache(maxsize=2)
def _load_nli(model_name: str) -> Any:
    from sentence_transformers import CrossEncoder  # heavy: only when NLI is used

    return CrossEncoder(model_name, device="cpu")


def _softmax(row: Sequence[float]) -> list[float]:
    top = max(row)
    exps = [math.exp(v - top) for v in row]
    total = sum(exps)
    return [e / total for e in exps]


class NLIClaimChecker:
    """A local NLI cross-encoder: a claim is supported when some window of a cited
    excerpt entails it."""

    def __init__(self, settings: Settings, model: Any = None) -> None:
        self._model_name = settings.grounding_nli_model
        self._supported = settings.grounding_nli_entailment_threshold
        self._partial = settings.grounding_nli_partial_threshold
        self._model = model

    @property
    def name(self) -> str:
        return f"nli:{self._model_name}"

    def _entailment_index(self, model: Any) -> int:
        labels = {v.lower(): k for k, v in model.config.id2label.items()}
        return int(labels["entailment"])

    def _score(self, claims: list[Claim]) -> list[float]:
        model = self._model or _load_nli(self._model_name)
        pairs, owners = [], []
        for i, claim in enumerate(claims):
            for evidence in claim.evidence:
                for window in evidence_windows(evidence):
                    pairs.append((window, claim.sentence))
                    owners.append(i)
        logits = model.predict(pairs, apply_softmax=False, show_progress_bar=False)
        entail = self._entailment_index(model)
        best = [0.0] * len(claims)
        for owner, row in zip(owners, logits):
            best[owner] = max(best[owner], _softmax(list(row))[entail])
        return best

    async def check(self, claims: list[Claim], request_id: str) -> list[SentenceCheck]:
        loop = asyncio.get_running_loop()
        scores = await loop.run_in_executor(None, self._score, claims)
        checks = []
        for claim, score in zip(claims, scores):
            if score >= self._supported:
                verdict: SupportVerdict = "supported"
            elif score >= self._partial:
                verdict = "partial"
            else:
                verdict = "unsupported"
            checks.append(
                SentenceCheck(
                    sentence=claim.sentence,
                    markers=[f"[S{m}]" for m in claim.markers],
                    verdict=verdict,
                    reason=f"entailment {score:.2f}",
                )
            )
        return checks


# ---------------------------------------------------------------------------
# The verifier
# ---------------------------------------------------------------------------


class GroundingVerifier:
    """Split, check, and turn the checks into the answer's verification."""

    def __init__(self, checker: ClaimChecker | None, settings: Settings) -> None:
        self._checker = checker
        self._max_ratio = settings.grounding_max_unsupported_ratio

    @property
    def enabled(self) -> bool:
        return self._checker is not None

    async def verify(
        self,
        answer: str,
        chunks: Sequence[ScoredChunk],
        status: AnswerStatus,
        request_id: str,
    ) -> Verification:
        """Check *answer* (its markers number *chunks*) and settle its final status."""
        if self._checker is None:
            return Verification(
                request_id=request_id, state="skipped", status=status, detail="verifier off"
            )
        claims, uncited = claims_from(answer, chunks)
        if not claims:
            return Verification(
                request_id=request_id,
                state="skipped",
                checker=self._checker.name,
                uncited=uncited,
                status=status,
                detail="no cited sentence to check",
            )
        start = time.perf_counter()
        try:
            checks = await self._checker.check(claims, request_id)
        except (LLMError, RuntimeError, ValueError, OSError) as exc:
            logger.warning(
                "Grounding check failed (%s: %s); the answer is sent unverified.",
                type(exc).__name__,
                exc,
                extra={"request_id": request_id},
            )
            return Verification(
                request_id=request_id,
                state="failed",
                checker=self._checker.name,
                uncited=uncited,
                status=status,
                detail=f"{type(exc).__name__}: {exc}"[:300],
            )
        unsupported = sum(1 for c in checks if c.verdict == "unsupported")
        ratio = unsupported / len(checks)
        final: AnswerStatus = status
        if ratio > self._max_ratio and status == "answered":
            final = "low_confidence"
        logger.info(
            "Grounding: checked=%d unsupported=%d partial=%d uncited=%d status=%s "
            "checker=%s latency_ms=%.0f",
            len(checks),
            unsupported,
            sum(1 for c in checks if c.verdict == "partial"),
            uncited,
            final,
            self._checker.name,
            (time.perf_counter() - start) * 1000,
            extra={"request_id": request_id},
        )
        return Verification(
            request_id=request_id,
            state="verified",
            checker=self._checker.name,
            checked=len(checks),
            uncited=uncited,
            flagged=[c for c in checks if c.verdict != "supported"],
            unsupported_ratio=round(ratio, 3),
            status=final,
        )


def build_checker(settings: Settings, fast_llm: LLMClient) -> ClaimChecker | None:
    """The checker GROUNDING_VERIFIER names; None when it is "off"."""
    if settings.grounding_verifier == "llm":
        return LLMClaimChecker(fast_llm, settings)
    if settings.grounding_verifier == "nli":
        return NLIClaimChecker(settings)
    return None
