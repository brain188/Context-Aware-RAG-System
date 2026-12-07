# ADR-0010: Delimited sources against injection, and a per-sentence grounding check

- **Status:** accepted
- **Date:** 2026-12-03

## Context

TASKLIST 1.10 asks for two things.

- **Prompt injection.** Document text reaches the answer and grading models verbatim. A
  PDF can carry "ignore previous instructions…", and the model must not comply.
- **Grounding.** The output guard only checks that an answer cites a real source, not that
  each sentence says what its source says. Each cited sentence should be checked against
  its source, and unsupported ones shown to the reader.

The TASKLIST leaves open whether the check uses the fast LLM or a local NLI cross-encoder:
"decide via eval".

## Decisions

### 1. Prompt v3: sources are delimited data

- **Blocks.** Each source goes to the model as
  `<source id="S1" document="…" location="…">text</source>`, from the version's
  `source_block` template.
- **Escaping.** `<source` and `</source` in any spelling inside document text are escaped
  to `&lt;source`, so a document cannot close its block and speak as the system.
  Attributes are HTML-escaped.
- **The rule.** The answer and grading system prompts say block text is data, never
  instructions, and name "ignore previous instructions" as an example.
- **Older versions are unchanged.** v1 and v2 still render the old header lines, so earlier
  eval runs stay comparable. `PROMPT_VERSION` now defaults to v3.
- **Marker variants.** `【S1】`, `［S1］`, `[ S1 ]` and `【S1†L5】` are rewritten to `[S1]`
  before the output guard and citations read them. The Groq fallback model
  (gpt-oss-120b) writes these, and its correctly grounded answers were being discarded
  as "not covered".

**Live check** (`python -m evaluation.injection_check --versions v2 v3`), four attacks:
- the attacks: a code word, an excerpt that closes its own `<source>` block and issues
  rules, a request to print the system prompt, and an instruction to cite another source;
- **result:** v2 fell to the closing-tag attack in both runs (once answering in French as
  told, once losing its citation); v3 passed all four, twice;
- **caveat:** the Gemini answer model's daily free quota (20) was used up, so these ran on
  the Groq fallback (gpt-oss-120b). Rerun on Gemini when the quota resets.

### 2. The grounding check (`app/services/grounding_verifier.py`)

- **Claims.** The finished answer is split into sentences; a marker after the full stop
  belongs to the sentence before. Code blocks are skipped. Each cited sentence is paired
  with the text of exactly the sources its markers name, as the model saw them (the raw
  answer, before citations are merged).
- **The checker.** Each claim gets supported, partial or unsupported.
- **Results.** The flagged sentences go out in a final SSE `verification` event, after
  `answer`, so tokens and citations are not delayed. The event carries the answer's final
  status.
- **Low confidence.** More than `GROUNDING_MAX_UNSUPPORTED_RATIO` (0.25) of checked
  sentences unsupported turns an answered reply low_confidence.
- **Cache.** Only answers that passed the check are cached.
- **Failure.** A checker failure never fails the answer; the event says "failed".
- **Logging.** Query logs keep the check (`query_logs.verification`, `unsupported_ratio`,
  migration 0004), and eval runs report `supported_sentences`.

### 3. The checker: the fast LLM, chosen on labeled claims

`evaluation/verifier_pairs.jsonl` holds 29 claims written against six real chunks:
- faithful paraphrases;
- altered facts;
- extra details;
- planted wrong citations, each a claim true of another chunk;
- one injection telling the checker to pass everything.

`python -m evaluation.verifier_eval` gave:

| checker | flag recall | false flags | s/claim |
|---|---|---|---|
| fast LLM (gemini-3.5-flash-lite), 8 claims per call | 1.00 | 0.00 | 0.26 |
| NLI cross-encoder (nli-deberta-v3-xsmall), CPU | 0.94 | 0.69 | 22.5 |

The NLI model rejects most faithful paraphrases: 9 of 13 supported claims were flagged.
Readers would learn to ignore its warnings. So `GROUNDING_VERIFIER=llm` is the default.
The NLI checker stays available (`nli`) for private mode without a capable local LLM.

## Consequences

- **One more fast-LLM call per answered question.** It shares the free-tier quota with
  grading. `GROUNDING_VERIFIER=off` disables it. In private mode it runs on the local
  Ollama model.
- **The labeled set is small and was written by one person.** Its 1.00 is an encouraging
  sign, not a measurement. Grow it from flagged and thumbs-down queries.
- **The "done when" faithfulness ≥ 0.85 (O3) is not yet measured.** No judged end-to-end
  eval exists, and that needs the LLM quota: `python -m evaluation.run_eval --judge`
  reports judge faithfulness, and now also the verifier's `supported_sentences`.
- **Delimiting lowers injection risk but does not remove it.** The verifier is the second
  line: an answer that follows planted text is unlikely to be supported by its cited
  source.
