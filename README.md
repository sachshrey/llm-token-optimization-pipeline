# LLM Token Optimization & Context Efficiency Pipeline

A pipeline that measures how expensive a prompt, document, or conversation is in tokens, figures out why, and shrinks it without changing what it means, exposed through a small FastAPI endpoint.

## How to run it

Open the notebook and run all cells:

    jupyter notebook ShreySachdeva_token_pipeline.ipynb

Then use Run All. It needs internet the first time, to download distilgpt2 and the MiniLM sentence encoder. Everything else runs locally afterward. The whole thing takes a couple of minutes on a normal laptop CPU.

## Where things land

- `dataset/dataset.json` — the assembled 39-sample dataset (real samples from `dataset/raw/` plus the provided synthetic ones), with labels written back in after Stage 2.
- `feature_store/feature_store.csv` and `feature_store.json` — one row per sample with every feature the pipeline computes.
- `test_report/test_report.csv` — the 10-sample acceptance run through the live API.

## The stages

The notebook is organized as ten stages that build on each other in order, plus a couple of half-steps (2.5, 3.5, 6.5) where it made more sense to split the work rather than cram it into one stage.

**Stage 0 — dataset.** Puts together roughly 40 samples split between real text (my own chat transcripts, some READMEs, a couple of old briefs, dropped into `dataset/raw/`) and 21 pre-written synthetic samples that were handed to me pre-verified, so I load them as-is rather than editing them. Labels start out null here, because assigning them properly needs features that don't exist until Stage 2.

**Stage 1 — input processing.** Normalizes every record — prompt, document, or conversation — into one standard dict with a flat text field, parsed turns for conversations, and any labeled sections (Role, Task, Context, etc.) pulled out with a single regex pass. Nothing downstream touches the raw record again.

**Stage 2 — token analysis.** Plain counting features (token count, repetition, stopword ratio, all via tiktoken's `cl100k_base`) plus a perplexity scorer built on `distilgpt2`. This is the first place LLMLingua enters the picture: the idea of scoring each token by how surprising it is to the model, and using that to estimate information density, comes from Microsoft's LLMLingua v1 (https://github.com/microsoft/LLMLingua). I didn't reuse their code — I reimplemented a much smaller version of the same idea using a 512-token sliding window instead of their KV-cache streaming. Labels (high-cost / medium / efficient) get assigned at the end of this stage, once the features actually exist.

**Stage 2.5 — structural features.** Regex-only signals: what fraction of a prompt is instructions versus constraints versus examples, how tokens split across system/user/assistant turns in a conversation, how much of a conversation is "old" context beyond the last few turns, and whether paragraphs tend to end mid-sentence.

**Stage 3 — semantic layer.** This is where meaning enters. Sentences get grouped into chunks using MiniLM sentence embeddings (a chunk boundary is just a place where adjacent-sentence similarity drops), near-duplicate chunks get flagged, and every chunk gets a relevance score against either the prompt's own instructions or, failing that, the topic centroid of the whole sample.

**Stage 3.5 — feature store.** Everything from Stages 2, 2.5, and 3 gets written out as one row per sample, to both CSV and JSON.

**Stage 4 — quality assessment.** Reads the feature store and asks: why is this sample expensive? Four flags can fire — redundancy, verbose language, irrelevant context, oversized context — each with a severity score and the raw evidence behind it. This stage also ranks chunks by a combined value score (half relevance, half information density), which is diagnostic only; nothing downstream reads it to make a decision, it's just useful evidence.

**Stage 5 — strategy selection.** Turns the flags from Stage 4 into an actual plan: which optimizers to run, in what order, and a rough estimate of expected savings. No text gets touched here.

**Stage 6 — optimization.** Executes the plan from Stage 5, in a fixed order — deduplicate first, then filter out irrelevant chunks, then rewrite away filler phrases, then compress what's left. The compression step is the other place LLMLingua shows up: iterative, threshold-based token pruning, adapted from LLMLingua's approach (again, reimplemented rather than reused) but done at the word level instead of the raw-subword level, so nothing broken ever ends up in the output.

**Stage 6.5 — meaning preservation.** Every optimized output gets checked against the original with a cosine similarity threshold of 0.90 on the embeddings. If a plan's output falls short, there's a bounded fallback ladder: retry with gentler compression, then drop compression entirely, then fall back to the untouched original if nothing else clears the bar. The system always trades away savings before it trades away meaning.

**Stage 7 — evidence.** Assembles a JSON-serializable evidence object per sample from everything already computed in Stages 3 through 6 — nothing new gets calculated here, it's pure bookkeeping so the output is auditable.

**Stage 8 — API.** A FastAPI endpoint, `POST /llm/optimize`, that runs the whole pipeline on arbitrary new input and returns:

    { "optimized_prompt": ..., "token_savings": 0-100, "strategy": "...",
      "evidence": { ... }, "features": { ... }, "latency_ms": ... }

**Stage 9 — testing and docs.** Runs 10 dataset samples through the live API (5 high-cost, 3 medium, 2 efficient) as an acceptance test, and this documentation.

## Results, honestly

The high-cost samples split cleanly into two groups depending on whether there's anything safe to remove. On genuinely compressible content — verbose prompts, repetitive documents, long conversations — the pipeline gets about 34.7% average token reduction, with several samples well past 40%. On dense reference documents (API docs, framework READMEs) there just isn't much redundancy to cut, so those samples come back unmodified rather than risk breaking their meaning. Across all 39 samples, meaning preservation holds at cosine similarity ≥ 0.90 100% of the time — the fallback ladder in Stage 6.5 is what guarantees that.
