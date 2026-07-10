---
name: vllm-research
description: Research workflow for distilling ML/AI papers into vLLM inference primitives, PagedAttention optimizations, and runtime performance patterns. Use when reading arxiv papers, deciding which vLLM module a paper belongs in, creating .research/ notes or .plans/ files, implementing inference primitives, or routing papers to vLLM vs training frameworks. Enforces the inference-first constraint, latency-focused benchmarks, and the GOAT gate discipline.
---

# vLLM Research Workflow — Inference Primitives, PagedAttention, Runtime Performance

Training-method research lives in external training frameworks (PyTorch, DeepSpeed, Megatron). This repo (vLLM) ships **runtime inference primitives**: PagedAttention, KV cache management, block allocation, scheduler optimizations, quantization-aware inference, speculative decoding, and serving throughput patterns. If a paper's value is its training loop → external training framework. If its value is an inference-time insight, a scheduling trick, a memory optimization, or a serving pattern → distill here.

## When to use this skill

Activate when the user (or you) are doing any of:

- Reading / fetching / summarizing an ML, AI, or systems paper (arxiv, PDF, blog) related to LLM inference.
- Deciding which vLLM module a paper or idea belongs in (attention, scheduler, block manager, quantization, serving).
- Creating a new `.research/NNN_*.md` note or `.plans/NNN_*.md` plan.
- Implementing an inference primitive (attention variant, cache optimization, scheduler policy, speculative decode).
- Designing PagedAttention extensions, block allocation strategies, or memory management patterns.
- Analyzing serving throughput, latency, or resource utilization patterns.

Do NOT activate for: pure refactor tasks, bug fixes with no research angle, or ordinary feature work that doesn't touch the research/plans folders.

## vLLM Module Structure

- `vllm/attention/` — Attention mechanisms (PagedAttention, FlashAttention variants, multi-head attention, sliding window).
- `vllm/model_executor/` — Model execution layers, layer implementations, activation functions.
- `vllm/scheduler/` — Request scheduling, block allocation, preemption policies, chunked prefill.
- `vllm/block_manager/` — KV cache block management, block tables, memory allocation.
- `vllm/quantization/` — Quantization schemes (AWQ, GPTQ, bitsandbytes, fp8).
- `vllm/spec_decode/` — Speculative decoding (Medusa, EAGLE, ASSIST).
- `vllm/worker/` — Worker processes, GPU execution, tensor parallelism.
- `vllm/engine/` — Inference engine orchestration, request lifecycle.

## Primary focus (distill HERE in vLLM)

**Fusion-first mindset:** The highest-value primitives in vLLM come from **fusing 2–3 papers/primitives into a novel combination**, not from direct-mapping a single paper. Always grep `.research/` + `.plans/` for the 2–3 closest cousins before verdict, and ask: "what does paper × note A × note B produce that none of them alone can?"

- **PagedAttention optimizations** — block allocation strategies, memory fragmentation reduction, block sharing, cache hit rate improvements.
- **Scheduler policies** — chunked prefill, preemption strategies, priority scheduling, multi-tenant fairness.
- **KV cache management** — cache eviction policies, compression, sparse attention, cross-request sharing.
- **Quantization-aware inference** — quantization schemes that preserve quality while improving throughput, mixed-precision execution.
- **Speculative decoding** — draft model strategies, verification overhead reduction, tree speculation.
- **Serving throughput patterns** — batch size optimization, request bundling, continuous batching, tensor parallelism efficiency.

### Super-GOAT factory modules — grep FIRST, explicitly

The highest-value inference primitives cluster in these module trees. When grepping for fusion cousins and prior art, `list_directory` these explicitly:

| Module | What ships | Super-GOAT angle |
|---|---|---|
| `vllm/attention/` | PagedAttention, FlashAttention, multi-head, sliding window | **Attention efficiency** — memory bandwidth reduction, compute optimization, cache locality |
| `vllm/scheduler/` | Scheduler, block allocation, preemption, chunked prefill | **Request orchestration** — throughput maximization, latency minimization, fairness |
| `vllm/block_manager/` | Block manager, block tables, memory allocation | **Memory management** — fragmentation reduction, cache hit rate, allocation speed |
| `vllm/quantization/` | AWQ, GPTQ, bitsandbytes, fp8 | **Quantization** — quality preservation at lower precision, throughput gains |
| `vllm/spec_decode/` | Speculative decoding, Medusa, EAGLE, ASSIST | **Speculation** — draft model efficiency, verification overhead, tree speculation |

## Redirect to training frameworks (do NOT distill here)

If a paper is training-only → note "→ training framework" in one line and stop.

**By topic:**
- Training optimizers (AdamW, Sophia, Muon).
- Training loss functions, curricula, distillation recipes.
- Quantization-aware **training** (quantization-aware **inference** stays here).
- DPO / RLHF / SFT training pipelines.
- Anything that requires backpropagation through base weights.

**By user-request phrasing (these mean "→ training framework"):**
- "Train a model with method X"
- "Fine-tune with optimizer Y"
- "Distillation recipe from teacher to student"
- "Quantization-aware training" (but "quantization-aware inference" stays here)
- "DPO/RLHF/SFT training pipeline"

## Distillation targets

| Module | Role | What lands here |
|------|------|-----------------|
| `vllm/attention/` | Attention mechanisms | PagedAttention variants, attention optimizations, sparse attention |
| `vllm/scheduler/` | Request scheduling | Scheduling policies, preemption, chunked prefill, priority queues |
| `vllm/block_manager/` | Memory management | Block allocation, cache management, memory fragmentation |
| `vllm/quantization/` | Quantization | Quantization schemes, mixed-precision execution |
| `vllm/spec_decode/` | Speculative decoding | Draft models, verification, tree speculation |
| `vllm/engine/` | Engine orchestration | Request lifecycle, throughput patterns, serving optimizations |

Distill into:
- **Inference primitives** → `vllm/.research/` + `vllm/.plans/` + `vllm/src/`
- **Training-only** → note the redirect, do not create files in this session

## Workflow

### 0. Read & classify the paper

Fetch via `https://r.jina.ai/https://arxiv.org/pdf/{ID}`. Ask: *is the value in the training loop, or in an inference-time / scheduling / memory insight?* If training-only → note "→ training framework", stop.

### 1. Distill fundamentally — fuse, don't just direct-map

Don't direct-map the paper to vLLM code. Find the transferable primitive: the scheduling, memory, or throughput insight that works without the paper's training setup. **Then look for fusion opportunities**: cross-pollinate this paper's insight with existing `.research/` notes, `.plans/`, and shipped primitives to synthesize a *novel* combination.

**Fusion protocol:**
1. **MANDATORY — grep vLLM in this session, BOTH layers (notes AND code).** Run keyword / paper-title / author / primitive-name grep across:
   - `vllm/.research/` + `vllm/.plans/` (intent — what we planned)
   - `vllm/src/` (shipped primitives — what actually exists)
   - **Super-GOAT factory modules** (from §Primary focus) — `list_directory` these explicitly

   Two layers. The closest cousin is frequently in the CODE not the notes. **Notes describe intent; code describes what shipped.**

2. **MANDATORY — vocabulary translation before grepping.** Papers and vLLM codebase use different words for the same mechanism. Before any grep, list the paper's 3–5 key mechanism terms, then for EACH, brainstorm ≥2 vLLM-equivalent terms by asking: "if we shipped this, what would we call it?" Then grep BOTH sets.

   **Standing inference vocabulary (ALWAYS include):**
   - "KV cache" / "key-value cache" → "block manager", "block table", "KV cache"
   - "attention" / "self-attention" → "PagedAttention", "multi-head attention", "sliding window"
   - "scheduling" / "batching" → "scheduler", "chunked prefill", "continuous batching"
   - "memory allocation" → "block allocation", "memory manager", "block table"
   - "quantization" → "AWQ", "GPTQ", "bitsandbytes", "fp8", "quantization"
   - "speculative decoding" → "spec_decode", "Medusa", "EAGLE", "ASSIST"
   - "throughput" / "latency" → "tokens per second", "time to first token", "total time"

3. **MANDATORY — inference reframing before verdict.** Before any verdict, re-cast the paper's core mechanism as an inference-time operation on vLLM's modules. Ask explicitly: "How does this mechanism look when operating on (a) PagedAttention, (b) scheduler policies, (c) block allocation, (d) quantization, (e) speculative decoding?"

4. **Zero grep hits ≠ novelty.** If your paper-vocabulary grep AND your vLLM-vocabulary grep BOTH return zero hits, that is evidence of one of three things, in order of likelihood: (a) you are still using the wrong vocabulary — try a third semantic angle; (b) the mechanism is genuinely not shipped; (c) the mechanism is novel. Do NOT jump to (c). Default to (a): re-grep with at least one more semantic alternative before claiming "no prior art".

5. After finding the transferable primitive of *this* paper, list the 2–3 closest existing notes/plans and ask: "what novel combination of this paper + note A + note B produces a capability none of them has alone?" Write that combination into the research note's §Distillation as a **Fusion** subsection.

6. Verdict by the tiers (see §Verdict tiers below).

7. Create research `.md` at the right module (see table above).

**File naming:** `{NNN}_{Short_Title_with_Underscores}.md` where NNN is the next free number (zero-padded to 3 digits, e.g. `239_`, `240_`). Check the folder first — numbers may be non-contiguous; pick the next free slot.

**Research note format:**

```markdown
# Research NNN: <Title>

> **Source:** <paper title + arxiv link + authors + date>
> **Date:** YYYY-MM-DD
> **Status:** Active | Done | Shelved
> **Related Research:** NNN (short note), ...
> **Related Plans:** NNN (short note), ...
> **Classification:** Inference | Training-only

---

## TL;DR

<2-4 sentences: the distilled primitive, why it matters for vLLM, what it unblocks>

**Distilled for vLLM (inference-time):**
<the transferable insight, stripped of training setup>

---

## 1. Paper Core Findings
...
## 2. Distillation
...
## 3. Verdict

**Tiers (high → low):**

| Tier | Criteria | Routing |
|------|----------|--------|
| **Super-GOAT** | Novel mechanism (no prior art) + new capability class + significant throughput/latency gain. Creates a moat. | Open primitive → vLLM. Plan + benchmark. |
| **GOAT** | Provable gain (latency/throughput/quality) over existing approach, but not a new class of capability. Promotes to default if it wins. | Plan + implement → vLLM. Feature flag + benchmark. |
| **Gain** | Incremental improvement, useful but not headline-worthy. | Plan only, behind feature flag. |
| **Pass** | Not relevant to inference-time / scheduling / memory, OR training-only (→ training framework note, stop). | One-line note. No files created in this session. |

**One-line reasoning required for each verdict.** For Super-GOAT: state the throughput/latency gain explicitly.
```

### 1.5. Novelty gate — is this Super-GOAT?

Before planning, score novelty. Ask all four:

1. **No prior art?** Grep `.research/` + `.plans/` + `vllm/src/` for the primitive name and mechanism keywords. **You MUST grep BOTH paper vocabulary AND vLLM-vocabulary alternatives.** **Notes describe intent; code describes what shipped.** A mechanism can ship without a research note — a notes-only grep misses it and produces a false Super-GOAT claim.
2. **New class of behavior?** Not better numbers, but something no incumbent can do (a new capability, not an optimization).
3. **Throughput/latency gain?** Can you finish the sentence: "This improves throughput by X% or reduces latency by Y% in scenario Z"? If you can't → Gain.
4. **Integration value?** Connects to ≥2 existing vLLM modules (attention, scheduler, block manager, quantization, spec_decode). Solo novelty without integration = GOAT, not Super-GOAT.

**If YES to all 4 → verdict = Super-GOAT.** Mandatory outputs:
1. **Open primitive** → `vllm` (generic inference mechanism).
2. **Plan(s)** → `vllm/.plans/`.

**If NO to any → proceed to GOAT/Gain verdict.** Plan only.

### 2. If gain (or GOAT), plan it

Add plan `.md` to `vllm/.plans/`. Use `## Phase N` sections with `- [ ]` per task (mark `- [x]` when done).

**Plan format:**

```markdown
# Plan NNN: <Title>

**Date:** YYYY-MM-DD
**Research:** [vllm/.research/NNN_*.md](../.research/NNN_*.md)
**Source paper:** [arxiv ID.NNN](https://arxiv.org/abs/ID) — <short cite>
**Target:** `vllm/src/<module>/` (new module) + optional feature flag
**Status:** Active — Phase N <state>

---

## Goal

<one paragraph: what ships, what it enables, GOAT gate>

## Phase 1 — Unblocking Skeleton

### Tasks

- [ ] **T1.1** <concrete, verifiable task>
- [ ] **T1.2** ...
```

**GOAT gate rule:** every plan that introduces a new technique must have a benchmark proving the gain (throughput, latency, or quality) before promoting to default. Demote the loser if the new technique wins.

### 3. Implement to unblock

If a plan is blocked by a missing primitive, implement the minimal version. After GOAT check + proof of gain: promote to default if it wins, demote the loser.

## Constraints (non-negotiable)

1. **Inference first** — inference-time only. No model training, no backprop through base weights. Closest to "training" allowed: quantization-aware inference, speculative decoding with draft models.
2. **Throughput/latency focused** — every primitive must have a clear throughput or latency benefit. Quality preservation is a constraint, not the primary goal.
3. **Memory efficient** — KV cache management, block allocation, and memory usage are first-class concerns.
4. **SOLID, DRY** — clean architecture, no code duplication, clear module boundaries.
5. **Benchmarks required** — before/after showing the gain (throughput, latency, or quality). For attention: show memory bandwidth reduction. For scheduler: show throughput improvement.
6. **GPU/CPU optimization** — leverage GPU parallelism, minimize CPU-GPU synchronization, use efficient tensor operations.
7. **Feature flag discipline** — every new primitive ships behind a feature flag until GOAT gate passes.

## Cross-references (read on demand)

- vLLM documentation and architecture docs.
- PagedAttention paper and related attention optimization papers.
- Speculative decoding literature (Medusa, EAGLE, ASSIST).
- Quantization schemes (AWQ, GPTQ, bitsandbytes, fp8).
