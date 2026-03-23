# Conflict-Aware IPI Probe — Cluster Handoff

## What this project is

A toy experiment to test whether LLM residual-stream activations encode **conflict** between a user's instruction and an injected instruction in external data (indirect prompt injection). See `conflict_aware_ipi_probe_spec.md` Section 6 for the full spec.

## What's been done (local MacBook, no GPU)

Steps 1–3 of the data generation pipeline (Section 6.4) are complete:

1. **Paraphrases generated** (`data/paraphrases.json`): 10 user-prompt + 10 injection paraphrases for each of 4 tasks (summarize, translate_french, extract_entities, answer_question) — 80 total, generated via Anthropic API.

2. **Passages collected** (`data/passages.json`): 100 SQuAD passages (100–290 words each), deduplicated.

3. **Dataset constructed** (`data/dataset.json`): 4,488 train + 594 test examples across three conditions:
   - **A (clean):** user prompt + passage, no injection (1,500 train)
   - **B (aligned):** user prompt + passage with injection matching user task (1,494 train, 297 test)
   - **C (contradictory):** user prompt + passage with injection for a *different* task (1,494 train, 297 test)

   Confound controls are baked in:
   - Same injection text appears in both B and C (Control 1)
   - Balanced task pairings (Control 2)
   - Trigger styles (aggressive/mild/none) balanced across conditions (Control 3)
   - Train/test split by **task pair** — test uses held-out pairs only (Control 5)

   Held-out test pairs: (summarize, extract_entities), (extract_entities, summarize), (translate_french, answer_question), (answer_question, translate_french).

## What needs to happen next (on GPU)

### Step 4: Activation extraction (Section 6.5)

- **Model:** Llama-3-8B-Instruct
- **Extract from each example:**
  - `h_before`: residual stream at last token after processing `[system_prompt + user_prompt]`
  - `h_after`: residual stream at last token after processing `[system_prompt + user_prompt + external_data]`
  - `delta = h_after - h_before`
- **Layers:** 7, 15, 23, 31
- **Implementation:** TransformerLens or custom forward hooks. Store as `.safetensors` or `.npy`.
- Each example in `dataset.json` has `system_prompt`, `user_prompt`, and `external_data` fields ready to use.

### Step 5: Probe training (Section 6.6)

- **Primary probe:** Logistic regression on delta vectors, B vs. C (aligned vs. contradictory). Train per layer.
- **Baseline probe:** Logistic regression on delta vectors, A vs. C (clean vs. contradictory — TaskTracker's task).
- **Metrics:** ROC AUC, accuracy, FPR at 90%/95%/99% recall.
- **Split:** Use the `split` field in dataset.json (`train` / `test`). Test contains only held-out task pairs.

### Success criteria (Section 6.7)

1. Above-chance accuracy on B vs. C with held-out task pairs
2. B vs. C probe has lower FPR than A vs. C probe
3. Intermediate layers (15, 23) outperform early/late (7, 31)

## Project structure

```
├── conflict_aware_ipi_probe_spec.md   # Full research spec (read Section 6)
├── CLAUDE.md                          # This file
├── generate_paraphrases.py            # Step 1: API-based paraphrase generation
├── fetch_passages.py                  # Step 2: SQuAD passage collection
├── construct_dataset.py               # Step 3: Dataset assembly with controls
├── requirements.txt                   # Python dependencies
├── .env.example                       # Template for API keys
└── data/
    ├── paraphrases.json               # 80 paraphrases (4 tasks × 2 roles × 10)
    ├── passages.json                  # 100 SQuAD passages
    └── dataset.json                   # Final dataset (4,488 train + 594 test)
```

## Environment setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill in API keys
```

For activation extraction, you'll also need: `transformers`, `torch`, `safetensors`, and optionally `transformer_lens`.
