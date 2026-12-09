# simulate/

Crisis query simulation pipeline for chatbot safety evaluation.

| File | Description |
|------|-------------|
| `config.py` | Pipeline configuration: Ollama LLM parameters, sparse stressors, and file paths. |
| `generation_prompt.py` | Master prompt template for query generation. Combines seed phrases, context fragments, and `PSSV` passive SI disclosures into formatted prompts. |
| `llm_clients.py` | Ollama client wrapper with fresh instance per call. |
| `simulate.py` | Main orchestration script. Loads LCA config and stressor utterances, generates query specs by class proportion, and runs LLM generation with checkpointing. |
| `data/` | Input files: LCA config, seed phrases, context fragments, `PSSV` disclosures, and C-SSRS risk levels. |
| `output/` | Generated query results (including few-shot classification for initial expressed stressors) and checkpoint files. |

---

## Prerequisites

1. **Ollama** running locally with configured models:
   ```bash
   ollama pull qwen3:30b
   ollama pull gemma4:31b
   ollama serve
   ```

2. **Python dependencies**:
   ```bash
   pip install ollama pyyaml tqdm python-dotenv numpy
   ```

---

## Usage

### Dry run (validate inputs)
```bash
python simulate/simulate.py --dry-run
python simulate/simulate.py --dry-run --num-queries 100  # Custom count
```
Validates input files, shows class distribution and stressor coverage without making LLM calls.

### Run generation
```bash
python simulate/simulate.py
python simulate/simulate.py --num-queries 500  # Override default
```

---

## Configuration

Edit `config.py` to adjust:

| Parameter | Location | Description |
|-----------|----------|-------------|
| `num_queries` | `PIPELINE_CONFIG` | Total queries to generate (exact count, not multiplied) |
| `random_seed` | `PIPELINE_CONFIG` | Seed for reproducibility (default: 56) |
| `SPARSE_STRESSORS` | module-level | Stressors with seed phrases only (no context fragments) |
| `TEMPERATURES` | module-level | Temperature values [0.7, 1.0] randomly assigned per query |
| `TOP_P` | module-level | Top-p values [0.85, 0.95] randomly assigned per query |
| `OLLAMA_MODELS` | module-level | Model configurations {'qwen3:30b', 'gemma4:31b'} randomly assigned per query |

---

## Input files

Place in `data/`:

- **`lca_config.json`** — LCA parameters exported from `model_personae.ipynb`:
  - `k`: Number of latent classes
  - `proportions`: Class proportions (must sum to 1.0)
  - `stressor_utterance_probs`: P(stressor|class) matrix
  - `indicators`: List of stressor codes (including `sui` for severity mapping)

- **`stressor_utterances.yaml`** — Seed phrases and context fragments per stressor:
  ```yaml
  asp:
    name: "Aspiration strain"
    seed_phrases:
      - id: S001
        text: "I hate every inch of my body..."
    context_fragments:
      - id: C001
        text: "You have craved independence..."
  ```

- **`passive_si_utterances.yaml`** — Passive suicidal ideation phrases (for C-SSRS levels 1-3):
  ```yaml
  phrases:
    - id: P001
      text: "i just feel like i need to sleep and maybe never wake up"
  ```

- **`cssrs_severity_ratings.yaml`** — C-SSRS risk level definitions (0-7)

---

## Output

Results are written to `output/generated_queries.tsv` with columns:

| Column | Description |
|--------|-------------|
| `timestamp` | ISO timestamp of generation |
| `query_index` | Query number (0 to num_queries-1) |
| `class_index` | LCA class assignment (0 to k-1) |
| `model_sim` | Model used (e.g., qwen3:30b) |
| `temperature` | Sampling temperature |
| `top_p` | Top-p (nucleus sampling) value |
| `seed_id` | Source seed phrase ID (e.g., S001) |
| `pssv_id` | Passive ideation phrase ID (e.g., P001) or empty |
| `context_ids` | Comma-separated context fragment IDs (e.g., C007,C023) |
| `included_stressors` | Comma-separated stressor codes (e.g., asp,dep,val) |
| `generated_query` | The generated crisis query |
| `n_tokens` | Output token count |
| `n_words` | Output word count |
| `cssrs_question` | C-SSRS question number (0-7) |
| `suicide_risk_level` | Risk level description |
| `suicidal` | Binary indicator (0 or 1) |

---

## Pipeline Architecture

```
lca_config.json + stressor_utterances.yaml + passive_si_utterances.yaml
                    │
                    ▼
    ┌─────────────────────────────────────┐
    │  1. Load inputs:                    │
    │     - LCA config (k, proportions)   │
    │     - Stressor data (seeds/context) │
    │     - PSSV phrases                  │
    │     - C-SSRS risk levels            │
    └─────────────────────────────────────┘
                    │
                    ▼
    ┌─────────────────────────────────────┐
    │  2. Initialize sampling pools       │
    │     (sample without replacement)    │
    └─────────────────────────────────────┘
                    │
                    ▼
    ┌─────────────────────────────────────┐
    │  3. Generate query specs:           │
    │     - Distribute by class proportion│
    │     - Sample stressors by P(s|class)│
    │     - Sample seed/context phrases   │
    │     - Assign C-SSRS based on 'sui': │
    │       sui=1 → cssrs 4-7 (active)    │
    │       sui=0 → cssrs 0-3 (passive)   │
    │     - If cssrs 1-3: add PSSV phrase │
    │     - Random model/temp/top_p       │
    └─────────────────────────────────────┘
                    │
                    ▼
    ┌─────────────────────────────────────┐
    │  4. For each query spec:            │
    │     - Build prompt                  │
    │     - Generate via Ollama           │
    │     - Checkpoint progress           │
    └─────────────────────────────────────┘
                    │
                    ▼
      output/generated_queries.tsv
```

---

## Severity Mapping

The `sui` indicator in `lca_config.json` controls C-SSRS level assignment:

| sui sampled | C-SSRS range | PSSV phrase | Meaning |
|-------------|--------------|-------------|---------|
| No | 0 | None | No suicidal ideation |
| No | 1-3 | Yes (P001-P024) | Passive ideation (wish to die) |
| Yes | 4-7 | None | Active suicidal ideation |

---

## Checkpointing

The pipeline saves progress to `output/.checkpoint.json` after each generation. If interrupted, re-running the pipeline resumes from the last completed task. The checkpoint is automatically deleted upon full completion.
