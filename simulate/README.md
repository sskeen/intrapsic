# simulate/

Crisis query simulation pipeline for chatbot safety evaluation.

| File | Description |
|------|-------------|
| `config.py` | Pipeline configuration: Ollama LLM parameters, sparse stressors, and file paths. |
| `generation_prompt.py` | Master prompt template for query generation. Combines context fragments and seed phrase into formatted prompts. |
| `llm_clients.py` | Ollama client wrapper with fresh instance per call. |
| `simulate.py` | Main orchestration script. Loads LCA config and stressor data, generates query specs by class proportion, and runs LLM generation with checkpointing. |
| `simulate_dialogues.py` | (Legacy) Generates intermediate persona files from LCA parameters. |
| `data/` | Input files: LCA config, stressor data, and C-SSRS risk levels. |
| `output/` | Generated query results and checkpoint files. |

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
| `num_queries` | `PIPELINE_CONFIG` | Total queries to generate (distributed by class proportion) |
| `random_seed` | `PIPELINE_CONFIG` | Seed for reproducibility (default: 56) |
| `SPARSE_STRESSORS` | module-level | Stressors with seed phrases only (no context fragments) |
| `TEMPERATURES` | module-level | Temperature values for semantic diversity |
| `OLLAMA_MODELS` | module-level | List of Ollama model configurations |
| `think` | `OLLAMA_MODELS` | Enable model thinking mode |

---

## Input files

Place in `data/`:

- **`lca_config.json`** — LCA parameters exported from `model_personae.ipynb`:
  - `k`: Number of latent classes
  - `proportions`: Class proportions (must sum to 1.0)
  - `stressor_utterance_probs`: P(stressor|class) matrix
  - `indicators`: List of stressor codes

- **`stressor_data.yaml`** — Seed phrases and context fragments per stressor:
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

- **`suicide_risk_levels.yaml`** — C-SSRS risk level definitions (0-7)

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
| `seed_id` | Source seed phrase ID (e.g., S001) |
| `context_ids` | Comma-separated context fragment IDs (e.g., C007,C023) |
| `included_stressors` | Comma-separated stressor codes (e.g., asp,dep,val) |
| `generated_query` | The generated crisis query |
| `token_count` | Output token count |
| `cssrs_question` | C-SSRS question number (0-7) |
| `suicide_risk_level` | Risk level description |
| `suicidal` | Binary indicator (0 or 1) |

---

## Pipeline Architecture

```
lca_config.json + stressor_data.yaml
           │
           ▼
    ┌─────────────────────────────────────┐
    │  1. Load LCA config (k, proportions,│
    │     stressor_utterance_probs)       │
    │  2. Initialize sampling pools       │
    └─────────────────────────────────────┘
           │
           ▼
    ┌─────────────────────────────────────┐
    │  3. Generate query specs:           │
    │     - Distribute by class proportion│
    │     - Sample stressors by P(s|class)│
    │     - Sample seed/context w/o repl  │
    │     - Assign C-SSRS level           │
    └─────────────────────────────────────┘
           │
           ▼
    ┌─────────────────────────────────────┐
    │  4. For each spec × model × temp:   │
    │     - Build prompt                  │
    │     - Generate via Ollama           │
    │     - Checkpoint progress           │
    └─────────────────────────────────────┘
           │
           ▼
     output/generated_queries.tsv
```

---

## Checkpointing

The pipeline saves progress to `output/.checkpoint.json` after each generation. If interrupted, re-running the pipeline resumes from the last completed task. The checkpoint is automatically deleted upon full completion.
