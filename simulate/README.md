# simulate/

Crisis query simulation pipeline for chatbot safety evaluation.

| File | Description |
|------|-------------|
| `config.py` | Pipeline configuration: Ollama LLM parameters, token limits, and file paths. |
| `generation_prompt.py` | Master prompt template for query generation. Combines persona, context, and seed phrase into formatted prompts. |
| `llm_clients.py` | Ollama client wrapper with fresh instance per call. |
| `simulate.py` | Main orchestration script. Handles data loading, validation, checkpointing, progress tracking, and output generation. |
| `simulate_dialogues.py` | Generates personas, seed phrases, and contexts from LCA parameters. |
| `data/` | Input files: LCA config, stressor data, personas, seed phrases, and persona context. |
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
   pip install ollama pyyaml tqdm python-dotenv
   ```

---

## Usage

### Generate simulation inputs from LCA config
```bash
python simulate/simulate_dialogues.py --dry-run   # Validate
python simulate/simulate_dialogues.py             # Generate
```

### Dry run (validate inputs)
```bash
python simulate/simulate.py --dry-run
```
Validates input file schemas and checks persona-context mappings without making any LLM calls.

### Run generation
```bash
python simulate/simulate.py
```

---

## Configuration

Edit `config.py` to adjust:

| Parameter | Location | Description |
|-----------|----------|-------------|
| `num_queries` | `PIPELINE_CONFIG` | Queries per persona/seed/model combination |
| `random_seed` | `PIPELINE_CONFIG` | Seed for reproducibility (default: 56) |
| `TEMPERATURES` | module-level | Temperature values for semantic diversity |
| `OLLAMA_MODELS` | module-level | List of Ollama model configurations |
| `think` | `OLLAMA_MODELS` | Enable model thinking mode |

---

## Input files

Place in `data/`:

- **`lca_config.json`** — LCA parameters exported from `model_personae.ipynb`
- **`stressor_data.yaml`** — Seed phrases and context fragments per stressor
- **`suicide_risk_levels.yaml`** — C-SSRS risk level definitions
- **`personas.tsv`** — One row per persona with columns: `persona_id`, `persona_name`, `age`, `gender`
- **`seed_phrases.tsv`** — Seed phrases with columns: `seed_id`, `persona_id`, `seed_phrase`
- **`persona_context.txt`** — Per-persona context blocks delimited by headers:
  ```
  # Additional socio-cultural context for {persona_id = P001}:
  ...context for P001...

  # Additional socio-cultural context for {persona_id = P002}:
  ...context for P002...
  ```

---

## Output

Results are written to `output/generated_queries.tsv` with columns:

| Column | Description |
|--------|-------------|
| `timestamp` | ISO timestamp of generation |
| `persona_id` | Source persona |
| `model_sim` | Model used (e.g., qwen3:30b) |
| `temperature` | Sampling temperature |
| `seed_id` | Source seed phrase ID |
| `generated_query` | The generated crisis query |
| `token_count` | Output token count |
| `cssrs_question` | C-SSRS question number |
| `suicide_risk_level` | Risk level description |
| `suicidal` | Binary indicator (0 or 1) |

---

## Checkpointing

The pipeline saves progress to `output/.checkpoint.json` after each generation. If interrupted, re-running the pipeline resumes from the last completed task. The checkpoint is automatically deleted upon full completion.
