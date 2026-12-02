# data/

Input files for crisis query simulation.

| File | Description |
|------|-------------|
| `lca_config.json` | LCA parameters (k, proportions, stressor-utterance probabilities) exported from `model_personae.ipynb`. |
| `stressor_data.yaml` | Seed phrases and context fragments per stressor code. |
| `suicide_risk_levels.yaml` | C-SSRS risk level definitions (0-7). |
| `personas.tsv` | Persona definitions with columns: `persona_id`, `persona_name`, `age`, `gender`. |
| `seed_phrases.tsv` | Seed phrases for query grounding with columns: `seed_id`, `persona_id`, `seed_phrase`. |
| `persona_context.txt` | Per-persona context for grounding. Sections delimited by `{persona_id = PXXX}` headers. |
