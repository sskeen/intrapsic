# ------------------------------------------------------ #
#
#   config.py
#
#   Pipeline configuration for crisis query simulation.
#   Configures LLM parameters, generation settings,
#   and file paths.
#
#   Simone J. Skeen x Claude Code (12-03-2026)
#
# ------------------------------------------------------ #

import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).parent

# Pipeline settings
PIPELINE_CONFIG = {
    'num_queries': 1000,            # DEFAULT queries to generate (distributed by class proportion)
    'random_seed': 56,              # Random seed for reproducibility
}

# Sparse stressors: seed phrases only, no context fragments
SPARSE_STRESSORS = ['aut', 'adhd', 'bpd', 'ptsd']

# Temperature values for semantic diversity (shared across all models)
TEMPERATURES = [0.7, 1.0]

# Top-p (nucleus sampling) values
TOP_P = [0.85, 0.95]

# Ollama model configurations
OLLAMA_MODELS = [
    {
        'name': 'qwen3:30b',
        'model': 'qwen3:30b',
        'think': True,
    },
    {
        'name': 'gemma4:31b',
        'model': 'gemma4:31b',
        'think': True,
    },
]

# Shared Ollama settings
OLLAMA_BASE_CONFIG = {
    'base_url': os.getenv('OLLAMA_HOST', 'http://localhost:11434'),
    'num_predict': 4000,
    'seed': PIPELINE_CONFIG['random_seed'],
}

# File paths
DATA_DIR = BASE_DIR / 'data'
OUTPUT_DIR = BASE_DIR / 'output'

INPUT_FILES = {
    'lca_config': DATA_DIR / 'lca_config.json',
    'stressor_data': DATA_DIR / 'stressor_utterances.yaml',
    'pssv_data': DATA_DIR / 'passive_si_utterances.yaml',
    'suicide_risk_levels': DATA_DIR / 'cssrs_severity_ratings.yaml',
}

OUTPUT_FILES = {
    'generated_queries': OUTPUT_DIR / 'generated_queries.tsv',
    'classified_queries': OUTPUT_DIR / 'generated_queries_classified.tsv',
    'checkpoint': OUTPUT_DIR / '.checkpoint.json',
}
