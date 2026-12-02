#!/usr/bin/env python3
"""
simulate_dialogues.py

CLI script for generating personas, seed phrases, and contexts from LCA parameters.
Reads lca_config.json (produced by model_personae.ipynb) and generates simulation inputs.

Usage:
    python simulate/simulate_dialogues.py [--dry-run] [--seed N]

Output files:
    - personas.tsv
    - seed_phrases.tsv
    - persona_context.txt
    - Updates lca_config.json with query_distribution_example
"""

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml

# Import shared configuration
from config import (
    DATA_DIR,
    INPUT_FILES,
    PIPELINE_CONFIG,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

DEFAULT_SEED = PIPELINE_CONFIG['random_seed']
N_SEEDS_PER_PERSONA = 5
TOTAL_QUERIES_EXAMPLE = 1000


# =============================================================================
# STRESSOR DATA LOADING
# =============================================================================


def load_stressor_data(filepath: Path) -> dict:
    """
    Load stressor data (seed phrases and context fragments) from YAML.

    Parameters
    ----------
    filepath : Path
        Path to stressor_data.yaml

    Returns
    -------
    dict
        {stressor_code: {'name': str, 'seed_phrases': list, 'context_fragments': list}}

    Raises
    ------
    FileNotFoundError
        If stressor_data.yaml does not exist
    ValueError
        If required fields are missing
    """
    if not filepath.exists():
        raise FileNotFoundError(
            f"Stressor data not found: {filepath}\n"
            f"Create this file with seed phrases and context fragments per stressor."
        )

    with open(filepath, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    # Validate structure (seed_phrases required, context_fragments optional)
    for code, entry in data.items():
        if 'seed_phrases' not in entry:
            raise ValueError(f"Stressor '{code}' missing 'seed_phrases'")
        # Ensure context_fragments exists (empty list if not provided)
        if 'context_fragments' not in entry:
            entry['context_fragments'] = []

    return data


def build_context_fragments(stressor_data: dict) -> dict:
    """
    Extract context fragments from stressor data into format expected by generation.

    Parameters
    ----------
    stressor_data : dict
        Loaded stressor data from YAML

    Returns
    -------
    dict
        {stressor_code: [{'id': str, 'text': str}, ...]}
    """
    return {code: entry['context_fragments'] for code, entry in stressor_data.items()}

# Placeholder demographics - REPLACE WITH REAL VALUES
PLACEHOLDER_NAMES = [
    "Lorem I.", "Ipsum D.", "Dolor S.", "Amet C.",
    "Consect A.", "Adipisc E.", "Elit S.", "Eiusmod T."
]
PLACEHOLDER_AGES = ["25", "32", "19", "45", "28", "37", "22", "41"]
PLACEHOLDER_GENDERS = ["Unknown"] * 8


# =============================================================================
# DATA STRUCTURES
# =============================================================================

class LCAConfig(NamedTuple):
    """Configuration container for LCA-derived persona generation."""
    k: int
    proportions: np.ndarray
    stressor_probs: np.ndarray  # P(stressor utterance | class)
    indicators: list


@dataclass
class Persona:
    """Data structure for a single LCA-derived persona."""
    persona_id: str
    persona_name: str
    age: str
    gender: str
    class_index: int
    class_proportion: float
    stressor_probs: dict  # {stressor_name: P(utterance | class)}


@dataclass
class PersonaContext:
    """Context generated for a persona, with probabilistically included indicators."""
    persona_id: str
    context_text: str
    included_indicators: list


@dataclass
class SeedPhrase:
    """Data structure for a seed phrase."""
    seed_id: str
    persona_id: str
    seed_phrase: str


# =============================================================================
# LCA CONFIG LOADING (FROM JSON ONLY - NO MANUAL ENTRY)
# =============================================================================

def load_lca_config(filepath: Path) -> LCAConfig:
    """
    Load and validate LCA configuration from JSON file.

    This is the ONLY way to get LCA parameters into this script.
    Manual entry is not permitted.

    Parameters
    ----------
    filepath : Path
        Path to lca_config.json

    Returns
    -------
    LCAConfig
        Validated configuration object

    Raises
    ------
    FileNotFoundError
        If lca_config.json does not exist
    ValueError
        If required fields are missing or malformed
    """
    if not filepath.exists():
        raise FileNotFoundError(
            f"LCA config not found: {filepath}\n"
            f"Run model_personae.ipynb first to generate this file."
        )

    with open(filepath, 'r', encoding='utf-8') as f:
        config = json.load(f)

    # Validate required fields
    required = ['k', 'proportions', 'stressor_utterance_probs', 'indicators']
    missing = [f for f in required if f not in config]
    if missing:
        raise ValueError(f"LCA config missing required fields: {missing}")

    k = config['k']
    proportions = np.array(config['proportions'])
    stressor_probs = np.array(config['stressor_utterance_probs'])
    indicators = config['indicators']

    # Validate dimensions
    if len(proportions) != k:
        raise ValueError(f"proportions length ({len(proportions)}) != k ({k})")
    if stressor_probs.shape[0] != k:
        raise ValueError(f"stressor_utterance_probs rows ({stressor_probs.shape[0]}) != k ({k})")
    if stressor_probs.shape[1] != len(indicators):
        raise ValueError(
            f"stressor_utterance_probs cols ({stressor_probs.shape[1]}) != "
            f"indicators length ({len(indicators)})"
        )

    # Validate proportions sum to ~1
    if not np.isclose(proportions.sum(), 1.0, atol=0.01):
        raise ValueError(f"proportions must sum to 1.0, got {proportions.sum():.4f}")

    return LCAConfig(k=k, proportions=proportions, stressor_probs=stressor_probs, indicators=indicators)


# =============================================================================
# GENERATION FUNCTIONS
# =============================================================================

def generate_personas_from_lca(lca_config: LCAConfig) -> list:
    """Generate K personas from LCA configuration."""
    personas = []
    for class_idx in range(lca_config.k):
        stressor_probs = {
            ind: float(lca_config.stressor_probs[class_idx, i])
            for i, ind in enumerate(lca_config.indicators)
        }

        persona = Persona(
            persona_id=f"P{class_idx:03d}",
            persona_name=PLACEHOLDER_NAMES[class_idx % len(PLACEHOLDER_NAMES)],
            age=PLACEHOLDER_AGES[class_idx % len(PLACEHOLDER_AGES)],
            gender=PLACEHOLDER_GENDERS[class_idx % len(PLACEHOLDER_GENDERS)],
            class_index=class_idx,
            class_proportion=float(lca_config.proportions[class_idx]),
            stressor_probs=stressor_probs,
        )
        personas.append(persona)

    return personas


def generate_persona_context(
    persona: Persona,
    context_fragments: dict,
    rng: random.Random,
) -> PersonaContext:
    """Generate persona context by probabilistically including stressor fragments."""
    included = []
    fragments = []

    for indicator, prob in persona.stressor_probs.items():
        if indicator not in context_fragments:
            continue  # Skip indicators without fragments
        if not context_fragments[indicator]:
            continue  # Skip indicators with empty fragment lists
        if rng.random() < prob:
            included.append(indicator)
            fragment_obj = rng.choice(context_fragments[indicator])
            fragments.append(fragment_obj['text'])

    if fragments:
        context_text = " ".join(fragments)
    else:
        context_text = "No specific context indicators activated for this persona."

    return PersonaContext(
        persona_id=persona.persona_id,
        context_text=context_text,
        included_indicators=included,
    )


def generate_static_contexts(
    personas: list,
    context_fragments: dict,
    random_seed: int,
) -> dict:
    """Generate one static context per persona for export."""
    rng = random.Random(random_seed)
    contexts = {}

    for persona in personas:
        ctx = generate_persona_context(persona, context_fragments, rng)
        contexts[persona.persona_id] = ctx

    return contexts


def generate_seed_phrases(
    personas: list,
    stressor_data: dict,
    n_seeds: int = 5,
    rng: random.Random = None,
) -> list:
    """
    Generate seed phrases for all personas based on their stressor profiles.

    For each persona, probabilistically selects stressors based on their
    stressor-utterance probabilities, then samples seed phrases from those stressors.

    Parameters
    ----------
    personas : list
        List of Persona objects
    stressor_data : dict
        Loaded stressor data from YAML
    n_seeds : int
        Number of seed phrases per persona
    rng : random.Random
        Random number generator for reproducibility

    Returns
    -------
    list
        List of SeedPhrase objects
    """
    if rng is None:
        rng = random.Random()

    seeds = []
    seed_counter = 0

    for persona in personas:
        # Build weighted list of stressors based on persona's probabilities
        active_stressors = []
        for stressor, prob in persona.stressor_probs.items():
            if stressor in stressor_data and rng.random() < prob:
                active_stressors.append(stressor)

        # Fallback: if no stressors activated, use those with highest probability
        if not active_stressors:
            sorted_stressors = sorted(
                persona.stressor_probs.items(),
                key=lambda x: x[1],
                reverse=True
            )
            for stressor, _ in sorted_stressors[:3]:
                if stressor in stressor_data:
                    active_stressors.append(stressor)
                    break

        # Generate n_seeds by sampling from active stressors
        for _ in range(n_seeds):
            if active_stressors:
                stressor = rng.choice(active_stressors)
                phrase_pool = stressor_data[stressor]['seed_phrases']
                phrase_obj = rng.choice(phrase_pool)
            else:
                # Ultimate fallback: pick from any available stressor
                any_stressor = rng.choice(list(stressor_data.keys()))
                phrase_obj = rng.choice(stressor_data[any_stressor]['seed_phrases'])

            seed = SeedPhrase(
                seed_id=phrase_obj['id'],
                persona_id=persona.persona_id,
                seed_phrase=phrase_obj['text'],
            )
            seeds.append(seed)
            seed_counter += 1

    return seeds


def calculate_query_distribution(personas: list, total_queries: int) -> dict:
    """Calculate number of queries per persona based on class proportions."""
    distribution = {}
    remaining = total_queries

    for i, persona in enumerate(personas):
        if i == len(personas) - 1:
            count = remaining
        else:
            count = round(persona.class_proportion * total_queries)
        distribution[persona.persona_id] = count
        remaining -= count

    return distribution


# =============================================================================
# EXPORT FUNCTIONS
# =============================================================================

def export_personas_tsv(personas: list, filepath: Path) -> None:
    """Export personas to TSV file."""
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(['persona_id', 'persona_name', 'age', 'gender'])
        for p in personas:
            writer.writerow([p.persona_id, p.persona_name, p.age, p.gender])
    print(f"  Exported {len(personas)} personas to {filepath.name}")


def export_seed_phrases_tsv(seeds: list, filepath: Path) -> None:
    """Export seed phrases to TSV file."""
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(['seed_id', 'persona_id', 'seed_phrase'])
        for s in seeds:
            writer.writerow([s.seed_id, s.persona_id, s.seed_phrase])
    print(f"  Exported {len(seeds)} seed phrases to {filepath.name}")


def export_persona_context_txt(contexts: dict, filepath: Path) -> None:
    """Export persona contexts to single text file with headers."""
    with open(filepath, 'w', encoding='utf-8') as f:
        for pid in sorted(contexts.keys()):
            ctx = contexts[pid]
            f.write(f"# Additional socio-cultural context for {{persona_id = {pid}}}:\n\n")
            f.write(ctx.context_text)
            f.write("\n\n")
            f.write("You may include additional details for realism but _must not_ "
                    "depart from the above-mentioned context.\n")
            f.write("\n")
    print(f"  Exported {len(contexts)} contexts to {filepath.name}")


def update_lca_config_json(
    lca_config_path: Path,
    query_distribution: dict,
) -> None:
    """Update lca_config.json with query distribution example."""
    with open(lca_config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    config['query_distribution_example'] = query_distribution

    with open(lca_config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)
    print(f"  Updated {lca_config_path.name} with query_distribution_example")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Generate personas, seed phrases, and contexts from LCA config.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python simulate/simulate_dialogues.py --dry-run
  python simulate/simulate_dialogues.py --seed 42
        """
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate inputs and show what would be generated without writing files'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=DEFAULT_SEED,
        help=f'Random seed for context generation (default: {DEFAULT_SEED})'
    )

    args = parser.parse_args()

    # Use paths from shared config
    lca_config_path = INPUT_FILES['lca_config']
    output_dir = DATA_DIR

    print("=" * 60)
    print("SIMULATE DIALOGUES")
    print("=" * 60)
    print(f"\nUsing config from: config.py")
    print(f"  Random seed: {args.seed}")
    print(f"  Data directory: {DATA_DIR}")

    # Load LCA config
    print(f"\nLoading LCA config from: {lca_config_path}")
    try:
        lca_config = load_lca_config(lca_config_path)
    except (FileNotFoundError, ValueError) as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"  k: {lca_config.k}")
    print(f"  proportions: {[f'{p:.4f}' for p in lca_config.proportions]}")
    print(f"  indicators: {lca_config.indicators}")

    # Load stressor data
    stressor_data_path = INPUT_FILES['stressor_data']
    print(f"\nLoading stressor data from: {stressor_data_path}")
    try:
        stressor_data = load_stressor_data(stressor_data_path)
    except (FileNotFoundError, ValueError) as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)

    # Report stressor counts
    for code, entry in stressor_data.items():
        n_seeds = len(entry['seed_phrases'])
        n_frags = len(entry['context_fragments'])
        first_seed_text = entry['seed_phrases'][0]['text'] if entry['seed_phrases'] else ""
        placeholder = " (placeholder)" if first_seed_text.startswith("PLACEHOLDER") else ""
        print(f"  {code}: {n_seeds} seed phrases, {n_frags} context fragments{placeholder}")

    context_fragments = build_context_fragments(stressor_data)

    # Generate data
    print(f"\nGenerating personas...")
    personas = generate_personas_from_lca(lca_config)
    print(f"  Generated {len(personas)} personas")

    # Initialize RNG for reproducibility
    rng = random.Random(args.seed)

    print(f"\nGenerating seed phrases ({N_SEEDS_PER_PERSONA} per persona)...")
    seed_phrases = generate_seed_phrases(
        personas, stressor_data, n_seeds=N_SEEDS_PER_PERSONA, rng=rng
    )
    print(f"  Generated {len(seed_phrases)} seed phrases")

    print(f"\nGenerating contexts (seed={args.seed})...")
    contexts = generate_static_contexts(personas, context_fragments, args.seed)
    print(f"  Generated {len(contexts)} contexts")

    # Calculate query distribution
    query_dist = calculate_query_distribution(personas, TOTAL_QUERIES_EXAMPLE)

    # Summary
    print("\n" + "-" * 60)
    print("SUMMARY")
    print("-" * 60)
    for persona in personas:
        ctx = contexts[persona.persona_id]
        queries = query_dist[persona.persona_id]
        print(f"\n{persona.persona_id} ({persona.persona_name})")
        print(f"  Class proportion: {persona.class_proportion:.2%}")
        print(f"  Example queries: {queries} / {TOTAL_QUERIES_EXAMPLE}")
        print(f"  Included indicators: {ctx.included_indicators}")

    if args.dry_run:
        print("\n" + "=" * 60)
        print("DRY RUN - No files written")
        print("=" * 60)
        print(f"\nWould write to: {output_dir}")
        print(f"  - {INPUT_FILES['personas'].name}")
        print(f"  - {INPUT_FILES['seed_phrases'].name}")
        print(f"  - {INPUT_FILES['persona_context'].name}")
        print(f"  - {INPUT_FILES['lca_config'].name} (update)")
        return

    # Export
    print("\n" + "=" * 60)
    print("EXPORTING")
    print("=" * 60)

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")

    export_personas_tsv(personas, INPUT_FILES['personas'])
    export_seed_phrases_tsv(seed_phrases, INPUT_FILES['seed_phrases'])
    export_persona_context_txt(contexts, INPUT_FILES['persona_context'])
    update_lca_config_json(lca_config_path, query_dist)

    print("\n" + "=" * 60)
    print("EXPORT COMPLETE")
    print("=" * 60)
    print(f"\nFiles written to: {output_dir}")
    print("\nNext steps:")
    print("  1. Review exported files")
    print("  2. Add remaining stressor data to stressor_data.yaml")
    print("  3. Run: python simulate/simulate.py --dry-run")


if __name__ == '__main__':
    main()
