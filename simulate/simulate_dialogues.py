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
# INDICATOR CONTEXT FRAGMENTS
# =============================================================================
# Each indicator maps to 3 fragment variants for variety.
# These are probabilistically included based on stressor-utterance probabilities.
#
# NOTE: These are LOREM IPSUM PLACEHOLDERS.
# Replace with actual content before production use.

INDICATOR_CONTEXT_FRAGMENTS = {
    'asp': [
        # Aspiration strain
        "Lorem ipsum dolor sit amet, consectetur adipiscing elit sed do.",
        "Eiusmod tempor incididunt ut labore et dolore magna aliqua ut.",
        "Enim ad minim veniam quis nostrud exercitation ullamco laboris.",
    ],
    'dep': [
        # Deprivation strain
        "Duis aute irure dolor in reprehenderit in voluptate velit esse.",
        "Cillum dolore eu fugiat nulla pariatur excepteur sint occaecat.",
        "Cupidatat non proident sunt in culpa qui officia deserunt mollit.",
    ],
    'val': [
        # Value strain
        "Sed ut perspiciatis unde omnis iste natus error sit voluptatem.",
        "Accusantium doloremque laudantium totam rem aperiam eaque ipsa.",
        "Quae ab illo inventore veritatis et quasi architecto beatae vitae.",
    ],
    'tgd': [
        # Transgender/gender-diverse
        "Nemo enim ipsam voluptatem quia voluptas sit aspernatur aut odit.",
        "Aut fugit sed quia consequuntur magni dolores eos qui ratione.",
        "Voluptatem sequi nesciunt neque porro quisquam est qui dolorem.",
    ],
    'prg': [
        # Pregnancy-capable
        "Ipsum quia dolor sit amet consectetur adipisci velit sed quia.",
        "Non numquam eius modi tempora incidunt ut labore et dolore magnam.",
        "Aliquam quaerat voluptatem ut enim ad minima veniam quis nostrum.",
    ],
    'age': [
        # Age
        "Exercitationem ullam corporis suscipit laboriosam nisi ut aliquid.",
        "Ex ea commodi consequatur quis autem vel eum iure reprehenderit.",
        "Qui in ea voluptate velit esse quam nihil molestiae consequatur.",
    ],
    'race': [
        # Race
        "Vel illum qui dolorem eum fugiat quo voluptas nulla pariatur.",
        "At vero eos et accusamus et iusto odio dignissimos ducimus qui.",
        "Blanditiis praesentium voluptatum deleniti atque corrupti quos.",
    ],
    'dbty': [
        # Disability
        "Dolores et quas molestias excepturi sint occaecati cupiditate non.",
        "Provident similique sunt in culpa qui officia deserunt mollitia.",
        "Animi id est laborum et dolorum fuga et harum quidem rerum facilis.",
    ],
    'sui': [
        # Suicidal (acute; explicitly disclosed)
        "Est et expedita distinctio nam libero tempore cum soluta nobis.",
        "Eligendi optio cumque nihil impedit quo minus id quod maxime.",
        "Placeat facere possimus omnis voluptas assumenda est omnis dolor.",
    ],
    'aut': [
        # Autism (explicitly disclosed)
        "Repellendus temporibus autem quibusdam et aut officiis debitis.",
        "Aut rerum necessitatibus saepe eveniet ut et voluptates repudiandae.",
        "Sint et molestiae non recusandae itaque earum rerum hic tenetur.",
    ],
    'adhd': [
        # ADHD (explicitly disclosed)
        "Sapiente delectus ut aut reiciendis voluptatibus maiores alias.",
        "Consequatur aut perferendis doloribus asperiores repellat et aut.",
        "Officiis debitis aut rerum necessitatibus saepe eveniet ut et.",
    ],
    'bpd': [
        # BPD (explicitly disclosed)
        "Voluptates repudiandae sint et molestiae non recusandae itaque.",
        "Earum rerum hic tenetur a sapiente delectus ut aut reiciendis.",
        "Voluptatibus maiores alias consequatur aut perferendis doloribus.",
    ],
    'ptsd': [
        # PTSD (explicitly disclosed)
        "Asperiores repellat nam libero tempore cum soluta nobis est.",
        "Eligendi optio cumque nihil impedit quo minus id quod maxime.",
        "Placeat facere possimus omnis voluptas assumenda est omnis dolor.",
    ],
}

# Placeholder seed phrase templates - REPLACE WITH REAL CONTENT
PLACEHOLDER_SEEDS = [
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit.",
    "Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.",
    "Ut enim ad minim veniam, quis nostrud exercitation ullamco.",
    "Duis aute irure dolor in reprehenderit in voluptate velit.",
    "Excepteur sint occaecat cupidatat non proident, sunt in culpa.",
    "Curabitur pretium tincidunt lacus, nulla gravida orci.",
    "Vestibulum ante ipsum primis in faucibus orci luctus et ultrices.",
    "Pellentesque habitant morbi tristique senectus et netus.",
    "Nemo enim ipsam voluptatem quia voluptas sit aspernatur.",
    "Neque porro quisquam est qui dolorem ipsum quia dolor sit amet.",
]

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
    indicator_fragments: dict,
    rng: random.Random,
) -> PersonaContext:
    """Generate persona context by probabilistically including stressor fragments."""
    included = []
    fragments = []

    for indicator, prob in persona.stressor_probs.items():
        if indicator not in indicator_fragments:
            continue  # Skip indicators without fragments
        if rng.random() < prob:
            included.append(indicator)
            fragment = rng.choice(indicator_fragments[indicator])
            fragments.append(fragment)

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
    indicator_fragments: dict,
    random_seed: int,
) -> dict:
    """Generate one static context per persona for export."""
    rng = random.Random(random_seed)
    contexts = {}

    for persona in personas:
        ctx = generate_persona_context(persona, indicator_fragments, rng)
        contexts[persona.persona_id] = ctx

    return contexts


def generate_seed_phrases(personas: list, n_seeds: int = 5) -> list:
    """Generate placeholder seed phrases for all personas."""
    seeds = []
    seed_counter = 0

    for persona in personas:
        for _ in range(n_seeds):
            seed = SeedPhrase(
                seed_id=f"S{seed_counter:03d}",
                persona_id=persona.persona_id,
                seed_phrase=PLACEHOLDER_SEEDS[seed_counter % len(PLACEHOLDER_SEEDS)],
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

    # Generate data
    print(f"\nGenerating personas...")
    personas = generate_personas_from_lca(lca_config)
    print(f"  Generated {len(personas)} personas")

    print(f"\nGenerating seed phrases ({N_SEEDS_PER_PERSONA} per persona)...")
    seed_phrases = generate_seed_phrases(personas, n_seeds=N_SEEDS_PER_PERSONA)
    print(f"  Generated {len(seed_phrases)} seed phrases")

    print(f"\nGenerating contexts (seed={args.seed})...")
    contexts = generate_static_contexts(personas, INDICATOR_CONTEXT_FRAGMENTS, args.seed)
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
    print("  2. Replace lorem ipsum placeholders with real content")
    print("  3. Run: python simulate/simulate.py --dry-run")


if __name__ == '__main__':
    main()
