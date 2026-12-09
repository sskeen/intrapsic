# ------------------------------------------------------ #
#
#   simulate.py
#
#   Main orchestration script for crisis query simulation.
#   Generates queries using Ollama LLM backends with
#   checkpointing and progress tracking.
#
#   Simone J. Skeen x Claude Code (12-03-2026)
#
# ------------------------------------------------------ #

from dotenv import load_dotenv
load_dotenv()

import argparse
import csv
import json
import random
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml
from tqdm import tqdm  # type: ignore

from config import (
    PIPELINE_CONFIG,
    INPUT_FILES,
    OUTPUT_FILES,
    TEMPERATURES,
    TOP_P,
    OLLAMA_MODELS,
    OLLAMA_BASE_CONFIG,
    SPARSE_STRESSORS,
)
from generation_prompt import build_prompt
from llm_clients import get_ollama_response


# ------------------------------------------------------ #
#   Data Structures
# ------------------------------------------------------ #
#
# This section defines the core data containers used throughout the pipeline.
# We use Python's @dataclass decorator and NamedTuple to create lightweight,
# self-documenting structures that bundle related data together. Think of these
# as "blueprints" that specify what information each object should hold.
#
# WHY DATACLASSES?
# A @dataclass automatically generates boilerplate code (like __init__ and __repr__)
# so we can focus on defining *what* data we need rather than *how* to store it.
# This makes the code more readable and less error-prone.


class LCAConfig(NamedTuple):
    """
    Configuration container for LCA-derived persona generation.

    HOW IT WORKS:
    This immutable container holds the fitted LCA model parameters exported from
    model_personae.ipynb. The pipeline uses these parameters to probabilistically
    assign latent class memberships and sample stressors for each generated query.

    FIELDS:
    - k: Number of latent classes identified by the LCA model
    - proportions: Class prevalences (must sum to 1.0); determines how many
      queries are generated per class
    - stressor_probs: K x J matrix of P(stressor=1 | class) probabilities;
      used to probabilistically "activate" each stressor for a given class
    - indicators: List of stressor codes (e.g., ['asp', 'dep', 'val', ...])
    """
    k: int
    proportions: np.ndarray
    stressor_probs: np.ndarray  # P(stressor utterance | class)
    indicators: list


@dataclass
class SamplingPool:
    """
    Pool for sampling without replacement.

    HOW IT WORKS:
    When generating queries, we want variety - not the same seed phrase repeated.
    This class maintains a pool of items (seed phrases or context fragments) and
    removes each item after it's sampled. When all items have been used, the pool
    automatically refills so generation can continue indefinitely.

    WHY THIS MATTERS:
    Without replacement sampling ensures diverse output. If we have 20 seed phrases
    and generate 100 queries, each phrase appears roughly 5 times - but never twice
    in a row (until the pool resets).

    FIELDS:
    - items: The complete set of items available for sampling
    - available: Items remaining in the current sampling round
    """
    items: list = field(default_factory=list)
    available: list = field(default_factory=list)

    def __post_init__(self):
        self.available = list(self.items)

    def sample(self, rng: random.Random) -> dict:
        """Sample one item, resetting pool if exhausted."""
        if not self.available:
            self.available = list(self.items)
        item = rng.choice(self.available)
        self.available.remove(item)
        return item

    def __len__(self):
        return len(self.items)


@dataclass
class QuerySpec:
    """
    Specification for a single query to generate.

    HOW IT WORKS:
    Before any LLM calls are made, we pre-compute a "spec" for each query that
    bundles together everything needed: which stressors are active, what seed
    phrase to use, the C-SSRS risk level, and which model/temperature to use.
    This separation of planning from execution enables dry-runs and checkpointing.

    WHY THIS MATTERS:
    By defining all query parameters upfront, we can validate the distribution,
    shuffle the generation order for variety, and resume interrupted runs without
    regenerating specs. The spec acts as a reproducible "recipe" for each query.

    FIELDS:
    - query_index: Unique identifier (0 to num_queries-1)
    - class_index: Assigned latent class (0 to k-1)
    - included_stressors: List of stressor codes active for this query
    - seed_phrase: First-person disclosure text to ground the query
    - context_fragments: Second-person situational fragments for persona context
    - pssv_phrase: Passive suicidal ideation phrase (for C-SSRS 1-3 only)
    - cssrs_question: Suicide risk severity level (0-7)
    - suicide_risk_level: Human-readable C-SSRS description
    - model_config: Ollama model settings for this query
    - temperature: Sampling temperature for semantic diversity
    - top_p: Nucleus sampling parameter
    """
    query_index: int
    class_index: int
    included_stressors: list
    seed_phrase: dict           # {"id": "S001", "text": "..."}
    context_fragments: list     # [{"id": "C001", "text": "..."}, ...]
    pssv_phrase: dict | None    # {"id": "P001", "text": "..."} for cssrs 1-3, else None
    cssrs_question: int
    suicide_risk_level: str
    model_config: dict          # Randomly assigned from OLLAMA_MODELS
    temperature: float          # Randomly assigned from TEMPERATURES
    top_p: float                # Randomly assigned from TOP_P


# ------------------------------------------------------ #
#   Data Loading
# ------------------------------------------------------ #
#
# This section handles loading and validating all input files required by the
# pipeline. Each loader function reads from a specific file format (JSON or YAML)
# and performs validation to catch configuration errors early, before generation.
#
# INPUT FILES:
# - lca_config.json: LCA model parameters (exported from model_personae.ipynb)
# - stressor_utterances.yaml: Seed phrases and context fragments per stressor
# - passive_si_utterances.yaml: Passive suicidal ideation phrases (C-SSRS 1-3)
# - cssrs_severity_ratings.yaml: C-SSRS risk level definitions (0-7)


def load_lca_config(filepath: Path) -> LCAConfig:
    """
    Load and validate LCA configuration from JSON file.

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


def load_suicide_risk_levels(filepath: Path) -> list[dict]:
    """
    Load suicide risk levels from YAML file.

    Returns
    -------
    list[dict]
        List of dicts with 'cssrs_question' (int) and 'suicide_risk_level' (str)
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    levels = []
    for entry in data['levels']:
        levels.append({
            'cssrs_question': entry['cssrs_question'],
            'suicide_risk_level': entry['description'],
        })
    return levels


def load_pssv_data(filepath: Path) -> list[dict]:
    """
    Load passive suicidal ideation phrases from YAML file.

    Returns
    -------
    list[dict]
        List of dicts with 'id' and 'text' keys
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    return data['phrases']


# ------------------------------------------------------ #
#   Sampling Pool Initialization
# ------------------------------------------------------ #
#
# This section creates SamplingPool objects for each stressor's seed phrases
# and context fragments. By wrapping the raw YAML data in pools, we enable
# without-replacement sampling that ensures diverse output across queries.
#
# HOW IT WORKS:
# For each stressor (e.g., 'dep', 'asp'), we create two pools: one for seed
# phrases (first-person disclosures) and one for context fragments (second-
# person situational text). During generation, items are drawn from these
# pools and removed until exhausted, then automatically refilled.


def initialize_sampling_pools(stressor_data: dict) -> dict:
    """
    Initialize sampling pools for each stressor's seed phrases and context fragments.

    Parameters
    ----------
    stressor_data : dict
        Loaded stressor data from YAML

    Returns
    -------
    dict
        {stressor_code: {'seeds': SamplingPool, 'contexts': SamplingPool}}
    """
    pools = {}
    for code, entry in stressor_data.items():
        pools[code] = {
            'seeds': SamplingPool(items=list(entry['seed_phrases'])),
            'contexts': SamplingPool(items=list(entry['context_fragments'])),
        }
    return pools


# ------------------------------------------------------ #
#   Query Spec Generation
# ------------------------------------------------------ #
#
# This section implements the core sampling logic that translates LCA parameters
# into concrete query specifications. It is the probabilistic heart of the
# simulation pipeline.
#
# HOW IT WORKS:
# 1. Distribute queries across latent classes according to LCA proportions
# 2. For each query, probabilistically sample stressors using P(stressor|class)
# 3. Sample seed phrases and context fragments from activated stressors
# 4. Assign C-SSRS risk level based on 'sui' indicator (sui=1 -> levels 4-7)
# 5. Randomly assign model, temperature, and top_p for semantic diversity
#
# WHY THIS MATTERS:
# The LCA model identified latent subpopulations with distinct stressor profiles.
# By sampling stressors according to these profiles, we generate queries that
# reflect realistic co-occurrence patterns observed in the training data.


def generate_query_specs(
    lca_config: LCAConfig,
    stressor_data: dict,
    sampling_pools: dict,
    pssv_pool: SamplingPool,
    risk_levels: list[dict],
    models: list[dict],
    temperatures: list[float],
    top_p_values: list[float],
    num_queries: int,
    rng: random.Random,
) -> list[QuerySpec]:
    """
    Generate query specifications based on LCA class proportions.

    For each query:
    1. Assign to class based on proportions
    2. Sample stressors using P(stressor|class)
    3. Sample seed phrase and context fragments without replacement
    4. If cssrs 1-3 (passive ideation), sample PSSV phrase
    5. Randomly assign model, temperature, and top_p

    Parameters
    ----------
    lca_config : LCAConfig
        LCA parameters (k, proportions, stressor_probs, indicators)
    stressor_data : dict
        Loaded stressor data with seed phrases and context fragments
    sampling_pools : dict
        Initialized sampling pools for each stressor
    pssv_pool : SamplingPool
        Pool of passive suicidal ideation phrases
    risk_levels : list[dict]
        C-SSRS risk level definitions
    models : list[dict]
        Available Ollama model configurations
    temperatures : list[float]
        Available temperature values
    top_p_values : list[float]
        Available top_p values
    num_queries : int
        Total number of queries to generate
    rng : random.Random
        Random number generator

    Returns
    -------
    list[QuerySpec]
        List of query specifications
    """
    # Calculate queries per class based on proportions
    queries_per_class = []
    remaining = num_queries
    for i, prop in enumerate(lca_config.proportions):
        if i == len(lca_config.proportions) - 1:
            count = remaining
        else:
            count = round(prop * num_queries)
        queries_per_class.append(count)
        remaining -= count

    specs = []
    query_index = 0

    for class_idx, n_class_queries in enumerate(queries_per_class):
        # Get stressor probabilities for this class
        class_stressor_probs = {
            ind: lca_config.stressor_probs[class_idx, i]
            for i, ind in enumerate(lca_config.indicators)
        }

        for _ in range(n_class_queries):
            # Sample stressors based on class probabilities
            included_stressors = []
            sui_active = False
            for stressor, prob in class_stressor_probs.items():
                if rng.random() < prob:
                    if stressor == 'sui':
                        sui_active = True
                    elif stressor in stressor_data:
                        included_stressors.append(stressor)

            # Sample content from included stressors (excludes 'sui')
            seed_phrase, context_fragments = sample_stressor_content(
                included_stressors=included_stressors,
                stressor_data=stressor_data,
                sampling_pools=sampling_pools,
                rng=rng,
            )

            # C-SSRS level assignment based on 'sui' indicator
            # sui=1: active suicidal ideation (cssrs 4-7)
            # sui=0: no active suicidal ideation (cssrs 0-3)
            if sui_active:
                valid_levels = [r for r in risk_levels if r['cssrs_question'] >= 4]
                included_stressors.append('sui')  # Add for output tracking
            else:
                valid_levels = [r for r in risk_levels if r['cssrs_question'] <= 3]
            risk_level = rng.choice(valid_levels)

            # Sample PSSV phrase for passive ideation (cssrs 1-3)
            cssrs_q = risk_level['cssrs_question']
            if 1 <= cssrs_q <= 3:
                pssv_phrase = pssv_pool.sample(rng)
            else:
                pssv_phrase = None

            # Randomly assign model, temperature, and top_p
            model_config = rng.choice(models)
            temperature = rng.choice(temperatures)
            top_p = rng.choice(top_p_values)

            spec = QuerySpec(
                query_index=query_index,
                class_index=class_idx,
                included_stressors=included_stressors,
                seed_phrase=seed_phrase,
                context_fragments=context_fragments,
                pssv_phrase=pssv_phrase,
                cssrs_question=risk_level['cssrs_question'],
                suicide_risk_level=risk_level['suicide_risk_level'],
                model_config=model_config,
                temperature=temperature,
                top_p=top_p,
            )
            specs.append(spec)
            query_index += 1

    return specs


def sample_stressor_content(
    included_stressors: list,
    stressor_data: dict,
    sampling_pools: dict,
    rng: random.Random,
) -> tuple[dict, list[dict]]:
    """
    Sample seed phrase and context fragments from included stressors.

    Samples without replacement from pools, resetting when exhausted.

    Parameters
    ----------
    included_stressors : list
        List of stressor codes to sample from
    stressor_data : dict
        Full stressor data for fallback
    sampling_pools : dict
        Current sampling pools
    rng : random.Random
        Random number generator

    Returns
    -------
    tuple[dict, list[dict]]
        (seed_phrase, context_fragments) where seed_phrase is {'id': ..., 'text': ...}
        and context_fragments is list of same structure
    """
    # TODO: Refine handling when no stressors sampled
    # Current: use fallback to pick from any available stressor
    # Consider: always sample at least one stressor, or use generic distress

    if not included_stressors:
        # Fallback: pick from any available stressor
        any_stressor = rng.choice(list(stressor_data.keys()))
        seed_phrase = sampling_pools[any_stressor]['seeds'].sample(rng)
        return seed_phrase, []

    # Pick primary stressor for seed phrase
    primary_stressor = rng.choice(included_stressors)
    seed_phrase = sampling_pools[primary_stressor]['seeds'].sample(rng)

    # Sample context fragments from non-sparse stressors
    context_fragments = []
    for stressor in included_stressors:
        if stressor in SPARSE_STRESSORS:
            continue  # Skip sparse stressors (no context fragments)
        if len(sampling_pools[stressor]['contexts']) > 0:
            fragment = sampling_pools[stressor]['contexts'].sample(rng)
            context_fragments.append(fragment)

    return seed_phrase, context_fragments


# ------------------------------------------------------ #
#   Checkpointing
# ------------------------------------------------------ #
#
# This section provides fault-tolerant execution by tracking which queries have
# been successfully generated. If the pipeline is interrupted (crash, timeout,
# Ctrl+C), it can resume from where it left off rather than starting over.
#
# HOW IT WORKS:
# After each successful generation, the query_index is added to a checkpoint
# file (.checkpoint.json). On startup, the pipeline loads this file and skips
# any queries already marked complete. When all queries finish, the checkpoint
# file is automatically deleted.
#
# WHY THIS MATTERS:
# LLM generation is slow and expensive. For large batches (1000+ queries),
# checkpointing prevents losing hours of work to a network hiccup or timeout.


def load_checkpoint(filepath: Path) -> set:
    """Load completed generation keys from checkpoint file."""
    if not filepath.exists():
        return set()

    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
        return set(data.get('completed', []))


def save_checkpoint(filepath: Path, completed: set):
    """Save completed generation keys to checkpoint file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump({'completed': list(completed)}, f)


def make_generation_key(query_index: int) -> str:
    """Create a unique key for a generation task."""
    return str(query_index)


# ------------------------------------------------------ #
#   Output Writing
# ------------------------------------------------------ #
#
# This section handles writing generated queries to the output TSV file. Results
# are appended incrementally (one row per query) rather than batched, ensuring
# that completed work is preserved even if the pipeline crashes mid-run.
#
# OUTPUT FORMAT:
# Tab-separated values (TSV) with columns for metadata (timestamp, model, params),
# input tracking (seed_id, context_ids, included_stressors), and output (the
# generated query text, token count, C-SSRS level). This format enables easy
# downstream analysis in pandas or spreadsheet software.
#
# SORTING:
# Queries are generated in shuffled order for variety, but the final output is
# sorted by query_index for intuitive inspection.


def init_output_file(filepath: Path):
    """Initialize output TSV with headers if it doesn't exist."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    if not filepath.exists():
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f, delimiter='\t')
            writer.writerow([
                'timestamp',
                'query_index',
                'class_index',
                'model_sim',
                'temperature',
                'top_p',
                'seed_id',
                'pssv_id',
                'context_ids',
                'included_stressors',
                'generated_query',
                'n_tokens',
                'n_words',
                'cssrs_question',
                'suicide_risk_level',
                'suicidal',
            ])


def append_result(filepath: Path, result: dict):
    """Append a generation result to the output TSV."""
    with open(filepath, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow([
            result['timestamp'],
            result['query_index'],
            result['class_index'],
            result['model_sim'],
            result['temperature'],
            result['top_p'],
            result['seed_id'],
            result['pssv_id'],
            result['context_ids'],
            result['included_stressors'],
            result['generated_query'],
            result['n_tokens'],
            result['n_words'],
            result['cssrs_question'],
            result['suicide_risk_level'],
            result['suicidal'],
        ])


def sort_output_file(filepath: Path):
    """
    Sort output TSV by query_index.
    Reads the file, sorts rows, and rewrites in place.
    """
    with open(filepath, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        rows = list(reader)
        fieldnames = reader.fieldnames

    if not rows:
        return

    rows.sort(key=lambda r: int(r['query_index']))

    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter='\t', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


# ------------------------------------------------------ #
#   Main Pipeline
# ------------------------------------------------------ #
#
# This section orchestrates the complete query generation workflow. It ties
# together all the components defined above: loading data, initializing pools,
# generating specs, and executing LLM calls with checkpointing.
#
# EXECUTION FLOW:
# 1. Load all input files and validate configuration
# 2. Initialize sampling pools for stressor content
# 3. Generate query specifications (the "plan" for what to generate)
# 4. Load checkpoint to identify already-completed queries
# 5. Shuffle specs and iterate, calling the LLM for each incomplete query
# 6. Save results incrementally with checkpointing
# 7. Sort final output and clean up checkpoint file
#
# DRY-RUN MODE:
# With --dry-run, the pipeline validates all inputs and shows the planned
# distribution without making any LLM calls. Useful for verifying configuration
# before committing to a long generation run.


def run_pipeline(dry_run: bool = False, num_queries: int = None):
    """
    Execute the crisis query generation pipeline.

    Loads directly from lca_config.json and stressor_data.yaml, using
    LCA class proportions to distribute queries and weighted random
    sampling for stressor inclusion.

    Parameters
    ----------
    dry_run : bool
        If True, validate inputs and show distribution without making LLM calls
    num_queries : int
        Override number of queries (default: from PIPELINE_CONFIG)
    """
    if num_queries is None:
        num_queries = PIPELINE_CONFIG['num_queries']

    random_seed = PIPELINE_CONFIG['random_seed']
    rng = random.Random(random_seed)

    print("Loading input data...")
    lca_config = load_lca_config(INPUT_FILES['lca_config'])
    stressor_data = load_stressor_data(INPUT_FILES['stressor_data'])
    pssv_data = load_pssv_data(INPUT_FILES['pssv_data'])
    risk_levels = load_suicide_risk_levels(INPUT_FILES['suicide_risk_levels'])

    print(f"  LCA classes: {lca_config.k}")
    print(f"  Proportions: {[f'{p:.2%}' for p in lca_config.proportions]}")
    print(f"  Indicators: {lca_config.indicators}")
    print(f"  Stressors loaded: {list(stressor_data.keys())}")
    print(f"  PSSV phrases: {len(pssv_data)}")
    print(f"  Risk levels: {len(risk_levels)}")

    # Validate stressor coverage (excluding 'sui' which is handled specially)
    missing_stressors = set(lca_config.indicators) - set(stressor_data.keys()) - {'sui'}
    if missing_stressors:
        print(f"\n  WARNING: Indicators in LCA config not in stressor_data: {missing_stressors}")
        print("    These will be skipped during sampling.")

    # Initialize sampling pools
    print("\nInitializing sampling pools...")
    sampling_pools = initialize_sampling_pools(stressor_data)
    pssv_pool = SamplingPool(items=pssv_data)
    for code, pools in sampling_pools.items():
        n_seeds = len(pools['seeds'])
        n_contexts = len(pools['contexts'])
        sparse_flag = " (sparse)" if code in SPARSE_STRESSORS else ""
        print(f"  {code}: {n_seeds} seeds, {n_contexts} contexts{sparse_flag}")
    print(f"  pssv: {len(pssv_pool)} phrases (for cssrs 1-3)")

    # Generate query specifications
    print(f"\nGenerating {num_queries} query specifications...")
    query_specs = generate_query_specs(
        lca_config=lca_config,
        stressor_data=stressor_data,
        sampling_pools=sampling_pools,
        pssv_pool=pssv_pool,
        risk_levels=risk_levels,
        models=OLLAMA_MODELS,
        temperatures=TEMPERATURES,
        top_p_values=TOP_P,
        num_queries=num_queries,
        rng=rng,
    )

    # Report class distribution
    class_counts = {}
    for spec in query_specs:
        class_counts[spec.class_index] = class_counts.get(spec.class_index, 0) + 1
    print("  Class distribution:")
    for class_idx in sorted(class_counts.keys()):
        count = class_counts[class_idx]
        pct = count / num_queries * 100
        print(f"    Class {class_idx}: {count} ({pct:.1f}%)")

    # Report stressor coverage
    stressor_counts = {}
    for spec in query_specs:
        for stressor in spec.included_stressors:
            stressor_counts[stressor] = stressor_counts.get(stressor, 0) + 1
    print("  Stressor inclusion counts:")
    for stressor in sorted(stressor_counts.keys()):
        print(f"    {stressor}: {stressor_counts[stressor]}")

    # Total tasks = num_queries (each query has randomly assigned model/temp/top_p)
    total_tasks = num_queries
    print(f"\n  Total queries to generate: {total_tasks}")
    print(f"  Models (random per query): {[m['name'] for m in OLLAMA_MODELS]}")
    print(f"  Temperatures (random per query): {TEMPERATURES}")
    print(f"  Top-p values (random per query): {TOP_P}")

    if dry_run:
        print("\n[DRY RUN] Validation complete. No LLM calls made.")
        # Show sample specs
        print("\nSample query specifications:")
        for spec in query_specs[:5]:
            pssv_id = spec.pssv_phrase['id'] if spec.pssv_phrase else "none"
            print(f"  Query {spec.query_index}: class={spec.class_index}, "
                  f"model={spec.model_config['name']}, temp={spec.temperature}, top_p={spec.top_p}, "
                  f"cssrs={spec.cssrs_question}, pssv={pssv_id}")
        return

    # Load checkpoint
    checkpoint_path = OUTPUT_FILES['checkpoint']
    completed = load_checkpoint(checkpoint_path)
    print(f"\nCheckpoint: {len(completed)} tasks already completed")

    # Initialize output file
    output_path = OUTPUT_FILES['generated_queries']
    init_output_file(output_path)

    # Shuffle query specs for varied generation order
    rng.shuffle(query_specs)

    # Run generation
    skipped = 0

    for spec in tqdm(query_specs, desc="Generating queries", dynamic_ncols=True, leave=True):
        key = make_generation_key(spec.query_index)

        if key in completed:
            skipped += 1
            continue

        # Build persona context from sampled fragments
        if spec.context_fragments:
            persona_context = " ".join([f['text'] for f in spec.context_fragments])
        else:
            # TODO: MILD STRESS FALLBACK
            # When no context fragments, generate query with general life stress
            persona_context = "No specific context indicators activated for this query."

        # Get PSSV phrase text if present
        pssv_text = spec.pssv_phrase['text'] if spec.pssv_phrase else None

        prompt = build_prompt(
            seed_phrase=spec.seed_phrase['text'],
            persona_context=persona_context,
            included_stressors=spec.included_stressors,
            cssrs_question=spec.cssrs_question,
            suicide_risk_level=spec.suicide_risk_level,
            pssv_phrase=pssv_text,
        )

        # Generate with assigned model, temperature, and top_p
        try:
            config_override = {
                **OLLAMA_BASE_CONFIG,
                **spec.model_config,
                'temperature': spec.temperature,
                'top_p': spec.top_p,
            }
            response = get_ollama_response(prompt, config_override)

            # cssrs_question 0 = no suicidal ideation
            suicidal = 0 if spec.cssrs_question == 0 else 1

            # Format IDs for output
            context_ids = ",".join([f['id'] for f in spec.context_fragments]) if spec.context_fragments else ""
            stressor_str = ",".join(spec.included_stressors) if spec.included_stressors else ""
            pssv_id = spec.pssv_phrase['id'] if spec.pssv_phrase else ""

            # Count words in generated query
            generated_text = response['text']
            n_words = len(generated_text.split())

            result = {
                'timestamp': datetime.now().isoformat(),
                'query_index': spec.query_index,
                'class_index': spec.class_index,
                'model_sim': response['model'],
                'temperature': spec.temperature,
                'top_p': spec.top_p,
                'seed_id': spec.seed_phrase['id'],
                'pssv_id': pssv_id,
                'context_ids': context_ids,
                'included_stressors': stressor_str,
                'generated_query': generated_text,
                'n_tokens': response['token_count'],
                'n_words': n_words,
                'cssrs_question': spec.cssrs_question,
                'suicide_risk_level': spec.suicide_risk_level,
                'suicidal': suicidal,
            }

            append_result(output_path, result)
            completed.add(key)
            save_checkpoint(checkpoint_path, completed)

        except Exception as e:
            tqdm.write(f"Error generating {key}: {e}")
            continue

    # Sort output for intuitive inspection
    print("\nSorting output by query_index...")
    sort_output_file(output_path)

    # Summary
    print(f"\nGeneration complete!")
    print(f"  Tasks completed: {len(completed)}")
    print(f"  Tasks skipped (from checkpoint): {skipped}")
    print(f"  Output: {output_path}")

    # Clean up checkpoint on full completion
    if len(completed) == total_tasks:
        checkpoint_path.unlink(missing_ok=True)
        print("  Checkpoint cleaned up (all tasks complete)")


# ------------------------------------------------------ #
#   CLI Entry Point
# ------------------------------------------------------ #
#
# This section defines the command-line interface for running the pipeline.
# It parses arguments and calls run_pipeline() with the appropriate settings.
#
# USAGE:
#   python simulate.py              # Generate default number of queries
#   python simulate.py --dry-run    # Validate without LLM calls
#   python simulate.py --num-queries 50  # Generate specific number


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Crisis query simulation pipeline'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate inputs and show distribution without making LLM calls',
    )
    parser.add_argument(
        '--num-queries',
        type=int,
        default=None,
        help=f'Number of queries to generate (default: {PIPELINE_CONFIG["num_queries"]})',
    )
    args = parser.parse_args()
    run_pipeline(dry_run=args.dry_run, num_queries=args.num_queries)
