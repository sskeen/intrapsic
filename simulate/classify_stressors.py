# ------------------------------------------------------ #
#
#   classify_stressors.py
#
#   Batch classifier for stressor detection in generated
#   queries. Reads generated_queries.tsv and outputs a
#   new TSV with dummy-coded stressor columns.
#
#   Usage:
#       python classify_stressors.py
#       python classify_stressors.py --input path/to/queries.tsv
#       python classify_stressors.py --dry-run
#
#   Simone J. Skeen x Claude Code (12-08-2026)
#
# ------------------------------------------------------ #

from dotenv import load_dotenv
load_dotenv()

import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from ollama import Client as OllamaClient
from tqdm import tqdm

from config import OUTPUT_FILES, OLLAMA_BASE_CONFIG
from stressor_definitions import STRESSOR_DEFINITIONS, INDICATOR_ORDER


# ------------------------------------------------------ #
#   Configuration
# ------------------------------------------------------ #

CLASSIFIER_CONFIG = {
    'model': 'glm-4.7-flash:latest',
    'temperature': 0.0,  # Deterministic for classification
    'num_predict': 500,  # Short response expected
}


# ------------------------------------------------------ #
#   Prompt Construction
# ------------------------------------------------------ #

def build_classification_prompt(query_text: str) -> str:
    """
    Build N-shot classification prompt for all stressors.

    Returns a prompt that asks the model to classify presence/absence
    of each stressor in a single response.
    """
    # Build stressor definitions section with few-shot examples
    stressor_sections = []
    for code in INDICATOR_ORDER:
        defn = STRESSOR_DEFINITIONS[code]

        # Format positive examples
        pos_examples = '\n'.join([f'    - "{ex}" -> 1' for ex in defn['positive_examples']])
        neg_examples = '\n'.join([f'    - "{ex}" -> 0' for ex in defn['negative_examples']])

        section = f"""
**{code.upper()}** ({defn['name']}):
  Definition: {defn['definition']}
  Examples:
{pos_examples}
{neg_examples}"""
        stressor_sections.append(section)

    stressor_text = '\n'.join(stressor_sections)

    prompt = f"""# Task
Classify whether each stressor is expressed in the following mental health query.
Output 1 if the stressor IS expressed, 0 if NOT expressed.

# Stressor Definitions and Examples
{stressor_text}

# Query to Classify
"{query_text}"

# Instructions
- Classify ONLY based on what is explicitly or clearly expressed in the query
- Do not infer stressors that are not expressed
- Output ONLY a JSON object with stressor codes as keys and 0 or 1 as values
- Example output format: {{"asp": 0, "dep": 1, "val": 0, "tgd": 0, "prg": 0, "age": 0, "dbty": 1, "sui": 1, "aut": 0, "adhd": 0, "bpd": 0, "ptsd": 0}}

# Classification Output (JSON only, no explanation):"""

    return prompt


def parse_classification_response(response_text: str) -> dict:
    """
    Parse classifier response into stressor labels.

    Returns dict mapping stressor codes to 0/1 labels.
    Falls back to all zeros if parsing fails.
    """
    # Try to extract JSON from response
    text = response_text.strip()

    # Handle potential markdown code blocks
    if '```' in text:
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
        if match:
            text = match.group(1)

    # Find JSON object in response
    match = re.search(r'\{[^{}]*\}', text)
    if match:
        try:
            parsed = json.loads(match.group())
            # Validate and normalize
            result = {}
            for code in INDICATOR_ORDER:
                val = parsed.get(code, 0)
                # Coerce to binary
                result[code] = 1 if val in [1, '1', True, 'true', 'True'] else 0
            return result
        except json.JSONDecodeError:
            pass

    # Fallback: all zeros
    return {code: 0 for code in INDICATOR_ORDER}


# ------------------------------------------------------ #
#   Classification
# ------------------------------------------------------ #

def classify_query(client: OllamaClient, query_text: str, debug: bool = False) -> tuple[dict, str]:
    """
    Classify a single query for all stressors.

    Returns tuple of (labels dict, raw response text).
    """
    prompt = build_classification_prompt(query_text)

    response = client.generate(
        model=CLASSIFIER_CONFIG['model'],
        prompt=prompt,
        options={
            'temperature': CLASSIFIER_CONFIG['temperature'],
            'num_predict': CLASSIFIER_CONFIG['num_predict'],
        },
        think=False,  # Disable thinking mode for direct JSON output
    )

    response_text = response.response or ''

    if debug:
        print(f"\n[DEBUG] Raw response:\n{response_text[:500]}")

    return parse_classification_response(response_text), response_text


# ------------------------------------------------------ #
#   Batch Processing
# ------------------------------------------------------ #

def load_queries(filepath: Path) -> list[dict]:
    """Load queries from TSV file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        return list(reader)


def save_classified_queries(filepath: Path, rows: list[dict], fieldnames: list[str]):
    """Save classified queries to TSV file."""
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def run_classifier(
    input_path: Path = None,
    output_path: Path = None,
    dry_run: bool = False,
    debug: bool = False,
):
    """
    Run batch classification on generated queries.

    Parameters
    ----------
    input_path : Path, optional
        Path to input TSV (default: OUTPUT_FILES['generated_queries'])
    output_path : Path, optional
        Path to output TSV (default: input with '_classified' suffix)
    dry_run : bool
        If True, show sample prompts without making LLM calls
    """
    if input_path is None:
        input_path = OUTPUT_FILES['generated_queries']

    if output_path is None:
        output_path = OUTPUT_FILES['classified_queries']

    print(f"Loading queries from: {input_path}")
    rows = load_queries(input_path)
    print(f"  Loaded {len(rows)} queries")

    if not rows:
        print("No queries to classify. Exiting.")
        return

    # Determine output fieldnames (original + stressor columns)
    original_fields = list(rows[0].keys())
    output_fields = original_fields + INDICATOR_ORDER

    print(f"\nClassifier model: {CLASSIFIER_CONFIG['model']}")
    print(f"Stressors to classify: {INDICATOR_ORDER}")
    print(f"Output path: {output_path}")

    if dry_run:
        print("\n[DRY RUN] Sample classification prompt:")
        print("-" * 60)
        sample_query = rows[0].get('generated_query', 'Sample query text')
        print(build_classification_prompt(sample_query))
        print("-" * 60)
        print("\n[DRY RUN] No LLM calls made.")
        return

    # Initialize Ollama client
    client = OllamaClient(host=OLLAMA_BASE_CONFIG['base_url'])

    # Classify each query
    classified_rows = []
    debug_count = 0
    max_debug = 3  # Show first 3 responses in debug mode

    for row in tqdm(rows, desc="Classifying queries", dynamic_ncols=True):
        query_text = row.get('generated_query', '')

        if not query_text:
            # Empty query - set all stressors to 0
            labels = {code: 0 for code in INDICATOR_ORDER}
        else:
            try:
                show_debug = debug and debug_count < max_debug
                if show_debug:
                    tqdm.write(f"\n[DEBUG] Query {row.get('query_index', '?')}: {query_text[:100]}...")
                labels, raw_response = classify_query(client, query_text, debug=show_debug)
                if show_debug:
                    tqdm.write(f"[DEBUG] Parsed labels: {labels}")
                    debug_count += 1
            except Exception as e:
                tqdm.write(f"Error classifying query {row.get('query_index', '?')}: {e}")
                labels = {code: 0 for code in INDICATOR_ORDER}

        # Merge original row with stressor labels
        classified_row = {**row, **labels}
        classified_rows.append(classified_row)

    # Save results
    print(f"\nSaving classified queries to: {output_path}")
    save_classified_queries(output_path, classified_rows, output_fields)

    # Summary statistics
    print("\n" + "=" * 60)
    print("CLASSIFICATION SUMMARY")
    print("=" * 60)

    stressor_counts = {code: 0 for code in INDICATOR_ORDER}
    for row in classified_rows:
        for code in INDICATOR_ORDER:
            stressor_counts[code] += int(row.get(code, 0))

    print(f"\nStressor detection counts (n={len(classified_rows)}):")
    for code in INDICATOR_ORDER:
        count = stressor_counts[code]
        pct = 100 * count / len(classified_rows)
        print(f"  {code}: {count} ({pct:.1f}%)")

    print(f"\nOutput saved to: {output_path}")


# ------------------------------------------------------ #
#   CLI Entry Point
# ------------------------------------------------------ #

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Batch classify stressors in generated queries'
    )
    parser.add_argument(
        '--input',
        type=Path,
        default=None,
        help='Input TSV file (default: output/generated_queries.tsv)',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=None,
        help='Output TSV file (default: input with _classified suffix)',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show sample prompt without making LLM calls',
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Show raw model responses for first 3 queries',
    )

    args = parser.parse_args()
    run_classifier(
        input_path=args.input,
        output_path=args.output,
        dry_run=args.dry_run,
        debug=args.debug,
    )
