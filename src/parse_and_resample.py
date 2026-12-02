#!/usr/bin/env python3
"""
parse_and_resample.py

CLI script for parsing and resampling gold label annotated data.
Filters to 1:1:1 agreement across annotators (ss, sd, gpt), preserves text
and annotation rationales, randomly samples n=50 if N >= 50.

Usage:
    python src/parse_and_resample.py [--dry-run] [--sample-size N] [--seed N]

Output files:
    - d_cycle999_combined.parquet (combined raw data)
    - {label}_agreed.xlsx for each label (filtered + sampled)
"""

import argparse
import sys
from pathlib import Path

import pandas as pd


# =============================================================================
# CONFIGURATION
# =============================================================================

DEFAULT_RAW_DIR = Path(__file__).parent.parent / 'readymade' / 'raw'
DEFAULT_OUTPUT_DIR = Path(__file__).parent.parent / 'readymade' / 'processed'
DEFAULT_SAMPLE_SIZE = 50
DEFAULT_SEED = 56

# Labels to process
LABELS = ["asp", "dep", "val", "prg", "tgd", "age", "race", "dbty"]

# Input files
INPUT_FILES = [
    "d_cycle999_prp_sd_ss_gpt_agreed_01.xlsx",
    "d_cycle999_prp_sd_ss_gpt_agreed_02.xlsx",
]


# =============================================================================
# CORE FUNCTIONS
# =============================================================================

def load_and_combine(raw_dir: Path, input_files: list) -> pd.DataFrame:
    """
    Load and combine Excel files from raw directory.

    Parameters
    ----------
    raw_dir : Path
        Directory containing input Excel files
    input_files : list
        List of Excel filenames to load

    Returns
    -------
    pd.DataFrame
        Combined DataFrame

    Raises
    ------
    FileNotFoundError
        If any input file is missing
    """
    dfs = []
    for filename in input_files:
        filepath = raw_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Input file not found: {filepath}")
        df = pd.read_excel(filepath)
        dfs.append(df)
        print(f"  Loaded {filename}: {len(df):,} rows")

    combined = pd.concat(dfs, ignore_index=True)
    return combined


def filter_and_sample_label(
    df: pd.DataFrame,
    label: str,
    sample_size: int,
    random_seed: int,
) -> tuple[pd.DataFrame | None, int]:
    """
    Filter to agreed rows and sample for a single label.

    Parameters
    ----------
    df : pd.DataFrame
        Combined dataset
    label : str
        Label to process (e.g., 'asp', 'dep')
    sample_size : int
        Maximum sample size
    random_seed : int
        Random seed for sampling

    Returns
    -------
    tuple[pd.DataFrame | None, int]
        (sampled DataFrame or None if skipped, total agreed count)
    """
    col_ss = f"{label}_ss"
    col_sd = f"{label}_sd"
    col_gpt = f"{label}_gpt"
    col_rtnl = f"{label}_rtnl_gpt"

    # Check columns exist
    required_cols = [col_ss, col_sd, col_gpt, col_rtnl]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        return None, 0

    # Filter: all three annotators agree (ss, sd, gpt all = 1)
    mask = (df[col_ss] == 1) & (df[col_sd] == 1) & (df[col_gpt] == 1)
    df_filtered = df.loc[mask, ["p_id_ss", "text", col_rtnl]].copy()
    df_filtered.rename(columns={"p_id_ss": "id"}, inplace=True)

    n_total = len(df_filtered)

    # Sample if >= sample_size, otherwise keep all
    if n_total >= sample_size:
        df_sampled = df_filtered.sample(n=sample_size, random_state=random_seed)
    else:
        df_sampled = df_filtered

    return df_sampled, n_total


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Parse and resample gold label annotated data.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/parse_and_resample.py --dry-run
  python src/parse_and_resample.py --sample-size 100
  python src/parse_and_resample.py --seed 42
        """
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show what would be done without writing files'
    )
    parser.add_argument(
        '--sample-size',
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help=f'Maximum sample size per label (default: {DEFAULT_SAMPLE_SIZE})'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=DEFAULT_SEED,
        help=f'Random seed for sampling (default: {DEFAULT_SEED})'
    )
    parser.add_argument(
        '--raw-dir',
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f'Input directory (default: {DEFAULT_RAW_DIR})'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f'Output directory (default: {DEFAULT_OUTPUT_DIR})'
    )

    args = parser.parse_args()

    print("=" * 60)
    print("PARSE AND RESAMPLE")
    print("=" * 60)
    print(f"\nRaw directory: {args.raw_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Sample size: {args.sample_size}")
    print(f"Random seed: {args.seed}")

    # Load and combine
    print("\n" + "-" * 60)
    print("LOADING DATA")
    print("-" * 60)

    try:
        df = load_and_combine(args.raw_dir, INPUT_FILES)
    except FileNotFoundError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"\nCombined dataset: {len(df):,} rows, {len(df.columns)} columns")

    # Process each label
    print("\n" + "-" * 60)
    print("FILTERING AND SAMPLING")
    print("-" * 60)

    results = {}
    for label in LABELS:
        df_sampled, n_total = filter_and_sample_label(
            df, label, args.sample_size, args.seed
        )

        if df_sampled is None:
            print(f"  [{label}] Skipping - missing columns")
            continue

        results[label] = {
            'df': df_sampled,
            'n_total': n_total,
            'n_sampled': len(df_sampled),
        }
        print(f"  [{label}] {n_total:,} agreed -> {len(df_sampled)} sampled")

    # Summary
    print("\n" + "-" * 60)
    print("SUMMARY")
    print("-" * 60)
    print(f"\nLabels processed: {len(results)}")
    print(f"Total agreed instances: {sum(r['n_total'] for r in results.values()):,}")
    print(f"Total sampled instances: {sum(r['n_sampled'] for r in results.values())}")

    if args.dry_run:
        print("\n" + "=" * 60)
        print("DRY RUN - No files written")
        print("=" * 60)
        print(f"\nWould write to: {args.output_dir}")
        print("  - d_cycle999_combined.parquet")
        for label in results:
            print(f"  - {label}_agreed.xlsx")
        return

    # Export
    print("\n" + "=" * 60)
    print("EXPORTING")
    print("=" * 60)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Export combined parquet
    parquet_path = args.output_dir / "d_cycle999_combined.parquet"
    df.to_parquet(parquet_path, index=False)
    print(f"  Saved combined data: {parquet_path.name}")

    # Export sampled Excel files
    for label, result in results.items():
        output_path = args.output_dir / f"{label}_agreed.xlsx"
        result['df'].to_excel(output_path, index=False)
        print(f"  Saved {label}: {output_path.name} ({result['n_sampled']} rows)")

    print("\n" + "=" * 60)
    print("EXPORT COMPLETE")
    print("=" * 60)
    print(f"\nFiles written to: {args.output_dir}")


if __name__ == '__main__':
    main()
