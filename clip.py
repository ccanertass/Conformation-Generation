#!/usr/bin/env python3
"""
Clip SMILES molecules based on conformational complexity.
Uses multi-metric analysis based on killed vs successful molecule comparison.
Splits molecules into hardest p% and remaining (100-p)% using proven predictors.
"""

import argparse
import sys
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors


# THRESHOLDS DISCOVERED FROM ANALYSIS (compare.py results - 1393 molecules dataset)
# Molecules exceeding these are likely to timeout
# Based on killed avg vs successful avg from latest run
THRESHOLDS = {
    'smiles_length': 145.25,      # #1 predictor: Killed=174.11, Success=78.14
    'aliphatic_rings': 5.38,      # #2 predictor: Killed=6.42, Success=2.31
    'heavy_atoms': 53.46,         # #3 predictor: Killed=60.49, Success=32.40
    'spiro_atoms': 0.83,          # #4 predictor: Killed=1.05, Success=0.16
    'mol_weight': 757.06,         # #5 predictor: Killed=851.79, Success=455.04
}


def calculate_complexity_score(smiles):
    """
    Calculate complexity score based on proven timeout predictors.
    Returns (score, metrics_dict) or (None, None) if invalid.
    
    Score is based on how many thresholds the molecule exceeds.
    Higher score = more likely to timeout.
    
    Uses latest analysis results from 1393 molecule dataset.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, None
        
        # Calculate all key metrics
        smiles_length = len(smiles)
        heavy_atoms = mol.GetNumHeavyAtoms()
        mol_weight = Descriptors.MolWt(mol)
        aliphatic_rings = Lipinski.NumAliphaticRings(mol)
        spiro_atoms = rdMolDescriptors.CalcNumSpiroAtoms(mol)
        
        metrics = {
            'smiles_length': smiles_length,
            'aliphatic_rings': aliphatic_rings,
            'heavy_atoms': heavy_atoms,
            'spiro_atoms': spiro_atoms,
            'mol_weight': mol_weight,
        }
        
        # Calculate composite score: count how many thresholds exceeded
        # Also weight by how much they exceed the threshold
        score = 0
        for key, threshold in THRESHOLDS.items():
            if metrics[key] > threshold:
                # Weight by how much it exceeds threshold
                excess = (metrics[key] - threshold) / threshold if threshold > 0 else metrics[key]
                score += 1 + excess  # Base 1 point + extra for severity
        
        return score, metrics
        
    except Exception as e:
        print(f"Error processing SMILES '{smiles}': {e}", file=sys.stderr)
        return None, None


def clip_molecules(input_file, hardest_percentage, output_prefix=None):
    """
    Split molecules based on multi-metric complexity score.
    Uses thresholds discovered from killed vs successful molecule analysis.
    
    Args:
        input_file: Path to input file with SMILES (one per line)
        hardest_percentage: Percentage (0-100) for hardest molecules
        output_prefix: Prefix for output files (default: input filename without extension)
    """
    # Read input file
    input_path = Path(input_file)
    if not input_path.exists():
        print(f"Error: Input file '{input_file}' not found", file=sys.stderr)
        sys.exit(1)
    
    print(f"Reading SMILES from {input_file}...")
    with open(input_path, 'r') as f:
        smiles_list = [line.strip() for line in f if line.strip()]
    
    print(f"Processing {len(smiles_list)} molecules...")
    print(f"Using multi-metric complexity scoring (based on 1393 mol dataset):")
    print(f"  - SMILES length > {THRESHOLDS['smiles_length']:.2f}")
    print(f"  - Aliphatic rings > {THRESHOLDS['aliphatic_rings']:.2f}")
    print(f"  - Heavy atoms > {THRESHOLDS['heavy_atoms']:.2f}")
    print(f"  - Spiro atoms > {THRESHOLDS['spiro_atoms']:.2f}")
    print(f"  - Molecular weight > {THRESHOLDS['mol_weight']:.2f}")
    
    # Calculate complexity score for each molecule
    molecules = []
    skipped = 0
    for idx, smiles in enumerate(smiles_list):
        score, metrics = calculate_complexity_score(smiles)
        if score is not None and metrics is not None:
            molecules.append((smiles, score, metrics))
        else:
            skipped += 1
            print(f"Warning: Skipped invalid SMILES at line {idx+1}", file=sys.stderr)
    
    if skipped > 0:
        print(f"Skipped {skipped} invalid SMILES")
    
    if not molecules:
        print("Error: No valid molecules found", file=sys.stderr)
        sys.exit(1)
    
    # Sort by complexity score (descending - highest score = hardest first)
    molecules.sort(key=lambda x: x[1], reverse=True)
    
    # Calculate split point
    split_idx = int(len(molecules) * hardest_percentage / 100)
    if split_idx == 0 and hardest_percentage > 0:
        split_idx = 1  # At least 1 molecule if percentage > 0
    
    hardest = molecules[:split_idx]
    remaining = molecules[split_idx:]
    
    # Determine output file names
    if output_prefix is None:
        output_prefix = input_path.stem
    
    hardest_file = f"{output_prefix}_hardest{hardest_percentage}pct.txt"
    remaining_file = f"{output_prefix}_remaining{100-hardest_percentage}pct.txt"
    
    # Write output files
    print(f"\nWriting {len(hardest)} hardest molecules to {hardest_file}")
    with open(hardest_file, 'w') as f:
        for smiles, score, metrics in hardest:
            f.write(f"{smiles}\n")
    
    print(f"Writing {len(remaining)} remaining molecules to {remaining_file}")
    with open(remaining_file, 'w') as f:
        for smiles, score, metrics in remaining:
            f.write(f"{smiles}\n")
    
    # Print statistics
    print("\n" + "="*80)
    print("STATISTICS")
    print("="*80)
    print(f"Total molecules processed: {len(molecules)}")
    print(f"Hardest {hardest_percentage}%: {len(hardest)} molecules")
    print(f"Remaining {100-hardest_percentage}%: {len(remaining)} molecules")
    
    if hardest:
        hardest_scores = [score for _, score, _ in hardest]
        print(f"\nHardest group complexity scores:")
        print(f"  Min: {min(hardest_scores):.2f}")
        print(f"  Max: {max(hardest_scores):.2f}")
        print(f"  Avg: {sum(hardest_scores)/len(hardest_scores):.2f}")
        
        # Show average metrics for hardest group
        avg_metrics = {}
        for key in THRESHOLDS.keys():
            avg_metrics[key] = sum(m[key] for _, _, m in hardest) / len(hardest)
        
        print(f"\nHardest group average metrics:")
        print(f"  SMILES length: {avg_metrics['smiles_length']:.2f} (threshold: {THRESHOLDS['smiles_length']:.2f})")
        print(f"  Aliphatic rings: {avg_metrics['aliphatic_rings']:.2f} (threshold: {THRESHOLDS['aliphatic_rings']:.2f})")
        print(f"  Heavy atoms: {avg_metrics['heavy_atoms']:.2f} (threshold: {THRESHOLDS['heavy_atoms']:.2f})")
        print(f"  Spiro atoms: {avg_metrics['spiro_atoms']:.2f} (threshold: {THRESHOLDS['spiro_atoms']:.2f})")
        print(f"  Molecular weight: {avg_metrics['mol_weight']:.2f} (threshold: {THRESHOLDS['mol_weight']:.2f})")
    
    if remaining:
        remaining_scores = [score for _, score, _ in remaining]
        print(f"\nRemaining group complexity scores:")
        print(f"  Min: {min(remaining_scores):.2f}")
        print(f"  Max: {max(remaining_scores):.2f}")
        print(f"  Avg: {sum(remaining_scores)/len(remaining_scores):.2f}")
    
    print("="*80)
    print("Done!")


def main():
    parser = argparse.ArgumentParser(
        description='Split SMILES molecules by conformational complexity using multi-metric analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python clip.py -i input.txt -p 20
  python clip.py -i coconut_subset_0.044pct.txt -p 20
  python clip.py -i input.txt -p 20 -o my_output
  
Note: Molecules are scored using proven timeout predictors (1393 mol analysis):
      - SMILES length (overall complexity indicator)
      - Aliphatic rings (flexibility constraints)
      - Heavy atoms (molecular size)
      - Spiro atoms (structural complexity)
      - Molecular weight (size/complexity)
      
      These thresholds were discovered by analyzing killed vs successful molecules.
      Run compare.py after conf.py to update thresholds for your specific dataset.
        '''
    )
    
    parser.add_argument('-i', '--input', required=True, dest='input_file',
                        help='Input file with SMILES strings (one per line)')
    parser.add_argument('-p', '--percentage', required=True, type=float,
                        help='Percentage (0-100) of hardest molecules to separate')
    parser.add_argument('-o', '--output-prefix',
                        help='Prefix for output files (default: input filename without extension)')
    
    args = parser.parse_args()
    
    # Validate percentage
    if not 0 <= args.percentage <= 100:
        print("Error: Percentage must be between 0 and 100", file=sys.stderr)
        sys.exit(1)
    
    clip_molecules(args.input_file, args.percentage, args.output_prefix)


if __name__ == '__main__':
    main()