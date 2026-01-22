#!/usr/bin/env python3
"""
Compare killed vs successful molecules to find optimal clipping metrics.
Analyzes molecular properties to predict which molecules will timeout.
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors


def calculate_all_properties(smiles):
    """
    Calculate comprehensive molecular properties.
    Returns dict with all relevant metrics.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # Ring properties
        ring_info = mol.GetRingInfo()
        num_rings = ring_info.NumRings()
        ring_sizes = [len(ring) for ring in ring_info.AtomRings()]
        max_ring = max(ring_sizes) if ring_sizes else 0
        avg_ring = np.mean(ring_sizes) if ring_sizes else 0
        
        # Count ring types
        small_rings = sum(1 for r in ring_sizes if r <= 6)
        medium_rings = sum(1 for r in ring_sizes if 7 <= r <= 11)
        large_rings = sum(1 for r in ring_sizes if r >= 12)
        
        # Flexibility
        rot_bonds = Lipinski.NumRotatableBonds(mol)
        
        # Size metrics
        num_atoms = mol.GetNumHeavyAtoms()
        mol_weight = Descriptors.MolWt(mol)
        
        # Complexity metrics
        num_heteroatoms = Lipinski.NumHeteroatoms(mol)
        num_aromatic_rings = Lipinski.NumAromaticRings(mol)
        num_aliphatic_rings = Lipinski.NumAliphaticRings(mol)
        
        # 3D complexity indicators
        try:
            sp3_fraction = Descriptors.FractionCsp3(mol)
        except AttributeError:
            # Older RDKit versions may not have this
            sp3_fraction = 0.0
        
        # Bridge/fused ring detection
        num_bridgehead = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
        num_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
        
        return {
            'num_rings': num_rings,
            'max_ring': max_ring,
            'avg_ring': avg_ring,
            'small_rings': small_rings,
            'medium_rings': medium_rings,
            'large_rings': large_rings,
            'rot_bonds': rot_bonds,
            'num_atoms': num_atoms,
            'mol_weight': mol_weight,
            'num_heteroatoms': num_heteroatoms,
            'num_aromatic_rings': num_aromatic_rings,
            'num_aliphatic_rings': num_aliphatic_rings,
            'sp3_fraction': sp3_fraction,
            'num_bridgehead': num_bridgehead,
            'num_spiro': num_spiro,
            'smiles_length': len(smiles),
            # Derived metrics
            'ring_flexibility_ratio': rot_bonds / num_rings if num_rings > 0 else rot_bonds,
            'ring_atom_ratio': num_rings / num_atoms if num_atoms > 0 else 0,
        }
    except Exception as e:
        print(f"Error processing SMILES: {e}", file=sys.stderr)
        return None


def analyze_molecules(killed_file, successful_file):
    """
    Compare killed vs successful molecules to find discriminating features.
    """
    print("="*95)
    print("MOLECULAR PROPERTY COMPARISON: Killed vs Successful")
    print("="*95)
    
    # Read files
    if not Path(killed_file).exists():
        print(f"Error: {killed_file} not found")
        return
    if not Path(successful_file).exists():
        print(f"Error: {successful_file} not found")
        return
    
    with open(killed_file, 'r') as f:
        killed_smiles = [line.strip() for line in f if line.strip()]
    
    with open(successful_file, 'r') as f:
        successful_smiles = [line.strip() for line in f if line.strip()]
    
    print(f"\nDataset sizes:")
    print(f"  Killed molecules: {len(killed_smiles)}")
    print(f"  Successful molecules: {len(successful_smiles)}")
    
    # Calculate properties
    print(f"\nCalculating molecular properties...")
    killed_props = []
    for smiles in killed_smiles:
        props = calculate_all_properties(smiles)
        if props:
            killed_props.append(props)
    
    successful_props = []
    for smiles in successful_smiles:
        props = calculate_all_properties(smiles)
        if props:
            successful_props.append(props)
    
    if not killed_props or not successful_props:
        print("Error: Could not calculate properties")
        return
    
    # Statistical comparison
    print("\n" + "="*95)
    print("STATISTICAL COMPARISON")
    print("="*95)
    print(f"{'Property':<30} | {'Killed':>15} | {'Successful':>15} | {'Diff':>8}")
    print("-"*95)
    
    property_names = [
        ('num_rings', 'Number of Rings'),
        ('max_ring', 'Largest Ring Size'),
        ('avg_ring', 'Average Ring Size'),
        ('small_rings', 'Small Rings (≤6)'),
        ('medium_rings', 'Medium Rings (7-11)'),
        ('large_rings', 'Large Rings (≥12)'),
        ('rot_bonds', 'Rotatable Bonds'),
        ('num_atoms', 'Heavy Atoms'),
        ('mol_weight', 'Molecular Weight'),
        ('num_heteroatoms', 'Heteroatoms'),
        ('num_aromatic_rings', 'Aromatic Rings'),
        ('num_aliphatic_rings', 'Aliphatic Rings'),
        ('sp3_fraction', 'sp3 Fraction'),
        ('num_bridgehead', 'Bridgehead Atoms'),
        ('num_spiro', 'Spiro Atoms'),
        ('smiles_length', 'SMILES Length'),
        ('ring_flexibility_ratio', 'RotBonds/Rings'),
        ('ring_atom_ratio', 'Rings/Atoms'),
    ]
    
    differences = []
    
    for prop_key, prop_name in property_names:
        killed_vals = [p[prop_key] for p in killed_props]
        success_vals = [p[prop_key] for p in successful_props]
        
        killed_mean = np.mean(killed_vals)
        killed_std = np.std(killed_vals)
        success_mean = np.mean(success_vals)
        success_std = np.std(success_vals)
        
        # Calculate difference (higher = more discriminating)
        if success_std > 0:
            diff = abs(killed_mean - success_mean) / success_std
        else:
            diff = abs(killed_mean - success_mean)
        
        differences.append((prop_name, prop_key, diff, killed_mean, success_mean))
        
        print(f"{prop_name:<30} | {killed_mean:7.2f} ± {killed_std:5.2f} | "
              f"{success_mean:7.2f} ± {success_std:5.2f} | {diff:8.2f}")
    
    # Rank by discriminating power
    print("\n" + "="*95)
    print("TOP 10 DISCRIMINATING FEATURES (Ranked by difference)")
    print("="*95)
    differences.sort(key=lambda x: x[2], reverse=True)
    
    for i, (name, key, diff, k_mean, s_mean) in enumerate(differences[:10], 1):
        direction = "HIGHER" if k_mean > s_mean else "LOWER"
        print(f"{i:2d}. {name:<30} | Killed: {k_mean:7.2f}  Success: {s_mean:7.2f}  ({direction} → timeout)")
    
    # Suggest clipping threshold
    print("\n" + "="*95)
    print("RECOMMENDED CLIPPING THRESHOLDS")
    print("="*95)
    
    top_features = differences[:5]
    for name, key, diff, k_mean, s_mean in top_features:
        if k_mean > s_mean:
            # Killed molecules have higher values
            # Suggest threshold: success_mean + 1.5 * success_std
            success_vals = [p[key] for p in successful_props]
            threshold = s_mean + 1.5 * np.std(success_vals)
            print(f"\n{name}:")
            print(f"  Clip molecules with {name} > {threshold:.2f}")
            print(f"  (Killed avg: {k_mean:.2f}, Success avg: {s_mean:.2f})")
    
    # Create visualization
    create_visualizations(killed_props, successful_props, differences[:6])
    
    print("\n" + "="*95)
    print("DONE! Use these thresholds to improve clip.py")
    print("="*95)


def create_visualizations(killed_props, successful_props, top_features):
    """
    Create comparison plots for top discriminating features.
    """
    print("\nGenerating visualization plots...")
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Killed vs Successful Molecules: Property Comparison', fontsize=16)
    
    axes = axes.flatten()
    
    for idx, (name, key, diff, k_mean, s_mean) in enumerate(top_features):
        ax = axes[idx]
        
        killed_vals = [p[key] for p in killed_props]
        success_vals = [p[key] for p in successful_props]
        
        # Histogram
        bins = np.linspace(
            min(min(killed_vals), min(success_vals)),
            max(max(killed_vals), max(success_vals)),
            30
        )
        
        ax.hist(success_vals, bins=bins, alpha=0.6, label='Successful', color='green', density=True)
        ax.hist(killed_vals, bins=bins, alpha=0.6, label='Killed', color='red', density=True)
        
        ax.axvline(s_mean, color='green', linestyle='--', linewidth=2, label=f'Success μ={s_mean:.1f}')
        ax.axvline(k_mean, color='red', linestyle='--', linewidth=2, label=f'Killed μ={k_mean:.1f}')
        
        ax.set_xlabel(name)
        ax.set_ylabel('Density')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('molecule_comparison.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: molecule_comparison.png")


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description='Compare killed vs successful molecules to find optimal clipping metrics'
    )
    parser.add_argument('--killed', '-k', default='killed.txt',
                        help='File with killed molecule SMILES (default: killed.txt)')
    parser.add_argument('--successful', '-s', default='successful.txt',
                        help='File with successful molecule SMILES (default: successful.txt)')
    
    args = parser.parse_args()
    
    analyze_molecules(args.killed, args.successful)


if __name__ == '__main__':
    main()

