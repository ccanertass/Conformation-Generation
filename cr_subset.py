"""
Create a random subset of molecules from COCONUT SDF file based on percentage.
Also creates a corresponding SMILES text file.
"""

import argparse
import random
from rdkit import Chem
from tqdm import tqdm

perc = 1

def count_molecules(sdf_file):
    """
    Count total number of molecules in an SDF file.
    
    Parameters:
    -----------
    sdf_file: str
        Path to the SDF file
        
    Returns:
    --------
    int: Total number of molecules
    """
    print("Counting molecules in the dataset...")
    count = 0
    with open(sdf_file, 'rb') as f:
        for line in f:
            if line.strip() == b'$$$$':
                count += 1
    return count


def create_random_subset(input_file, output_sdf, output_txt, percentage, seed=42, 
                        create_sdf=True, create_txt=True):
    """
    Create a random subset of molecules from an SDF file.
    
    Parameters:
    -----------
    input_file: str
        Path to the input SDF file
    output_sdf: str
        Path to the output SDF file (ignored if create_sdf=False)
    output_txt: str
        Path to the output SMILES text file (ignored if create_txt=False)
    percentage: float
        Percentage of molecules to extract (0-100)
    seed: int
        Random seed for reproducibility (default: 42)
    create_sdf: bool
        Whether to create SDF output (default: True)
    create_txt: bool
        Whether to create TXT output (default: True)
    """
    
    # Set random seed for reproducibility
    random.seed(seed)
    
    print("="*80)
    print(f"Creating random subset: {percentage}% of molecules")
    print(f"Input:  {input_file}")
    if create_sdf:
        print(f"Output SDF: {output_sdf}")
    if create_txt:
        print(f"Output TXT: {output_txt}")
    if not create_sdf and not create_txt:
        print("Error: Must create at least one output (SDF or TXT)!")
        return
    print(f"Random seed: {seed}")
    print("="*80)
    
    # Step 1: Count total molecules
    total_molecules = count_molecules(input_file)
    subset_size = int(total_molecules * (percentage / 100.0))
    
    print(f"\nTotal molecules in dataset: {total_molecules:,}")
    print(f"Subset size ({percentage}%): {subset_size:,}")
    
    if subset_size == 0:
        print("Error: Percentage too small, no molecules to extract!")
        return
    
    # Step 2: Generate random indices to select
    print(f"\nGenerating random indices...")
    all_indices = list(range(total_molecules))
    selected_indices = set(random.sample(all_indices, subset_size))
    print(f"Selected {len(selected_indices):,} random indices")
    
    # Step 3: Extract selected molecules
    print(f"\nExtracting molecules...")
    
    extracted_count = 0
    smiles_list = []
    current_molecule_lines = []
    current_index = 0
    
    try:
        with open(input_file, 'r', encoding='utf-8', errors='ignore') as infile:
            # Open SDF output only if needed
            sdf_out = open(output_sdf, 'w', encoding='utf-8') if create_sdf else None
            
            try:
                for line in tqdm(infile, desc="Processing", unit=" lines", miniters=10000):
                    current_molecule_lines.append(line)
                    
                    # Check for molecule separator
                    if line.strip() == '$$$$':
                        # Check if this molecule should be included
                        if current_index in selected_indices:
                            # Write molecule to SDF if requested
                            if create_sdf and sdf_out:
                                sdf_out.writelines(current_molecule_lines)
                            
                            extracted_count += 1
                            
                            # Extract SMILES if TXT output is requested
                            if create_txt:
                                mol_text = ''.join(current_molecule_lines)
                                try:
                                    # Parse molecule to extract SMILES
                                    mol = Chem.MolFromMolBlock(mol_text, removeHs=False)
                                    if mol is not None:
                                        smiles = Chem.MolToSmiles(mol)
                                        smiles_list.append(smiles)
                                    else:
                                        smiles_list.append("PARSE_ERROR")
                                except Exception as e:
                                    smiles_list.append("PARSE_ERROR")
                        
                        # Move to next molecule
                        current_index += 1
                        current_molecule_lines = []
            finally:
                if sdf_out:
                    sdf_out.close()
        
        # Step 4: Write SMILES to text file if requested
        if create_txt:
            print(f"\nWriting SMILES to text file...")
            with open(output_txt, 'w', encoding='utf-8') as txt_out:
                for smiles in smiles_list:
                    txt_out.write(smiles + '\n')
        
        print("\n" + "="*80)
        print(f"✓ Successfully extracted {extracted_count:,} molecules!")
        if create_sdf:
            print(f"✓ SDF saved to: {output_sdf}")
        if create_txt:
            print(f"✓ SMILES saved to: {output_txt}")
            # Count valid SMILES
            valid_smiles = sum(1 for s in smiles_list if s != "PARSE_ERROR")
            if valid_smiles < len(smiles_list):
                print(f"⚠ Warning: {len(smiles_list) - valid_smiles} molecules had SMILES parsing errors")
        
        print("="*80)
        
    except FileNotFoundError:
        print(f"Error: Input file '{input_file}' not found!")
    except Exception as e:
        print(f"Error: {e}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Create a random subset of molecules from COCONUT SDF file',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract 10% - both SDF and TXT (default)
  python cr_subset.py -i COCONUT/coconut_sdf_3d-10-2025.sdf -o subset_10pct.sdf -t subset_10pct.txt -p 10
  
  # Extract 5% - only TXT file
  python cr_subset.py -i input.sdf -t subset_5pct.txt -p 5 --txt-only
  
  # Extract 1% - only SDF file
  python cr_subset.py -i input.sdf -o subset_1pct.sdf -p 1 --sdf-only
  
  # Custom seed
  python cr_subset.py -i input.sdf -o out.sdf -t out.txt -p 10 -s 123
        """
    )
    
    parser.add_argument('-i', '--input', type=str, default= r'C:\Users\can00\Desktop\BİTİRME\3D Coordinate generation\COCONUT\coconut_sdf_3d-10-2025.sdf',
                       help='Input SDF file path')
    parser.add_argument('-o', '--output_sdf', type=str, default= f'coconut_subset_{perc}pct.sdf',
                       help='Output SDF file path')
    parser.add_argument('-t', '--output_txt', type=str, default= f'coconut_subset_{perc}pct.txt',
                       help='Output SMILES text file path')
    parser.add_argument('-p', '--percentage', type=float, default=perc,
                       help='Percentage of molecules to extract (0-100)')
    parser.add_argument('-s', '--seed', type=int, default=42,
                       help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--sdf-only', action='store_true',
                       help='Create only SDF output (no TXT file)')
    parser.add_argument('--txt-only', action='store_true',
                       help='Create only TXT output (no SDF file)')
    
    args = parser.parse_args()
    
    # Validate percentage
    if args.percentage <= 0 or args.percentage > 100:
        print("Error: Percentage must be between 0 and 100!")
        exit(1)
    
    # Determine what to create
    create_sdf = not args.txt_only
    create_txt = not args.sdf_only
    
    # Run extraction
    create_random_subset(
        input_file=args.input,
        output_sdf=args.output_sdf,
        output_txt=args.output_txt,
        percentage=args.percentage,
        seed=args.seed,
        create_sdf=create_sdf,
        create_txt=create_txt
    )

