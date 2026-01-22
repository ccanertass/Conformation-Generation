import sys
import os
import time
import argparse
from concurrent.futures import TimeoutError, as_completed
from threading import Lock
from rdkit import Chem
from rdkit.Chem import AllChem, Lipinski
from rdkit.Chem.rdForceFieldHelpers import MMFFOptimizeMolecule
from rdkit import RDLogger
from tqdm import tqdm
from pebble import ProcessPool

# Suppress RDKit warnings
RDLogger.DisableLog('rdApp.*')

# ==========================================
# GLOBAL CONFIGURATION (Parameters)
# ==========================================
DEFAULT_ROOT = '/media/ubuntu/8TB/mind-project/MIND-project/data/COCONUT/'
INPUT_TXT = os.path.join(DEFAULT_ROOT, 'coconut_remaining90.0.txt')
OUTPUT_SDF = os.path.join(DEFAULT_ROOT, 'coconut_remaining90.0.sdf')
KILLED_TXT = os.path.join(DEFAULT_ROOT, 'killed_remaining90.0.txt')
SUCCESSFUL_TXT = os.path.join(DEFAULT_ROOT, 'successful_remaining90.0.txt')
max_attempts = 5000
M = 10  # Target Conformers
BASE_TIMEOUT = 100  # Strict Kill Limit (Seconds)

# Workers
N_WORKERS = os.cpu_count() - 1
if N_WORKERS < 1: N_WORKERS = 1

# ==========================================
# WORKER FUNCTION
# ==========================================
def process_single_smiles(args):
    """
    Independent worker function.
    """
    idx, smiles = args
    
    try:
        mol = Chem.MolFromSmiles(smiles)
        if not mol: return (idx, None)
        
        name = f"Mol_{abs(hash(smiles)) % 100000}"
        mol = Chem.AddHs(mol)
        
        # Adaptive Attempts
        rot_bonds = Lipinski.NumRotatableBonds(mol)
        if rot_bonds > 20: attempts = min(max_attempts, 1000)
        elif rot_bonds > 15: attempts = min(max_attempts, 2000)
        else: attempts = max_attempts

        # Embed
        cids = AllChem.EmbedMultipleConfs(
            mol, numConfs=M, maxAttempts=attempts, 
            randomSeed=42, clearConfs=True
        )
        
        if not cids: return (idx, None)

        # Optimize
        final_mol = Chem.Mol(mol)
        final_mol.RemoveAllConformers()
        n_opt = 0
        n_unopt = 0
        
        for cid in cids:
            try:
                res = MMFFOptimizeMolecule(mol, confId=cid, maxIters=900)
                if res == 0:
                    # Optimization succeeded
                    final_mol.AddConformer(mol.GetConformer(cid), assignId=True)
                    n_opt += 1
                else:
                    # Optimization failed but geometry is still valid
                    final_mol.AddConformer(mol.GetConformer(cid), assignId=True)
                    n_unopt += 1
            except:
                # Force field failed completely - keep unoptimized geometry
                try:
                    final_mol.AddConformer(mol.GetConformer(cid), assignId=True)
                    n_unopt += 1
                except:
                    pass  # Conformer is corrupt, skip it

        if final_mol.GetNumConformers() == 0:
            return (idx, None)

        return (idx, (final_mol, name, smiles, len(cids), n_opt, n_unopt))

    except Exception:
        return (idx, None)

def get_complexity_score(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol.GetRingInfo().NumRings() if mol else 0
    except:
        return 0

# ==========================================
# MAIN DRIVER
# ==========================================
if __name__ == "__main__":
    # --------------------------------------
    # ARGUMENT PARSING
    # --------------------------------------
    parser = argparse.ArgumentParser(description="RDKit 3D Conformer Generator using Pebble")
    
    parser.add_argument("-i", "--input", default=INPUT_TXT, help="Path to input text file containing SMILES")
    parser.add_argument("-o", "--output", default=OUTPUT_SDF, help="Path to output SDF file")
    parser.add_argument("-k", "--killed", default=KILLED_TXT, help="Path to log file for timed-out molecules")
    parser.add_argument("-s", "--successful", default=SUCCESSFUL_TXT, help="Path to log file for successful molecules")
    
    args = parser.parse_args()

    INPUT_TXT = args.input
    OUTPUT_SDF = args.output
    KILLED_TXT = args.killed
    SUCCESSFUL_TXT = args.successful

    # --------------------------------------
    # INITIALIZATION
    # --------------------------------------
    if not os.path.exists(INPUT_TXT):
        sys.exit(f"Error: Input file '{INPUT_TXT}' not found.")

    print(f"Reading {INPUT_TXT}...")
    with open(INPUT_TXT, "r") as f:
        smiles_list = [line.strip() for line in f if line.strip()]

    # Sort hardest first
    smiles_list.sort(key=get_complexity_score, reverse=True)

    total_mols = len(smiles_list)
    print(f"Processing {total_mols} molecules with {N_WORKERS} workers.")
    print(f"Engine: Pebble ProcessPool (Timeout: {BASE_TIMEOUT}s)")
    print("-" * 65)

    writer = Chem.SDWriter(OUTPUT_SDF)
    
    stats = {'processed': 0, 'opt': 0, 'unopt': 0, 'timeout': 0}
    timed_out_mols = []
    successful_mols = []
    
    start_time_global = time.time()

    try:
        with ProcessPool(max_workers=N_WORKERS) as pool:
            
            # Schedule tasks
            future_map = {}
            for idx, smiles in enumerate(smiles_list):
                # Pass simple types to ensure pickling works across OS types
                future = pool.schedule(process_single_smiles, args=((idx, smiles),), timeout=BASE_TIMEOUT)
                future_map[future] = (idx, smiles)

            pbar = tqdm(total=total_mols, unit="mol", smoothing=0.05)
            
            for future in as_completed(future_map):
                idx, smiles = future_map[future]
                
                try:
                    result = future.result() 
                    
                    if result:
                        r_idx, r_data = result
                        if r_data:
                            final_mol, name, smiles_out, n_conf, n_opt, n_unopt = r_data
                            
                            final_mol.SetProp("SMILES", smiles_out)
                            for i, conf in enumerate(final_mol.GetConformers()):
                                final_mol.SetProp("CONFORMER_ID", str(i + 1))
                                writer.write(final_mol, confId=conf.GetId())
                            
                            stats['processed'] += 1
                            stats['opt'] += n_opt
                            stats['unopt'] += n_unopt
                            successful_mols.append(smiles)
                    
                except TimeoutError:
                    stats['timeout'] += 1
                    timed_out_mols.append((idx, smiles))
                    pbar.write(f"⏱️  Timeout: Mol #{idx} (killed)")
                except Exception as e:
                    pbar.write(f"Error on #{idx}: {e}")
                
                pbar.update(1)
            
            pbar.close()

    except KeyboardInterrupt:
        print("\nInterrupted by user. Partial results already saved.")
    finally:
        writer.close()
    
    # ==========================================
    # SAVE KILLED AND SUCCESSFUL MOLECULES
    # ==========================================
    print(f"\nSaving molecule lists...")
    with open(KILLED_TXT, 'w') as f:
        for idx, smiles in timed_out_mols:
            f.write(f"{smiles}\n")
    print(f"  Killed molecules: {len(timed_out_mols)} -> {KILLED_TXT}")
    
    with open(SUCCESSFUL_TXT, 'w') as f:
        for smiles in successful_mols:
            f.write(f"{smiles}\n")
    print(f"  Successful molecules: {len(successful_mols)} -> {SUCCESSFUL_TXT}")
    
    # ==========================================
    # STATISTICS SUMMARY
    # ==========================================
    elapsed = time.time() - start_time_global
    
    # Calculate derived stats
    total_generated = stats['opt'] + stats['unopt']
    avg_conf = (total_generated / stats['processed']) if stats['processed'] > 0 else 0.0
    opt_rate = (stats['opt'] / total_generated * 100) if total_generated > 0 else 0.0
    
    # Time formatting (Xh Ym Z.zs)
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = elapsed % 60
    time_str = f"{hours}h {minutes}m {seconds:.2f}s"

    print("-" * 75)
    print(f"Done! Output saved to: {OUTPUT_SDF}")
    print("=" * 75)
    print("SUMMARY STATISTICS:")
    
    print(f"  Max attempts:                        {max_attempts}")
    print(f"  Total molecules processed:           {stats['processed']}/{total_mols}")
    print(f"  Processed Molecules success rate:    {stats['processed'] / total_mols * 100:.2f}%")
    print(f"  Molecules timed out:                 {stats['timeout']}")

    print(f"  Total conformers generated:          {total_generated}")
    print(f"  Avg conformer per molecule           {avg_conf}")
    print(f"  Total conformers optimized:          {stats['opt']}")
    print(f"  Total conformers unoptimized:        {stats['unopt']}")
    print(f"  Total conformers kept:               {total_generated}")
    print(f"  Optimization success rate:           {opt_rate:.2f}%")
    print(f"  Total time elapsed:                  {time_str}")
    print("=" * 75)