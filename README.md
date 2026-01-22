# Molecular Conformation Generation Pipeline

## Workflow

### Step 1: Subset Creation

**Script:** `cr_subset.py`

Creates a random subset from the original SDF file for analysis and threshold calibration.

**Input:**

- Original molecular dataset in SDF format (e.g., `coconut_sdf_3d.sdf`)

**Output:**

- `coconut_subset_Xpct.txt` - SMILES strings of subset molecules
- `coconut_subset_Xpct.sdf` - (optional) SDF format subset

**Usage:**

```bash
python cr_subset.py -i input.sdf -t subset_1pct.txt -p 1
```

**Parameters:**

- `-i, --input`: Input SDF file path
- `-t, --output_txt`: Output SMILES text file path
- `-o, --output_sdf`: Output SDF file path (optional)
- `-p, --percentage`: Percentage of molecules to extract (0-100)
- `-s, --seed`: Random seed for reproducibility (default: 42)
- `--txt-only`: Create only TXT output
- `--sdf-only`: Create only SDF output

**Purpose:** Creates a representative sample for quick analysis without processing the entire dataset.

---

### Step 2: Difficult Molecule Identification

**Script:** `conf.py`

Processes the subset to generate 3D conformations and identifies which molecules succeed vs. timeout.

**Input:**

- `coconut_subset_Xpct.txt` - SMILES from Step 1

**Output:**

- `successful.txt` - Molecules that completed successfully
- `killed.txt` - Molecules that timed out (too difficult)
- `output.sdf` - Generated conformations (for successful molecules)

**Usage:**

```bash
python conf.py -i coconut_subset_1pct.txt -o output.sdf -k killed.txt -s successful.txt
```

**Parameters:**

- `-i, --input`: Input text file containing SMILES
- `-o, --output`: Output SDF file for conformations
- `-k, --killed`: Output file for timed-out molecules
- `-s, --successful`: Output file for successful molecules

**Process:**

- Molecules exceeding the timeout threshold (default: 100 seconds) are classified as "killed"
- All others are classified as "successful"
- This creates training data for the next step

---

### Step 3: Threshold Discovery

**Script:** `compare.py`

Analyzes the difference between killed and successful molecules to identify the most discriminating molecular properties.

**Input:**

- `killed.txt` - Failed molecules from Step 2
- `successful.txt` - Successful molecules from Step 2

**Output:**

- Console output with statistical analysis
- Top 5 recommended thresholds
- `molecule_comparison.png` - Visualization of property distributions

**Usage:**

```bash
python compare.py --killed killed.txt --successful successful.txt
```

**Analysis Performed:**

- Calculates 18+ molecular properties for each molecule
- Compares statistical distributions (mean, std dev)
- Ranks properties by discriminating power
- Recommends threshold values for the top 5 predictors

**Typical Top Predictors:**

1. **SMILES Length** - Overall complexity indicator
2. **Number of Aliphatic Rings** - Flexibility constraints
3. **Heavy Atom Count** - Molecular size
4. **Spiro Atoms** - Structural complexity
5. **Molecular Weight** - Size/complexity proxy

**Example Output:**

```
RECOMMENDED CLIPPING THRESHOLDS
================================================================================

SMILES Length:
  Clip molecules with SMILES Length > 145.25
  (Killed avg: 174.11, Success avg: 78.14)

Aliphatic Rings:
  Clip molecules with Aliphatic Rings > 5.38
  (Killed avg: 6.42, Success avg: 2.31)
...
```

---

### Step 4: Dataset Clipping

**Script:** `clip.py`

Uses the discovered thresholds to split the full dataset into hardest and remaining portions, sorted by difficulty.

**Input:**

- Original dataset SMILES file (full or subset)
- Thresholds (hard-coded in script from Step 3 analysis)

**Output:**

- `{prefix}_hardestXpct.txt` - Hardest X% of molecules (sorted hardest-first)
- `{prefix}_remaining(100-X)pct.txt` - Remaining molecules (sorted hardest-first)

**Usage:**

```bash
python clip.py -i coconut_full.txt -p 10
```

**Parameters:**

- `-i, --input`: Input file with SMILES strings
- `-p, --percentage`: Percentage of hardest molecules to separate
- `-o, --output-prefix`: Prefix for output files (optional)

**Threshold Configuration:**
The script uses thresholds discovered from `compare.py`. To update thresholds:

1. Run `compare.py` on your dataset
2. Update the `THRESHOLDS` dictionary in `clip.py` (lines 18-24):

```python
THRESHOLDS = {
    'smiles_length': 145.25,
    'aliphatic_rings': 5.38,
    'heavy_atoms': 53.46,
    'spiro_atoms': 0.83,
    'mol_weight': 757.06,
}
```

**Scoring System:**

- Molecules are scored based on how many thresholds they exceed
- Score is weighted by severity of threshold violation
- Molecules sorted from highest (hardest) to lowest (easiest) score
- Both output files maintain this hardest-to-easiest ordering

---

### Step 5: Efficient Conformation Generation

**Script:** `conf.py` (same as Step 2)

Process the remaining molecules with optimized time estimation.

**Input:**

- `{prefix}_remaining(100-X)pct.txt` - From Step 4

**Output:**

- Final conformations in SDF format

**Usage:**

```bash
python conf.py -i coconut_remaining90pct.txt -o final_conformations.sdf
```

**Why This Is Faster:**

Since molecules are sorted hardest-to-easiest:

- **Initial tqdm estimate**: Based on hardest molecules (maximum time)
- **Actual performance**: Progressively faster as easier molecules are processed
- **Time estimate improvement**: Initial estimate is roughly **2× actual completion time**

## Complete Pipeline Example

```bash
# Step 1: Create 1% subset for analysis
python cr_subset.py -i coconut_full.sdf -t subset_1pct.txt -p 1

# Step 2: Identify difficult molecules
python conf.py -i subset_1pct.txt -o subset_output.sdf -k killed.txt -s successful.txt

# Step 3: Discover discriminating thresholds
python compare.py --killed killed.txt --successful successful.txt

# Step 4: (Optional) Update thresholds in clip.py based on compare.py output

# Step 5: Split full dataset (exclude hardest 10%)
python clip.py -i coconut_full.txt -p 10

# Step 6: Generate conformations for remaining 90%
python conf.py -i coconut_full_remaining90pct.txt -o final_conformations.sdf
```

---

## Requirements

### Python Packages

```
rdkit
numpy
matplotlib
tqdm
pebble
```

### Installation

```bash
pip install rdkit numpy matplotlib tqdm pebble
```

## Configuration & Tuning

### Adjusting Timeout Threshold

In `conf.py`, modify `BASE_TIMEOUT` (line 27):

```python
BASE_TIMEOUT = 100  # Seconds
```

- **Lower values**: More molecules classified as "killed", stricter filtering
- **Higher values**: Fewer molecules filtered, but longer processing time
