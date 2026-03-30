# Mutation Analysis Advanced

Quantifies amino-acid mutation effects on protein fitness via three models: Gaussian Process, Random Forest/GBM, or 1-D CNN. Accepts a FASTA reference and CSV of variants; outputs ranked mutation effects, cross-validation metrics, and an optimal sequence prediction. Supports XGBoost, LightGBM, and PyTorch with scikit-learn fallbacks.

---

## Requirements

- Python 3.10 or higher
- Required packages:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

- Optional packages (unlock additional model variants):

```bash
pip install xgboost        # enables --rf-variant xgb
pip install lightgbm       # enables --rf-variant lgb
pip install torch          # upgrades CNN from MLP fallback to full 1-D conv net
```

> If PyTorch is not installed, the CNN model automatically falls back to scikit-learn's MLPRegressor. If XGBoost or LightGBM are not installed, use `--rf-variant rf` or `--rf-variant gbm` instead.

---

## Input files

### 1. Reference sequence (FASTA)
A standard FASTA file containing your reference/wild-type protein sequence. Only the first record is used.

```
>my_reference_protein
MKLLHVDHGKTTLSAITTVLAEKGMAIKAGYTPEELFVYDVT
GDPVIGRGHKGQIKDTRSRRIREVSAIPLDKRMGSENLLHI
```

### 2. Variant data (CSV)
A CSV file with one row per variant sequence. Must contain at least two columns — one for the amino-acid sequence and one for the measured fitness/performance value.

```
sequence,fitness
MKLLHVDHGKTTLSAI...,1.24
MKLLHVEHGKTTLSAI...,0.87
...
```

---

## Quickstart

### Step 1 — Generate example data (optional)
If you don't have data yet, generate a synthetic dataset to test the script:

```bash
python mutation_analysis_advanced.py --create-example
```

This creates two files in your current directory:
- `example_data.csv` — 250 variant sequences with fitness values
- `example_reference.fasta` — the reference sequence in FASTA format

---

### Step 2 — Run the analysis

Choose one of the three models below.

#### Random Forest (recommended starting point)
Fast, robust, and works well with a few hundred sequences or more.

```bash
python mutation_analysis_advanced.py \
    --model rf \
    --file example_data.csv \
    --fasta example_reference.fasta \
    --seq-col sequence \
    --perf-col fitness
```

#### Gaussian Process
Best for small datasets (~50–300 sequences). Also provides uncertainty estimates per prediction.

```bash
python mutation_analysis_advanced.py \
    --model gp \
    --file example_data.csv \
    --fasta example_reference.fasta \
    --seq-col sequence \
    --perf-col fitness
```

#### 1-D CNN
Best for larger datasets. Requires PyTorch for full convolutional network; falls back to MLP otherwise.

```bash
python mutation_analysis_advanced.py \
    --model cnn \
    --file example_data.csv \
    --fasta example_reference.fasta \
    --seq-col sequence \
    --perf-col fitness
```

---

## Output files

All results are saved to the directory specified by `--output-dir` (defaults to the current directory).

| File | Description |
|---|---|
| `mutation_effects.csv` | Every observed mutation ranked by estimated effect on fitness. Includes importance score and uncertainty where available. |
| `cv_results.csv` | Cross-validation RMSE and R² for the chosen model. |
| `ideal_sequence.txt` | The predicted optimal sequence, constructed by applying all positively-scored mutations to the reference. |
| `mutation_effects.png` | Bar chart of the top N mutations by effect size (green = beneficial, red = detrimental). |
| `actual_vs_predicted.png` | Scatter plot of actual vs predicted fitness values, plus a residual plot. |

---

## All command-line flags

### Data I/O

| Flag | Default | Description |
|---|---|---|
| `--file`, `-f` | *(required)* | Path to the CSV file containing sequences and fitness values |
| `--fasta` | *(required)* | Path to the FASTA file containing the reference sequence |
| `--seq-col`, `-s` | `sequence` | Column name for amino-acid sequences |
| `--perf-col`, `-p` | `fitness` | Column name for fitness/performance values |
| `--output-dir`, `-o` | `.` | Directory to write output files |

### Model selection

| Flag | Options | Default | Description |
|---|---|---|---|
| `--model` | `gp`, `rf`, `cnn` | `rf` | Model to use for analysis |

### Gaussian Process options (`--model gp`)

| Flag | Default | Description |
|---|---|---|
| `--gp-length-scale` | `1.0` | Initial RBF kernel length scale |
| `--gp-noise` | `0.1` | Initial noise level |
| `--gp-restarts` | `5` | Number of optimizer restarts for kernel hyperparameters |

### Random Forest / GBM options (`--model rf`)

| Flag | Default | Description |
|---|---|---|
| `--rf-variant` | `rf` | Tree variant: `rf`, `gbm`, `xgb`, or `lgb` |
| `--n-estimators` | `300` | Number of trees or boosting rounds |
| `--max-depth` | `None` | Maximum tree depth (None = unlimited for RF) |
| `--learning-rate` | `0.05` | Learning rate for GBM, XGBoost, and LightGBM |
| `--subsample` | `0.8` | Row subsample ratio for GBM variants |

### CNN options (`--model cnn`)

| Flag | Default | Description |
|---|---|---|
| `--cnn-filters` | `32` | Base number of convolutional filters |
| `--cnn-kernel` | `5` | Convolutional kernel size |
| `--cnn-layers` | `2` | Number of convolutional layers |
| `--cnn-dropout` | `0.2` | Dropout rate |
| `--cnn-epochs` | `80` | Maximum training epochs |
| `--cnn-lr` | `0.001` | Adam learning rate |
| `--cnn-batch` | `32` | Batch size |
| `--cnn-patience` | `15` | Early-stopping patience in epochs |

### Shared options

| Flag | Default | Description |
|---|---|---|
| `--cv-folds` | `5` | Number of cross-validation folds |
| `--perm-repeats` | `10` | Permutation importance repeats (GP and RF only) |
| `--top-mutations` | `30` | Number of mutations shown in the bar chart |
| `--no-plots` | `False` | Skip plot generation (useful for headless/batch runs) |
| `--create-example` | — | Generate synthetic example data and exit |

---

## Example: customised run with all options

```bash
python mutation_analysis_advanced.py \
    --model rf \
    --rf-variant gbm \
    --file my_variants.csv \
    --fasta my_reference.fasta \
    --seq-col aa_sequence \
    --perf-col binding_affinity \
    --n-estimators 500 \
    --cv-folds 10 \
    --top-mutations 40 \
    --output-dir results/gbm_run
```

---

## Choosing the right model

| Scenario | Recommended model |
|---|---|
| Small dataset (~50–300 sequences) | `gp` — also gives uncertainty estimates |
| Medium to large dataset (300+ sequences) | `rf` with `--rf-variant rf` or `gbm` |
| Large dataset with positional patterns | `cnn` (requires PyTorch for best results) |
| Need sparsity / fastest runtime | `rf` with `--rf-variant rf` |
| Best predictive accuracy on large data | `rf` with `--rf-variant xgb` or `lgb` |

---

## Understanding the output

### `mutation_effects.csv`
Each row is one observed mutation in the dataset, written in standard notation (e.g. `A25G` = alanine at position 25 changed to glycine).

- **Effect** — signed score indicating direction and magnitude of impact on fitness. Positive = beneficial, negative = detrimental.
- **Importance** — absolute contribution to model predictions.
- **Prediction_Std** *(GP only)* — posterior standard deviation; higher values indicate greater uncertainty.
- **Importance_Std** *(RF/GBM only)* — variability in importance across permutation repeats.

### `ideal_sequence.txt`
The script greedily applies all mutations with a positive effect score to the reference sequence. The result is the model's best-guess optimal sequence, along with its predicted fitness and the gain over the reference.

---

## Verifying your installation

```bash
python3 -c "import numpy, pandas, sklearn, matplotlib, seaborn; print('Core dependencies: OK')"
python3 -c "import xgboost; print('XGBoost:', xgboost.__version__)"
python3 -c "import lightgbm; print('LightGBM:', lightgbm.__version__)"
python3 -c "import torch; print('PyTorch:', torch.__version__)"
```
