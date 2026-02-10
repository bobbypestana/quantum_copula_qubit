# Quantum Copula Analysis Pipeline

This directory contains batch files and scripts to run the complete quantum copula analysis pipeline.

## 🚀 Quick Start

### Option 1: Windows Batch File (Recommended for Windows)
```bash
06_run_full_analysis.bat
```

### Option 2: Python Script (Cross-platform)
```bash
python 05_run_full_analysis.py
```

## 📋 What the Pipeline Does

The full analysis pipeline runs four sequential steps:

1. **Optimization** (`01_run_optimization_only.py`)
   - Runs quantum copula optimization with SPSA
   - Tests multiple noise levels
   - Saves results to `optimization_data/`

2. **P-value Generation** (`02_run_custom_pvalues.py`)
   - Generates p-values using KS2D tests
   - Currently configured for 500 tests with 300 shots each
   - Saves results to `optimization_data/`

3. **Plot Creation** (`03_create_plots.py`)
   - Creates KL divergence loss history plots
   - Creates individual p-value histograms
   - Saves timestamped figures to `optimization_figures/`

4. **Copula Analysis** (`04_analyze_copula_predictions.py`)
   - Analyzes copula correlation predictions
   - Creates individual plots for each noise level
   - Compares quantum circuit vs empirical correlations

## ⚙️ Configuration

### KS Test Parameters
Edit `02_run_custom_pvalues.py` to change:
- `NUM_KS_TESTS = 500`  # Number of KS tests
- `NUM_SHOTS = 300`     # Shots per test

### Optimization Parameters
Edit `01_run_optimization_only.py` CONFIG section:
- `max_iterations`: Number of optimization iterations
- `noise_levels`: List of noise levels to test
- `shots`: Number of shots for quantum circuits

## 📁 Output Structure

```
noise_bitflip/
├── optimization_data/          # Results and p-values
│   ├── *_optimization_results.pkl
│   ├── *_optimization_results.json
│   └── pvalues_*.json
├── optimization_figures/       # Generated plots
│   ├── *_loss_history_vs_iterations.pdf
│   └── *_pvalue_histogram_*.pdf
└── logs/                      # Execution logs
    └── optimization_*.log
```

## 🔧 Individual Scripts

You can also run individual components:

```bash
# Run only optimization
python 01_run_optimization_only.py

# Run only p-value generation
python 02_run_custom_pvalues.py

# Create only plots
python 03_create_plots.py

# Analyze copula predictions
python 04_analyze_copula_predictions.py
```

## 📊 Expected Runtime

- **Optimization**: 5-15 minutes (depending on iterations)
- **P-values**: 10-30 minutes (depending on number of tests)
- **Plots**: 1-2 minutes
- **Copula Analysis**: 2-5 minutes

**Total**: ~18-50 minutes for complete pipeline

## 🛠️ Requirements

- Python 3.12+ with conda environment `copula_py312`
- Required packages: qiskit, matplotlib, numpy, pandas, scipy
- Sufficient disk space for results and figures

## 🚨 Troubleshooting

1. **Environment Issues**: Ensure `copula_py312` conda environment is activated
2. **Permission Errors**: Run as administrator if needed
3. **Memory Issues**: Reduce `NUM_KS_TESTS` or `max_iterations`
4. **Missing Files**: Ensure all Python scripts are in the same directory

## 📈 Output Interpretation

- **Loss History Plots**: Show optimization convergence
- **P-value Histograms**: Show statistical significance of results
  - Values > 0.05 indicate good statistical fit
  - Red dashed line marks 0.05 significance level

