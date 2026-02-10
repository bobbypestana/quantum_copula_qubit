# Statistical Analysis of Quantum Noise Effects

This directory contains the comprehensive statistical analysis comparing baseline (no noise) quantum copula optimization with five different noise conditions.

## Contents

### Main Documents

- **[statistical_comparison_walkthrough.md](statistical_comparison_walkthrough.md)** - Complete walkthrough with:
  - Executive summary of key findings
  - Detailed explanations of each statistical test used
  - Interpretation guide for all results
  - Visualizations with reading guides
  - Scientific interpretation and implications

- **[statistical_results_summary.csv](statistical_results_summary.csv)** - Complete numerical results table with:
  - Descriptive statistics (means, medians, standard deviations)
  - Test statistics and p-values (uncorrected and Bonferroni-corrected)
  - Effect sizes (Cliff's Delta)
  - Variance ratios and Levene's test results
  - Distribution comparison (KS test) results

### Key Findings

> **Two noise conditions showed statistically significant differences from baseline (α = 0.01, Bonferroni-corrected):**

1. **IBM Quantum** (realistic hardware noise)
   - **Large effect** (Cliff's δ = 0.488)
   - p < 0.001 (highly significant)
   - 27% lower mean loss
   - 32% lower variance (more stable)

2. **Depolarizing 1-qubit (1%)**
   - **Small effect** (Cliff's δ = 0.285)
   - p = 0.002 (significant)
   - 14% lower mean loss
   - Similar variance to baseline

### Statistical Tests Used

1. **Normality Assessment**
   - Shapiro-Wilk Test
   - Anderson-Darling Test

2. **Central Tendency Comparison**
   - Mann-Whitney U Test (non-parametric)

3. **Effect Size Measurement**
   - Cliff's Delta (non-parametric effect size)

4. **Variability Comparison**
   - Levene's Test (robust to non-normality)
   - Variance Ratio

5. **Distribution Shape Comparison**
   - Kolmogorov-Smirnov Test

6. **Multiple Comparison Correction**
   - Bonferroni Correction
   - Holm Correction
   - FDR (False Discovery Rate)

### Visualizations

All visualizations are located in `../optimization_figures/` with the `stat_` prefix:

- `stat_normality_assessment_qqplots.pdf` - Q-Q plots for normality testing
- `stat_ecdf_comparison_baseline_vs_all.pdf` - Empirical CDF comparison
- `stat_kde_comparison_baseline_vs_all.pdf` - Kernel density estimates
- `stat_effect_sizes_forest_plot.pdf` - Effect sizes with confidence thresholds
- `stat_variance_comparison_plot.pdf` - Variance ratios across conditions
- `stat_summary_heatmap.pdf` - P-value heatmap across all tests

### Methodology

- **Sample size**: n = 100 optimization runs per condition
- **Significance level**: α = 0.01 (Bonferroni-corrected)
- **Approach**: Non-parametric methods (all distributions non-normal)
- **Multiple comparison correction**: Bonferroni (conservative)

### How to Use This Analysis

1. **Quick Overview**: Read the Executive Summary in the walkthrough
2. **Understanding Tests**: See "Statistical Tests Explained" section for detailed explanations
3. **Detailed Results**: Review individual comparisons for each noise condition
4. **Visualizations**: Examine plots with provided interpretation guides
5. **Raw Data**: Consult CSV file for exact numerical values

### Scientific Interpretation

The counterintuitive finding that IBM Quantum noise **improves** performance may indicate:

- **Regularization effect**: Noise prevents overfitting
- **Exploration enhancement**: Noise helps escape local minima
- **Robustness**: Optimizer finds more stable solutions

This is specific to the SPSA optimizer and copula fitting problem - noise is not generally beneficial.

### References

- Shapiro & Wilk (1965). *Biometrika*, 52(3/4), 591-611.
- Mann & Whitney (1947). *Annals of Mathematical Statistics*, 18(1), 50-60.
- Cliff (1993). *Psychological Bulletin*, 114(3), 494-509.
- Levene (1960). *Contributions to Probability and Statistics*, 278-292.
- Bonferroni (1936). *Pubblicazioni del R Istituto Superiore di Scienze Economiche e Commerciali di Firenze*, 8, 3-62.
- Kolmogorov (1933). *Giornale dell'Istituto Italiano degli Attuari*, 4, 83-91.

---

**Generated**: 2025-12-18  
**Analysis Script**: `../04_statistical_comparison.py`
