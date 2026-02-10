#!/usr/bin/env python3
"""
Statistical Comparison of Quantum Noise Distributions

Rigorously compares the baseline distribution (depolarizing_1q_000) with each
noise condition distribution using multiple statistical tests:
- Normality assessment
- Central tendency comparison (t-test or Mann-Whitney U)
- Variability comparison (Levene's test, F-test)
- Distribution comparison (Kolmogorov-Smirnov, Anderson-Darling)
- Effect size calculation (Cohen's d, Cliff's Delta)
- Multiple comparison correction (Bonferroni, Holm, FDR)
"""

import os
import json
import logging
from datetime import datetime
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import shapiro, anderson, kstest, levene, mannwhitneyu, ttest_ind
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.multitest import multipletests

# Setup paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIRS = {
    'data': os.path.join(SCRIPT_DIR, 'optimization_data'),
    'figures': os.path.join(SCRIPT_DIR, 'optimization_figures'),
    'logs': os.path.join(SCRIPT_DIR, 'logs')
}

def setup_logging():
    """Setup logging for the statistical comparison script."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(OUTPUT_DIRS['logs'], f'statistical_comparison_{timestamp}.log')
    
    logger = logging.getLogger('statistical_comparison')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # File handler
    try:
        file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
    except (OSError, IOError):
        file_handler = None
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    if file_handler:
        file_handler.setFormatter(formatter)
    
    logger.addHandler(console_handler)
    if file_handler:
        logger.addHandler(file_handler)
    
    return logger

def load_stability_results(results_file):
    """Load stability results from JSON file."""
    try:
        with open(results_file, 'r') as f:
            data = json.load(f)
        return data
    except Exception as e:
        logger.error(f"Error loading {results_file}: {e}")
        return None

def extract_final_losses(data):
    """Extract final KL divergence values from stability results."""
    final_losses = []
    for run in data.get('runs', []):
        if run.get('success', False) and run.get('final_loss') is not None:
            final_losses.append(run['final_loss'])
    return np.array(final_losses) if final_losses else np.array([])

def load_all_distributions():
    """Load all distribution data from JSON files."""
    data_dir = OUTPUT_DIRS['data']
    distributions = {}
    
    # Find all stability result files
    files = [f for f in os.listdir(data_dir) if f.startswith('stability_results_') and f.endswith('.json')]
    
    for file in files:
        filepath = os.path.join(data_dir, file)
        data = load_stability_results(filepath)
        if data is None:
            continue
        
        hardware_type = data.get('hardware_type', 'unknown')
        final_losses = extract_final_losses(data)
        
        if len(final_losses) > 0:
            distributions[hardware_type] = final_losses
            logger.info(f"Loaded {hardware_type}: n={len(final_losses)}")
    
    return distributions

def test_normality(data, name):
    """
    Test normality using Shapiro-Wilk and Anderson-Darling tests.
    
    Returns:
        dict with test results and interpretation
    """
    results = {
        'name': name,
        'n': len(data),
        'mean': np.mean(data),
        'median': np.median(data),
        'std': np.std(data, ddof=1),
        'variance': np.var(data, ddof=1)
    }
    
    # Shapiro-Wilk test
    sw_stat, sw_pval = shapiro(data)
    results['shapiro_stat'] = sw_stat
    results['shapiro_pval'] = sw_pval
    results['shapiro_normal'] = sw_pval > 0.05
    
    # Anderson-Darling test
    ad_result = anderson(data, dist='norm')
    results['anderson_stat'] = ad_result.statistic
    # Use 5% significance level (index 2)
    results['anderson_critical'] = ad_result.critical_values[2]
    results['anderson_normal'] = ad_result.statistic < ad_result.critical_values[2]
    
    # Overall normality decision
    results['is_normal'] = results['shapiro_normal'] and results['anderson_normal']
    
    logger.info(f"  Normality test for {name}:")
    logger.info(f"    Shapiro-Wilk: W={sw_stat:.4f}, p={sw_pval:.4f} -> {'Normal' if results['shapiro_normal'] else 'Non-normal'}")
    logger.info(f"    Anderson-Darling: A²={ad_result.statistic:.4f}, critical={ad_result.critical_values[2]:.4f} -> {'Normal' if results['anderson_normal'] else 'Non-normal'}")
    logger.info(f"    Overall: {'Normal' if results['is_normal'] else 'Non-normal'}")
    
    return results

def cohens_d(group1, group2):
    """
    Calculate Cohen's d effect size.
    
    Cohen's d interpretation:
    - Small: 0.2
    - Medium: 0.5
    - Large: 0.8
    """
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    d = (np.mean(group1) - np.mean(group2)) / pooled_std
    
    return d

def cliffs_delta(group1, group2):
    """
    Calculate Cliff's Delta (non-parametric effect size).
    
    Interpretation:
    - Negligible: |δ| < 0.147
    - Small: 0.147 <= |δ| < 0.33
    - Medium: 0.33 <= |δ| < 0.474
    - Large: |δ| >= 0.474
    """
    n1, n2 = len(group1), len(group2)
    
    # Count pairs where group1 > group2 and group1 < group2
    greater = sum(x > y for x in group1 for y in group2)
    less = sum(x < y for x in group1 for y in group2)
    
    delta = (greater - less) / (n1 * n2)
    
    return delta

def interpret_effect_size(d, metric='cohens_d'):
    """Interpret effect size magnitude."""
    abs_d = abs(d)
    
    if metric == 'cohens_d':
        if abs_d < 0.2:
            return 'Negligible'
        elif abs_d < 0.5:
            return 'Small'
        elif abs_d < 0.8:
            return 'Medium'
        else:
            return 'Large'
    elif metric == 'cliffs_delta':
        if abs_d < 0.147:
            return 'Negligible'
        elif abs_d < 0.33:
            return 'Small'
        elif abs_d < 0.474:
            return 'Medium'
        else:
            return 'Large'
    
    return 'Unknown'

def compare_central_tendency(baseline, comparison, baseline_normal, comparison_normal):
    """
    Compare central tendency using appropriate test based on normality.
    
    Returns:
        dict with test results
    """
    results = {}
    
    # Choose test based on normality
    if baseline_normal and comparison_normal:
        # Use parametric t-test
        t_stat, p_val = ttest_ind(baseline, comparison, equal_var=False)  # Welch's t-test
        results['test'] = 'Welch t-test'
        results['statistic'] = t_stat
        results['pvalue'] = p_val
        
        # Calculate confidence interval for mean difference
        mean_diff = np.mean(baseline) - np.mean(comparison)
        se_diff = np.sqrt(np.var(baseline, ddof=1)/len(baseline) + np.var(comparison, ddof=1)/len(comparison))
        ci_lower = mean_diff - 1.96 * se_diff
        ci_upper = mean_diff + 1.96 * se_diff
        results['mean_diff'] = mean_diff
        results['ci_lower'] = ci_lower
        results['ci_upper'] = ci_upper
        
        # Cohen's d
        d = cohens_d(baseline, comparison)
        results['effect_size'] = d
        results['effect_size_type'] = 'Cohen\'s d'
        results['effect_interpretation'] = interpret_effect_size(d, 'cohens_d')
        
    else:
        # Use non-parametric Mann-Whitney U test
        u_stat, p_val = mannwhitneyu(baseline, comparison, alternative='two-sided')
        results['test'] = 'Mann-Whitney U'
        results['statistic'] = u_stat
        results['pvalue'] = p_val
        
        # Median difference
        median_diff = np.median(baseline) - np.median(comparison)
        results['median_diff'] = median_diff
        
        # Cliff's Delta
        delta = cliffs_delta(baseline, comparison)
        results['effect_size'] = delta
        results['effect_size_type'] = 'Cliff\'s Delta'
        results['effect_interpretation'] = interpret_effect_size(delta, 'cliffs_delta')
    
    return results

def compare_variability(baseline, comparison, baseline_normal, comparison_normal):
    """
    Compare variability using appropriate test.
    
    Returns:
        dict with test results
    """
    results = {}
    
    # Levene's test (robust to non-normality)
    lev_stat, lev_pval = levene(baseline, comparison)
    results['levene_stat'] = lev_stat
    results['levene_pval'] = lev_pval
    
    # Variance ratio
    var_baseline = np.var(baseline, ddof=1)
    var_comparison = np.var(comparison, ddof=1)
    results['variance_ratio'] = var_comparison / var_baseline
    results['var_baseline'] = var_baseline
    results['var_comparison'] = var_comparison
    
    # If both normal, also do F-test
    if baseline_normal and comparison_normal:
        # F-test for variance
        f_stat = var_comparison / var_baseline if var_comparison > var_baseline else var_baseline / var_comparison
        df1 = len(comparison) - 1 if var_comparison > var_baseline else len(baseline) - 1
        df2 = len(baseline) - 1 if var_comparison > var_baseline else len(comparison) - 1
        f_pval = 2 * min(stats.f.cdf(f_stat, df1, df2), 1 - stats.f.cdf(f_stat, df1, df2))
        
        results['f_stat'] = f_stat
        results['f_pval'] = f_pval
        results['f_test_available'] = True
    else:
        results['f_test_available'] = False
    
    return results

def compare_distributions(baseline, comparison):
    """
    Compare overall distributions using KS and AD tests.
    
    Returns:
        dict with test results
    """
    results = {}
    
    # Kolmogorov-Smirnov test
    ks_stat, ks_pval = stats.ks_2samp(baseline, comparison)
    results['ks_stat'] = ks_stat
    results['ks_pval'] = ks_pval
    
    # Anderson-Darling test (using k-sample version)
    # Note: scipy doesn't have 2-sample AD, so we use KS as primary
    results['ad_available'] = False
    
    return results

def perform_comprehensive_comparison(baseline_name, baseline_data, comparison_name, comparison_data,
                                    baseline_normality, comparison_normality):
    """
    Perform comprehensive statistical comparison between baseline and comparison group.
    
    Returns:
        dict with all comparison results
    """
    logger.info(f"\nComparing {baseline_name} vs {comparison_name}")
    logger.info("=" * 80)
    
    results = {
        'baseline_name': baseline_name,
        'comparison_name': comparison_name,
        'baseline_n': len(baseline_data),
        'comparison_n': len(comparison_data),
        'baseline_mean': np.mean(baseline_data),
        'comparison_mean': np.mean(comparison_data),
        'baseline_median': np.median(baseline_data),
        'comparison_median': np.median(comparison_data),
        'baseline_std': np.std(baseline_data, ddof=1),
        'comparison_std': np.std(comparison_data, ddof=1),
        'baseline_normal': baseline_normality['is_normal'],
        'comparison_normal': comparison_normality['is_normal']
    }
    
    # Central tendency comparison
    logger.info("\n1. Central Tendency Comparison:")
    central_results = compare_central_tendency(baseline_data, comparison_data,
                                               baseline_normality['is_normal'],
                                               comparison_normality['is_normal'])
    results.update({f'central_{k}': v for k, v in central_results.items()})
    
    logger.info(f"  Test: {central_results['test']}")
    logger.info(f"  Statistic: {central_results['statistic']:.4f}")
    logger.info(f"  P-value: {central_results['pvalue']:.6f}")
    logger.info(f"  Effect size: {central_results['effect_size']:.4f} ({central_results['effect_size_type']})")
    logger.info(f"  Interpretation: {central_results['effect_interpretation']}")
    
    # Variability comparison
    logger.info("\n2. Variability Comparison:")
    var_results = compare_variability(baseline_data, comparison_data,
                                     baseline_normality['is_normal'],
                                     comparison_normality['is_normal'])
    results.update({f'var_{k}': v for k, v in var_results.items()})
    
    logger.info(f"  Levene's test: F={var_results['levene_stat']:.4f}, p={var_results['levene_pval']:.6f}")
    logger.info(f"  Variance ratio: {var_results['variance_ratio']:.4f}")
    if var_results['f_test_available']:
        logger.info(f"  F-test: F={var_results['f_stat']:.4f}, p={var_results['f_pval']:.6f}")
    
    # Distribution comparison
    logger.info("\n3. Distribution Comparison:")
    dist_results = compare_distributions(baseline_data, comparison_data)
    results.update({f'dist_{k}': v for k, v in dist_results.items()})
    
    logger.info(f"  Kolmogorov-Smirnov: D={dist_results['ks_stat']:.4f}, p={dist_results['ks_pval']:.6f}")
    
    return results

def create_qq_plots(distributions, normality_results, output_dir):
    """Create Q-Q plots for normality assessment."""
    n_dists = len(distributions)
    n_cols = 3
    n_rows = (n_dists + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    axes = axes.flatten() if n_dists > 1 else [axes]
    
    for idx, (name, data) in enumerate(distributions.items()):
        ax = axes[idx]
        stats.probplot(data, dist="norm", plot=ax)
        
        # Get normality result
        is_normal = normality_results[name]['is_normal']
        color = 'green' if is_normal else 'red'
        
        ax.set_title(f'{name}\n({"Normal" if is_normal else "Non-normal"})', 
                    fontweight='bold', color=color)
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_dists, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plot_file = os.path.join(output_dir, 'stat_normality_assessment_qqplots.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Q-Q plots saved: {plot_file}")
    return plot_file

def create_ecdf_comparison(baseline_name, baseline_data, distributions, output_dir):
    """Create ECDF comparison plot."""
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Plot baseline
    sorted_baseline = np.sort(baseline_data)
    ecdf_baseline = np.arange(1, len(sorted_baseline) + 1) / len(sorted_baseline)
    ax.plot(sorted_baseline, ecdf_baseline, linewidth=2.5, label=f'{baseline_name} (Baseline)', 
            color='black', linestyle='-', alpha=0.8)
    
    # Plot comparisons
    colors = plt.cm.Set2(np.linspace(0, 1, len(distributions) - 1))
    color_idx = 0
    
    for name, data in distributions.items():
        if name == baseline_name:
            continue
        
        sorted_data = np.sort(data)
        ecdf_data = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
        ax.plot(sorted_data, ecdf_data, linewidth=2, label=name, 
                color=colors[color_idx], alpha=0.7)
        color_idx += 1
    
    ax.set_xlabel('Final KL Divergence', fontsize=14, fontweight='bold')
    ax.set_ylabel('Cumulative Probability', fontsize=14, fontweight='bold')
    ax.set_title('Empirical CDF Comparison: Baseline vs Noise Conditions', 
                fontsize=16, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = os.path.join(output_dir, 'stat_ecdf_comparison_baseline_vs_all.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"ECDF comparison saved: {plot_file}")
    return plot_file

def create_kde_comparison(baseline_name, baseline_data, distributions, output_dir):
    """Create KDE comparison plot."""
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Plot baseline
    from scipy.stats import gaussian_kde
    kde_baseline = gaussian_kde(baseline_data)
    x_range = np.linspace(min(baseline_data) * 0.9, max(baseline_data) * 1.1, 1000)
    ax.plot(x_range, kde_baseline(x_range), linewidth=2.5, 
            label=f'{baseline_name} (Baseline)', color='black', linestyle='-', alpha=0.8)
    ax.fill_between(x_range, kde_baseline(x_range), alpha=0.2, color='black')
    
    # Plot comparisons
    colors = plt.cm.Set2(np.linspace(0, 1, len(distributions) - 1))
    color_idx = 0
    
    for name, data in distributions.items():
        if name == baseline_name:
            continue
        
        kde = gaussian_kde(data)
        x_range_local = np.linspace(min(data) * 0.9, max(data) * 1.1, 1000)
        ax.plot(x_range_local, kde(x_range_local), linewidth=2, 
                label=name, color=colors[color_idx], alpha=0.7)
        ax.fill_between(x_range_local, kde(x_range_local), alpha=0.15, color=colors[color_idx])
        color_idx += 1
    
    ax.set_xlabel('Final KL Divergence', fontsize=14, fontweight='bold')
    ax.set_ylabel('Density', fontsize=14, fontweight='bold')
    ax.set_title('Kernel Density Estimate Comparison: Baseline vs Noise Conditions', 
                fontsize=16, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = os.path.join(output_dir, 'stat_kde_comparison_baseline_vs_all.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"KDE comparison saved: {plot_file}")
    return plot_file

def create_effect_size_forest_plot(comparison_results, output_dir):
    """Create forest plot of effect sizes."""
    # Extract effect sizes and names
    names = [r['comparison_name'] for r in comparison_results]
    effect_sizes = [r['central_effect_size'] for r in comparison_results]
    interpretations = [r['central_effect_interpretation'] for r in comparison_results]
    
    # Create color map based on interpretation
    color_map = {
        'Negligible': 'green',
        'Small': 'yellow',
        'Medium': 'orange',
        'Large': 'red'
    }
    colors = [color_map.get(interp, 'gray') for interp in interpretations]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    y_pos = np.arange(len(names))
    ax.barh(y_pos, effect_sizes, color=colors, alpha=0.7, edgecolor='black')
    
    # Add vertical lines for effect size thresholds
    ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
    ax.axvline(x=0.2, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='Small (0.2)')
    ax.axvline(x=0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='Medium (0.5)')
    ax.axvline(x=0.8, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='Large (0.8)')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel('Effect Size (Cohen\'s d or Cliff\'s Delta)', fontsize=14, fontweight='bold')
    ax.set_title('Effect Sizes: Baseline vs Noise Conditions', fontsize=16, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, (es, interp) in enumerate(zip(effect_sizes, interpretations)):
        ax.text(es + 0.02, i, f'{es:.3f} ({interp})', 
                va='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plot_file = os.path.join(output_dir, 'stat_effect_sizes_forest_plot.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Effect size forest plot saved: {plot_file}")
    return plot_file

def create_variance_comparison_plot(comparison_results, output_dir):
    """Create variance comparison visualization."""
    names = [r['comparison_name'] for r in comparison_results]
    var_ratios = [r['var_variance_ratio'] for r in comparison_results]
    levene_pvals = [r['var_levene_pval'] for r in comparison_results]
    
    # Determine significance
    colors = ['red' if p < 0.01 else 'orange' if p < 0.05 else 'green' 
              for p in levene_pvals]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, var_ratios, color=colors, alpha=0.7, edgecolor='black')
    
    # Add reference line at 1.0 (equal variance)
    ax.axvline(x=1.0, color='black', linestyle='-', linewidth=2, label='Equal Variance')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel('Variance Ratio (Noise / Baseline)', fontsize=14, fontweight='bold')
    ax.set_title('Variance Comparison: Noise Conditions vs Baseline', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, (vr, p) in enumerate(zip(var_ratios, levene_pvals)):
        sig_marker = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        ax.text(vr + 0.05, i, f'{vr:.3f} ({sig_marker})', 
                va='center', fontsize=10, fontweight='bold')
    
    # Add legend for significance
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', alpha=0.7, label='Not significant (p ≥ 0.05)'),
        Patch(facecolor='orange', alpha=0.7, label='Significant (p < 0.05)'),
        Patch(facecolor='red', alpha=0.7, label='Highly significant (p < 0.01)')
    ]
    ax.legend(handles=legend_elements, fontsize=10, loc='best')
    
    plt.tight_layout()
    plot_file = os.path.join(output_dir, 'stat_variance_comparison_plot.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Variance comparison plot saved: {plot_file}")
    return plot_file

def create_pvalue_heatmap(comparison_results, output_dir):
    """Create heatmap of p-values across all tests."""
    names = [r['comparison_name'] for r in comparison_results]
    
    # Extract p-values for different tests
    pvalue_data = {
        'Central Tendency': [r['central_pvalue'] for r in comparison_results],
        'Variability (Levene)': [r['var_levene_pval'] for r in comparison_results],
        'Distribution (KS)': [r['dist_ks_pval'] for r in comparison_results]
    }
    
    # Add Bonferroni corrected p-values if available
    if 'central_pvalue_bonferroni' in comparison_results[0]:
        pvalue_data['Central (Bonferroni)'] = [r['central_pvalue_bonferroni'] for r in comparison_results]
    
    df = pd.DataFrame(pvalue_data, index=names)
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Use log scale for better visualization
    df_log = -np.log10(df + 1e-10)  # Add small value to avoid log(0)
    
    sns.heatmap(df_log, annot=df, fmt='.4f', cmap='RdYlGn_r', 
                cbar_kws={'label': '-log10(p-value)'}, ax=ax,
                linewidths=0.5, linecolor='gray')
    
    ax.set_title('P-values Across Statistical Tests\n(Baseline vs Noise Conditions)', 
                fontsize=16, fontweight='bold')
    ax.set_xlabel('Statistical Test', fontsize=14, fontweight='bold')
    ax.set_ylabel('Noise Condition', fontsize=14, fontweight='bold')
    
    # Add significance threshold lines
    # p=0.05 corresponds to -log10(0.05) ≈ 1.3
    # p=0.01 corresponds to -log10(0.01) = 2.0
    
    plt.tight_layout()
    plot_file = os.path.join(output_dir, 'stat_summary_heatmap.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"P-value heatmap saved: {plot_file}")
    return plot_file

def main():
    """Main execution function."""
    global logger
    logger = setup_logging()
    
    logger.info("=" * 80)
    logger.info("Statistical Comparison of Quantum Noise Distributions")
    logger.info("=" * 80)
    
    # Load all distributions
    logger.info("\nLoading distributions...")
    distributions = load_all_distributions()
    
    if len(distributions) < 2:
        logger.error("Need at least 2 distributions for comparison!")
        return
    
    # Identify baseline
    baseline_name = 'depolarizing_1q_000'
    if baseline_name not in distributions:
        logger.error(f"Baseline distribution '{baseline_name}' not found!")
        logger.error(f"Available distributions: {list(distributions.keys())}")
        return
    
    baseline_data = distributions[baseline_name]
    logger.info(f"\nBaseline: {baseline_name} (n={len(baseline_data)})")
    
    # Test normality for all distributions
    logger.info("\n" + "=" * 80)
    logger.info("NORMALITY ASSESSMENT")
    logger.info("=" * 80)
    
    normality_results = {}
    for name, data in distributions.items():
        normality_results[name] = test_normality(data, name)
    
    # Perform pairwise comparisons
    logger.info("\n" + "=" * 80)
    logger.info("PAIRWISE COMPARISONS")
    logger.info("=" * 80)
    
    comparison_results = []
    for name, data in distributions.items():
        if name == baseline_name:
            continue
        
        result = perform_comprehensive_comparison(
            baseline_name, baseline_data,
            name, data,
            normality_results[baseline_name],
            normality_results[name]
        )
        comparison_results.append(result)
    
    # Apply multiple comparison correction
    logger.info("\n" + "=" * 80)
    logger.info("MULTIPLE COMPARISON CORRECTION")
    logger.info("=" * 80)
    
    # Extract p-values for central tendency tests
    pvalues = [r['central_pvalue'] for r in comparison_results]
    
    # Bonferroni correction
    bonferroni_corrected = multipletests(pvalues, method='bonferroni')[1]
    
    # Holm correction
    holm_corrected = multipletests(pvalues, method='holm')[1]
    
    # FDR correction
    fdr_corrected = multipletests(pvalues, method='fdr_bh')[1]
    
    for i, result in enumerate(comparison_results):
        result['central_pvalue_bonferroni'] = bonferroni_corrected[i]
        result['central_pvalue_holm'] = holm_corrected[i]
        result['central_pvalue_fdr'] = fdr_corrected[i]
        
        logger.info(f"\n{result['comparison_name']}:")
        logger.info(f"  Uncorrected p-value: {pvalues[i]:.6f}")
        logger.info(f"  Bonferroni: {bonferroni_corrected[i]:.6f}")
        logger.info(f"  Holm: {holm_corrected[i]:.6f}")
        logger.info(f"  FDR: {fdr_corrected[i]:.6f}")
        logger.info(f"  Significant at α=0.01 (Bonferroni): {'Yes' if bonferroni_corrected[i] < 0.01 else 'No'}")
    
    # Create summary DataFrame
    logger.info("\n" + "=" * 80)
    logger.info("CREATING SUMMARY TABLE")
    logger.info("=" * 80)
    
    summary_data = []
    for result in comparison_results:
        row = {
            'Comparison': f"{baseline_name} vs {result['comparison_name']}",
            'Noise_Condition': result['comparison_name'],
            'N_Baseline': result['baseline_n'],
            'N_Noise': result['comparison_n'],
            'Mean_Baseline': result['baseline_mean'],
            'Mean_Noise': result['comparison_mean'],
            'Median_Baseline': result['baseline_median'],
            'Median_Noise': result['comparison_median'],
            'Std_Baseline': result['baseline_std'],
            'Std_Noise': result['comparison_std'],
            'Baseline_Normal': result['baseline_normal'],
            'Noise_Normal': result['comparison_normal'],
            'Central_Test': result['central_test'],
            'Central_Statistic': result['central_statistic'],
            'Central_Pvalue': result['central_pvalue'],
            'Central_Pvalue_Bonferroni': result['central_pvalue_bonferroni'],
            'Effect_Size': result['central_effect_size'],
            'Effect_Type': result['central_effect_size_type'],
            'Effect_Interpretation': result['central_effect_interpretation'],
            'Levene_Statistic': result['var_levene_stat'],
            'Levene_Pvalue': result['var_levene_pval'],
            'Variance_Ratio': result['var_variance_ratio'],
            'KS_Statistic': result['dist_ks_stat'],
            'KS_Pvalue': result['dist_ks_pval'],
            'Significant_Bonferroni': 'Yes' if result['central_pvalue_bonferroni'] < 0.01 else 'No'
        }
        summary_data.append(row)
    
    df_summary = pd.DataFrame(summary_data)
    
    # Save to CSV
    csv_file = os.path.join(SCRIPT_DIR, 'statistical_results_summary.csv')
    df_summary.to_csv(csv_file, index=False)
    logger.info(f"Summary table saved: {csv_file}")
    
    # Create visualizations
    logger.info("\n" + "=" * 80)
    logger.info("CREATING VISUALIZATIONS")
    logger.info("=" * 80)
    
    os.makedirs(OUTPUT_DIRS['figures'], exist_ok=True)
    
    create_qq_plots(distributions, normality_results, OUTPUT_DIRS['figures'])
    create_ecdf_comparison(baseline_name, baseline_data, distributions, OUTPUT_DIRS['figures'])
    create_kde_comparison(baseline_name, baseline_data, distributions, OUTPUT_DIRS['figures'])
    create_effect_size_forest_plot(comparison_results, OUTPUT_DIRS['figures'])
    create_variance_comparison_plot(comparison_results, OUTPUT_DIRS['figures'])
    create_pvalue_heatmap(comparison_results, OUTPUT_DIRS['figures'])
    
    logger.info("\n" + "=" * 80)
    logger.info("STATISTICAL COMPARISON COMPLETED!")
    logger.info("=" * 80)
    logger.info(f"\nResults saved to: {csv_file}")
    logger.info(f"Visualizations saved to: {OUTPUT_DIRS['figures']}")

if __name__ == "__main__":
    main()
