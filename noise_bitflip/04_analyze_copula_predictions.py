#!/usr/bin/env python3
"""
Analyze and visualize copula predictions from quantum circuit models.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
import os
from datetime import datetime
from run_optimization_only import OUTPUT_DIRS, load_latest_results, load_data, QC_prediction
import run_optimization_only

# Initialize logger
run_optimization_only.logger = run_optimization_only.setup_logging()

def generate_copula_predictions(optimal_params, noise_level=0.0, shots=2263):
    """Generate copula predictions using the quantum circuit."""
    print(f"Generating copula predictions for noise level: {noise_level}")
    
    # Generate quantum circuit predictions
    u_values, v_values = QC_prediction(optimal_params, shots=shots, error_rate=noise_level)
    
    return u_values, v_values

def analyze_copula_correlations():
    """Analyze copula correlations for all noise levels."""
    print("\n" + "="*80)
    print("COPULA CORRELATION ANALYSIS")
    print("="*80)
    
    # Load latest results
    results = load_latest_results()
    
    # Load empirical data for comparison
    print("Loading empirical data...")
    load_data()
    
    # Get empirical copula data
    empirical_u = run_optimization_only.u_aapl
    empirical_v = run_optimization_only.v_msft
    
    print(f"Empirical data: {len(empirical_u)} points")
    
    # Calculate empirical correlations
    empirical_pearson = pearsonr(empirical_u, empirical_v)[0]
    empirical_spearman = spearmanr(empirical_u, empirical_v)[0]
    
    print(f"Empirical correlations:")
    print(f"  Pearson:  {empirical_pearson:.4f}")
    print(f"  Spearman: {empirical_spearman:.4f}")
    
    # Analyze correlations for each noise level
    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    correlations_data = {}
    
    print(f"\nAnalyzing quantum circuit correlations:")
    print("-" * 60)
    
    for noise_level in noise_levels:
        print(f"Processing noise level: {noise_level:.1f}")
        
        # Find the corresponding result
        result_key = None
        for key in results.keys():
            if f'noise_{noise_level:.1f}' in key:
                result_key = key
                break
        
        if not result_key:
            print(f"  ❌ No results found for noise level {noise_level}")
            continue
        
        result = results[result_key]
        optimal_params = result['final_params']
        
        # Generate copula predictions
        u_values, v_values = generate_copula_predictions(optimal_params, noise_level, shots=2263)
        
        # Calculate correlations
        pearson_corr = pearsonr(u_values, v_values)[0]
        spearman_corr = spearmanr(u_values, v_values)[0]
        
        correlations_data[noise_level] = {
            'u_values': u_values,
            'v_values': v_values,
            'pearson': pearson_corr,
            'spearman': spearman_corr
        }
        
        print(f"  ✓ Pearson: {pearson_corr:.4f}, Spearman: {spearman_corr:.4f}")
    
    return correlations_data, empirical_u, empirical_v, empirical_pearson, empirical_spearman

def create_individual_copula_plots(correlations_data, empirical_u, empirical_v, empirical_pearson, empirical_spearman):
    """Create individual copula plots for each noise level."""
    print("\n" + "="*80)
    print("CREATING INDIVIDUAL COPULA PLOTS")
    print("="*80)
    
    # Generate timestamp for filenames
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    noise_levels = sorted(correlations_data.keys())
    
    for noise_level in noise_levels:
        print(f"Creating plot for noise level: {noise_level:.1f}")
        
        data = correlations_data[noise_level]
        
        # Create individual plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Scatter plot
        ax1.scatter(data['u_values'], data['v_values'], alpha=0.6, s=2, color='blue', label='Quantum Circuit')
        ax1.scatter(empirical_u, empirical_v, alpha=0.3, s=1, color='red', label='Empirical')
        
        # Add correlation text
        ax1.text(0.05, 0.95, f"QC Pearson: {data['pearson']:.3f}\nQC Spearman: {data['spearman']:.3f}\nEmpirical Pearson: {empirical_pearson:.3f}\nEmpirical Spearman: {empirical_spearman:.3f}", 
                transform=ax1.transAxes, fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        
        ax1.set_xlabel('U (AAPL)', fontsize=12)
        ax1.set_ylabel('V (MSFT)', fontsize=12)
        ax1.set_title(f'Copula Predictions - Noise Level: {noise_level:.1f}', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.set_aspect('equal')
        ax1.legend()
        
        # Plot 2: 2D Histogram
        ax2.hist2d(data['u_values'], data['v_values'], bins=50, cmap='Blues', alpha=0.8)
        
        # Add correlation text
        ax2.text(0.05, 0.95, f"Noise Level: {noise_level:.1f}\nPearson: {data['pearson']:.3f}\nSpearman: {data['spearman']:.3f}", 
                transform=ax2.transAxes, fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        
        ax2.set_xlabel('U (AAPL)', fontsize=12)
        ax2.set_ylabel('V (MSFT)', fontsize=12)
        ax2.set_title(f'Density Plot - Noise Level: {noise_level:.1f}', fontsize=14, fontweight='bold')
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.set_aspect('equal')
        
        plt.tight_layout()
        
        # Save individual plot with timestamp
        plot_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_copula_predictions_noise_{noise_level:.1f}.pdf')
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Saved: {plot_file}")
    
    print(f"✓ Created {len(noise_levels)} individual copula plots")

def create_copula_visualizations(correlations_data, empirical_u, empirical_v, empirical_pearson, empirical_spearman):
    """Create comprehensive visualizations of copula predictions."""
    print("\n" + "="*80)
    print("CREATING COPULA VISUALIZATIONS")
    print("="*80)
    
    # Generate timestamp for filenames
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    noise_levels = sorted(correlations_data.keys())
    
    # Create individual plots first
    create_individual_copula_plots(correlations_data, empirical_u, empirical_v, empirical_pearson, empirical_spearman)
    
    # 2. Create correlation evolution plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Extract correlation values
    pearson_values = [correlations_data[noise]['pearson'] for noise in noise_levels]
    spearman_values = [correlations_data[noise]['spearman'] for noise in noise_levels]
    
    # Plot Pearson correlations
    ax1.plot(noise_levels, pearson_values, 'o-', linewidth=2, markersize=8, color='blue', label='Quantum Circuit')
    ax1.axhline(y=empirical_pearson, color='red', linestyle='--', linewidth=2, label=f'Empirical ({empirical_pearson:.3f})')
    ax1.set_xlabel('Noise Level')
    ax1.set_ylabel('Pearson Correlation')
    ax1.set_title('Pearson Correlation vs Noise Level')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(min(pearson_values + [empirical_pearson]) - 0.1, max(pearson_values + [empirical_pearson]) + 0.1)
    
    # Plot Spearman correlations
    ax2.plot(noise_levels, spearman_values, 's-', linewidth=2, markersize=8, color='green', label='Quantum Circuit')
    ax2.axhline(y=empirical_spearman, color='red', linestyle='--', linewidth=2, label=f'Empirical ({empirical_spearman:.3f})')
    ax2.set_xlabel('Noise Level')
    ax2.set_ylabel('Spearman Correlation')
    ax2.set_title('Spearman Correlation vs Noise Level')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(min(spearman_values + [empirical_spearman]) - 0.1, max(spearman_values + [empirical_spearman]) + 0.1)
    
    plt.tight_layout()
    
    # Save the correlation evolution plot with timestamp
    correlation_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_copula_correlation_evolution.pdf')
    plt.savefig(correlation_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Correlation evolution plot saved: {correlation_file}")
    
    # 3. Create density plots for key noise levels
    key_noise_levels = [0.0, 0.2, 0.5, 0.8, 1.0]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # Add empirical data plot
    ax_emp = axes[0]
    ax_emp.scatter(empirical_u, empirical_v, alpha=0.6, s=1, color='red')
    ax_emp.set_xlabel('U (AAPL)')
    ax_emp.set_ylabel('V (MSFT)')
    ax_emp.set_title(f'Empirical Data\nPearson: {empirical_pearson:.3f}, Spearman: {empirical_spearman:.3f}')
    ax_emp.grid(True, alpha=0.3)
    ax_emp.set_xlim(0, 1)
    ax_emp.set_ylim(0, 1)
    ax_emp.set_aspect('equal')
    
    # Add quantum circuit plots
    for idx, noise_level in enumerate(key_noise_levels):
        ax = axes[idx + 1]
        data = correlations_data[noise_level]
        
        # Create 2D histogram
        ax.hist2d(data['u_values'], data['v_values'], bins=50, cmap='Blues', alpha=0.8)
        
        # Add correlation text
        ax.text(0.05, 0.95, f"Noise: {noise_level:.1f}\nPearson: {data['pearson']:.3f}\nSpearman: {data['spearman']:.3f}", 
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.set_xlabel('U (AAPL)')
        ax.set_ylabel('V (MSFT)')
        ax.set_title(f'Quantum Circuit - Noise: {noise_level:.1f}')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
    
    plt.tight_layout()
    
    # Save the density plots with timestamp
    density_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_copula_density_comparison.pdf')
    plt.savefig(density_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Copula density comparison saved: {density_file}")
    
    return correlation_file, density_file

def create_correlation_summary_table(correlations_data, empirical_pearson, empirical_spearman):
    """Create a summary table of correlations."""
    print("\n" + "="*80)
    print("CORRELATION SUMMARY TABLE")
    print("="*80)
    
    noise_levels = sorted(correlations_data.keys())
    
    print(f"{'Noise':>6} | {'Pearson':>8} | {'Spearman':>9} | {'Pearson Diff':>12} | {'Spearman Diff':>13}")
    print("-" * 70)
    
    # Add empirical row
    print(f"{'Empirical':>6} | {empirical_pearson:>8.4f} | {empirical_spearman:>9.4f} | {'(baseline)':>12} | {'(baseline)':>13}")
    
    for noise_level in noise_levels:
        data = correlations_data[noise_level]
        pearson_diff = data['pearson'] - empirical_pearson
        spearman_diff = data['spearman'] - empirical_spearman
        
        print(f"{noise_level:>6.1f} | {data['pearson']:>8.4f} | {data['spearman']:>9.4f} | {pearson_diff:>+12.4f} | {spearman_diff:>+13.4f}")
    
    # Find best matches
    best_pearson_noise = min(noise_levels, key=lambda n: abs(correlations_data[n]['pearson'] - empirical_pearson))
    best_spearman_noise = min(noise_levels, key=lambda n: abs(correlations_data[n]['spearman'] - empirical_spearman))
    
    print(f"\nBest Pearson match: Noise {best_pearson_noise:.1f} (diff: {abs(correlations_data[best_pearson_noise]['pearson'] - empirical_pearson):.4f})")
    print(f"Best Spearman match: Noise {best_spearman_noise:.1f} (diff: {abs(correlations_data[best_spearman_noise]['spearman'] - empirical_spearman):.4f})")

def main():
    """Main analysis function."""
    print("="*80)
    print("COPULA PREDICTION ANALYSIS")
    print("="*80)
    
    # Analyze copula correlations
    correlations_data, empirical_u, empirical_v, empirical_pearson, empirical_spearman = analyze_copula_correlations()
    
    # Create visualizations
    create_copula_visualizations(correlations_data, empirical_u, empirical_v, empirical_pearson, empirical_spearman)
    
    # Create summary table
    create_correlation_summary_table(correlations_data, empirical_pearson, empirical_spearman)
    
    print("\n" + "="*80)
    print("COPULA ANALYSIS COMPLETE")
    print("="*80)
    print("Generated files:")
    print("- YYYYMMDD_HHMMSS_copula_predictions_noise_X.X.pdf: Individual plots for each noise level (11 files)")
    print("- YYYYMMDD_HHMMSS_copula_correlation_evolution.pdf: Correlation evolution with noise")
    print("- YYYYMMDD_HHMMSS_copula_density_comparison.pdf: Density comparison with empirical data")
    print("\nKey insights:")
    print("1. Shows how quantum circuit models the copula dependency structure")
    print("2. Reveals which noise levels best match empirical correlations")
    print("3. Demonstrates the impact of noise on copula modeling quality")
    print("4. Provides visual comparison between quantum and empirical copulas")

if __name__ == "__main__":
    main()
