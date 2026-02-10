#!/usr/bin/env python3
"""
Create plots for optimization results and p-values.
"""

import matplotlib.pyplot as plt
import numpy as np
import json
import os
from datetime import datetime
from run_optimization_only import load_latest_results, setup_logging, OUTPUT_DIRS
import run_optimization_only

# Initialize logger
run_optimization_only.logger = setup_logging()

def get_timestamp():
    """Generate a timestamp string for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def get_plot_style(num_series):
    """Get adaptive plot styles based on number of series."""
    # Define colors
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
              '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    # Define line styles
    line_styles = ['-', '--', '-.', ':', '-', '--', '-.', ':', '-', '--']
    
    # Define markers
    markers = ['o', 's', '^', 'v', 'D', 'p', '*', 'h', 'H', '8']
    
    # Define line widths (adaptive to number of series)
    if num_series <= 3:
        line_widths = [2.5, 2.5, 2.5]
    elif num_series <= 5:
        line_widths = [2.0, 2.0, 2.0, 2.0, 2.0]
    else:
        line_widths = [1.5] * num_series
    
    # Define marker sizes (adaptive to number of series)
    if num_series <= 3:
        marker_sizes = [8, 8, 8]
    elif num_series <= 5:
        marker_sizes = [7, 7, 7, 7, 7]
    else:
        marker_sizes = [6] * num_series
    
    return colors, line_styles, markers, line_widths, marker_sizes

def create_loss_history_plot(results, timestamp):
    """Create KL divergence loss history plot."""
    plt.figure(figsize=(12, 8))
    
    # Get adaptive styles
    num_series = len([k for k, v in results.items() if v.get('success', False) and 'loss_history' in v])
    colors, line_styles, markers, line_widths, marker_sizes = get_plot_style(num_series)
    
    style_idx = 0
    for opt_name, opt_data in results.items():
        if not opt_data.get('success', False) or 'loss_history' not in opt_data:
            continue
            
        loss_history = opt_data['loss_history']
        iterations = range(len(loss_history))
        
        # Create label with noise level
        noise_level = opt_data.get('noise_level', 0.0)
        label = f"{opt_data['optimizer']} (noise={noise_level:.1f})"
        
        plt.plot(iterations, loss_history, 
                color=colors[style_idx % len(colors)],
                linestyle=line_styles[style_idx % len(line_styles)],
                marker=markers[style_idx % len(markers)],
                linewidth=line_widths[style_idx % len(line_widths)],
                markersize=marker_sizes[style_idx % len(marker_sizes)],
                label=label,
                alpha=0.8,
                markevery=max(1, len(iterations)//10))  # Show markers every 10% of points
        
        style_idx += 1
    
    plt.xlabel('Iteration', fontsize=14)
    plt.ylabel('KL Divergence', fontsize=14)
    plt.title('KL Divergence Loss History vs Iterations', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12, loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the plot with timestamp
    plot_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_loss_history_vs_iterations.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    # plt.savefig(plot_file.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')  # Commented for later
    plt.close()
    
    print(f"✓ Loss history plot saved: {plot_file}")
    return plot_file

def create_individual_pvalue_histogram(opt_name, pvalues, timestamp):
    """Create individual p-value histogram for one optimizer."""
    plt.figure(figsize=(12, 8))
    
    # Convert optimizer name to display format
    if 'noise_' in opt_name:
        parts = opt_name.split('_')
        optimizer = parts[0]
        noise_level = float(parts[-1])
        title_label = f"{optimizer} (noise={noise_level:.1f})"
        filename_label = f"{optimizer}_noise_{noise_level:.1f}"
    else:
        title_label = opt_name
        filename_label = opt_name.replace('_', '-')
    
    # Calculate statistics
    mean_pval = np.mean(pvalues)
    std_pval = np.std(pvalues)
    prop_above_05 = np.mean(np.array(pvalues) > 0.05)
    median_pval = np.median(pvalues)
    max_pval = np.max(pvalues)
    min_pval = np.min(pvalues)
    
    # Check if all p-values are very small (< 0.01)
    all_small = max_pval < 0.01
    
    # Create subplots for different views
    if all_small:
        # Create two subplots: linear and log scale
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Top plot: Linear scale with custom bins for small values
        # Create bins that focus on the small value range
        if max_pval < 0.001:
            bins = np.logspace(np.log10(min_pval * 0.5), np.log10(max_pval * 2), 30)
        else:
            bins = np.linspace(0, max(max_pval * 1.1, 0.01), 30)
        
        n, bins, patches = ax1.hist(pvalues, bins=bins, alpha=0.7, 
                                   color='#1f77b4', edgecolor='black', linewidth=0.5,
                                   density=True)
        
        ax1.axvline(x=0.05, color='red', linestyle='--', linewidth=2, 
                    label='Significance level (0.05)', alpha=0.8)
        ax1.axvline(x=mean_pval, color='black', linestyle='-', linewidth=2,
                    label=f'Mean ({mean_pval:.6f})', alpha=0.8)
        ax1.axvline(x=median_pval, color='green', linestyle=':', linewidth=2,
                    label=f'Median ({median_pval:.6f})', alpha=0.8)
        
        ax1.set_xlabel('P-value (Linear Scale)', fontsize=12)
        ax1.set_ylabel('Density', fontsize=12)
        ax1.set_title(f'P-value Distribution: {title_label} - Linear Scale', fontsize=13, fontweight='bold')
        ax1.legend(fontsize=10, loc='best')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, max(max_pval * 1.1, 0.01))
        
        # Bottom plot: Log scale
        # Use log bins for better visualization of small values
        log_bins = np.logspace(np.log10(max(min_pval, 1e-6)), np.log10(max(max_pval, 1e-4)), 30)
        n2, bins2, patches2 = ax2.hist(pvalues, bins=log_bins, alpha=0.7, 
                                      color='#ff7f0e', edgecolor='black', linewidth=0.5,
                                      density=True)
        
        ax2.axvline(x=0.05, color='red', linestyle='--', linewidth=2, 
                    label='Significance level (0.05)', alpha=0.8)
        ax2.axvline(x=mean_pval, color='black', linestyle='-', linewidth=2,
                    label=f'Mean ({mean_pval:.6f})', alpha=0.8)
        ax2.axvline(x=median_pval, color='green', linestyle=':', linewidth=2,
                    label=f'Median ({median_pval:.6f})', alpha=0.8)
        
        ax2.set_xlabel('P-value (Log Scale)', fontsize=12)
        ax2.set_ylabel('Density', fontsize=12)
        ax2.set_title(f'P-value Distribution: {title_label} - Log Scale', fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10, loc='best')
        ax2.grid(True, alpha=0.3)
        ax2.set_xscale('log')
        ax2.set_xlim(max(min_pval * 0.5, 1e-6), max(max_pval * 2, 1e-4))
        
        # Add statistics text box
        stats_text = (f"n = {len(pvalues)}\n"
                      f"Mean = {mean_pval:.6f}\n"
                      f"Std = {std_pval:.6f}\n"
                      f"Median = {median_pval:.6f}\n"
                      f"Min = {min_pval:.6f}\n"
                      f"Max = {max_pval:.6f}\n"
                      f"Prop > 0.05 = {prop_above_05:.1%}")
        
        ax1.text(0.02, 0.98, stats_text, 
                transform=ax1.transAxes, fontsize=10,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))
        
        plt.suptitle(f'P-value Distribution: {title_label}\n(500 KS2D tests, 300 shots each)', 
                     fontsize=14, fontweight='bold', y=0.95)
        
    else:
        # Standard histogram for normal p-value ranges
        n, bins, patches = plt.hist(pvalues, bins=20, alpha=0.7, 
                                  color='#1f77b4', edgecolor='black', linewidth=0.5,
                                  density=True)
        
        plt.axvline(x=0.05, color='red', linestyle='--', linewidth=2, 
                    label='Significance level (0.05)', alpha=0.8)
        plt.axvline(x=mean_pval, color='black', linestyle='-', linewidth=2,
                    label=f'Mean ({mean_pval:.3f})', alpha=0.8)
        plt.axvline(x=median_pval, color='green', linestyle=':', linewidth=2,
                    label=f'Median ({median_pval:.3f})', alpha=0.8)
        
        # Add statistics text box
        stats_text = (f"n = {len(pvalues)}\n"
                      f"Mean = {mean_pval:.3f}\n"
                      f"Std = {std_pval:.3f}\n"
                      f"Median = {median_pval:.3f}\n"
                      f"Prop > 0.05 = {prop_above_05:.1%}")
        
        plt.text(0.02, 0.98, stats_text, 
                transform=plt.gca().transAxes, fontsize=11,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))
        
        plt.xlabel('P-value', fontsize=14)
        plt.ylabel('Density', fontsize=14)
        plt.title(f'P-value Distribution: {title_label}\n(500 KS2D tests, 300 shots each)', 
                  fontsize=14, fontweight='bold')
        plt.legend(fontsize=11, loc='best')
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 1)
    
    plt.tight_layout()
    
    # Save the plot with timestamp
    plot_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_pvalue_histogram_{filename_label}.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    # plt.savefig(plot_file.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')  # Commented for later
    plt.close()
    
    print(f"✓ P-value histogram saved: {plot_file}")
    return plot_file

def create_all_pvalue_histograms(pvalues_data, timestamp):
    """Create individual p-value histograms for each optimizer."""
    plot_files = []
    
    for opt_name, pvalues in pvalues_data.items():
        try:
            plot_file = create_individual_pvalue_histogram(opt_name, pvalues, timestamp)
            plot_files.append(plot_file)
        except Exception as e:
            print(f"❌ Error creating histogram for {opt_name}: {e}")
    
    return plot_files

def main():
    """Main function to create plots."""
    print("="*80)
    print("CREATING OPTIMIZATION PLOTS")
    print("="*80)
    
    # Generate timestamp for all plots
    timestamp = get_timestamp()
    print(f"Using timestamp: {timestamp}")
    
    # Load latest optimization results
    print("Loading optimization results...")
    results = load_latest_results()
    
    if not results:
        print("❌ No optimization results found!")
        return
    
    print(f"✓ Loaded results for {len(results)} optimizers")
    
    # Create loss history plot
    print("\nCreating loss history plot...")
    try:
        loss_plot = create_loss_history_plot(results, timestamp)
        print(f"✓ Loss history plot created successfully")
    except Exception as e:
        print(f"❌ Error creating loss history plot: {e}")
        loss_plot = None
    
    # Find and load latest p-values
    print("\nLoading p-values...")
    data_dir = OUTPUT_DIRS['data']
    pvalue_files = [f for f in os.listdir(data_dir) if f.startswith('pvalues_') and f.endswith('.json')]
    
    if not pvalue_files:
        print("❌ No p-value files found!")
        return
    
    # Get the latest p-value file
    pvalue_files.sort(reverse=True)
    latest_pvalue_file = os.path.join(data_dir, pvalue_files[0])
    
    print(f"Loading p-values from: {latest_pvalue_file}")
    
    with open(latest_pvalue_file, 'r') as f:
        pvalues_data = json.load(f)
    
    print(f"✓ Loaded p-values for {len(pvalues_data)} optimizers")
    
    # Create individual p-value histograms
    print("\nCreating individual p-value histograms...")
    try:
        pvalue_plots = create_all_pvalue_histograms(pvalues_data, timestamp)
        print(f"✓ Created {len(pvalue_plots)} individual p-value histograms")
    except Exception as e:
        print(f"❌ Error creating p-value histograms: {e}")
        pvalue_plots = []
    
    print("\n" + "="*80)
    print("PLOT CREATION SUMMARY")
    print("="*80)
    print(f"Timestamp: {timestamp}")
    print(f"Optimization results: {len(results)} optimizers")
    print(f"P-value results: {len(pvalues_data)} optimizers")
    print(f"Loss history plot: {'✓' if loss_plot else '❌'}")
    print(f"Individual p-value histograms: {len(pvalue_plots)} created")
    print(f"Figures saved in: {OUTPUT_DIRS['figures']}")
    print("="*80)

if __name__ == "__main__":
    main()