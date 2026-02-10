#!/usr/bin/env python3
"""
Create plots for realistic noise optimization results.
"""

import os
import json
import logging
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

# Import from the main optimization script
import importlib.util
spec = importlib.util.spec_from_file_location("optimization", "01_run_optimization_only.py")
optimization_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(optimization_module)

# Import required functions and variables
CONFIG = optimization_module.CONFIG
OUTPUT_DIRS = optimization_module.OUTPUT_DIRS
get_timestamp = optimization_module.get_timestamp
setup_logging = optimization_module.setup_logging

def find_latest_results():
    """Find the most recent optimization results file."""
    data_dir = OUTPUT_DIRS['data']
    if not os.path.exists(data_dir):
        return None
    
    # Look for JSON files with timestamp pattern (exclude p-values files)
    json_files = [f for f in os.listdir(data_dir) if f.endswith('_optimization_results_all_hardware.json') and not f.startswith('pvalues_')]
    
    if not json_files:
        return None
    
    # Sort by timestamp (newest first)
    json_files.sort(reverse=True)
    latest_file = os.path.join(data_dir, json_files[0])
    
    return latest_file

def find_latest_pvalues():
    """Find the most recent p-values file."""
    data_dir = OUTPUT_DIRS['data']
    if not os.path.exists(data_dir):
        return None
    
    # Look for p-values JSON files
    pvalue_files = [f for f in os.listdir(data_dir) if f.startswith('pvalues_') and f.endswith('.json')]
    
    if not pvalue_files:
        return None
    
    # Sort by timestamp (newest first)
    pvalue_files.sort(reverse=True)
    latest_file = os.path.join(data_dir, pvalue_files[0])
    
    return latest_file

def load_results(results_file):
    """Load optimization results from JSON file."""
    if not os.path.exists(results_file):
        logger.error(f"Results file not found: {results_file}")
        return None
    
    try:
        with open(results_file, 'r') as f:
            loaded_data = json.load(f)
        
        # Handle metadata format
        if 'optimization_results' in loaded_data:
            results = loaded_data['optimization_results']
            metadata = {k: v for k, v in loaded_data.items() if k != 'optimization_results'}
            logger.info(f"Loaded results with metadata: {list(metadata.keys())}")
        else:
            results = loaded_data
            logger.info("Loaded results in legacy format")
        
        logger.info(f"Loaded results for {len(results)} optimizers: {list(results.keys())}")
        return results
        
    except Exception as e:
        logger.error(f"Error loading results from {results_file}: {e}")
        return None

def load_pvalues(pvalues_file):
    """Load p-values from JSON file."""
    if not os.path.exists(pvalues_file):
        logger.error(f"P-values file not found: {pvalues_file}")
        return None
    
    try:
        with open(pvalues_file, 'r') as f:
            pvalues = json.load(f)
        
        logger.info(f"Loaded p-values for {len(pvalues)} optimizers: {list(pvalues.keys())}")
        return pvalues
        
    except Exception as e:
        logger.error(f"Error loading p-values from {pvalues_file}: {e}")
        return None

def create_loss_history_plots(results):
    """Create loss history plots for all optimizers."""
    logger.info("Creating loss history plots...")
    
    # Group results by hardware type
    hardware_groups = defaultdict(list)
    for opt_name, result_data in results.items():
        if result_data.get('success', False) and result_data.get('loss_history'):
            hardware_type = result_data.get('hardware_type', 'unknown')
            hardware_groups[hardware_type].append((opt_name, result_data))
    
    # Create subplots for each hardware type
    n_hardware = len(hardware_groups)
    if n_hardware == 0:
        logger.warning("No valid results found for plotting")
        return
    
    # Create a single subplot for now (simplified)
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    
    for i, (hardware_type, opt_results) in enumerate(hardware_groups.items()):
        
        for j, (opt_name, result_data) in enumerate(opt_results):
            loss_history = result_data['loss_history']
            iterations = range(len(loss_history))
            
            ax.plot(iterations, loss_history, 
                   label=f"{opt_name}", 
                   color=colors[j % len(colors)],
                   linewidth=2, alpha=0.8)
        
        ax.set_xlabel('Iteration')
        ax.set_ylabel('KL Divergence')
        ax.set_title(f'{hardware_type.upper()} Hardware')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add final loss annotation
        for j, (opt_name, result_data) in enumerate(opt_results):
            final_loss = result_data.get('final_loss', 0)
            ax.annotate(f'{final_loss:.4f}', 
                       xy=(len(result_data['loss_history'])-1, final_loss),
                       xytext=(5, 5), textcoords='offset points',
                       fontsize=8, alpha=0.7)
    
    # No need to hide subplots since we're using a single plot
    
    plt.tight_layout()
    
    # Save the plot
    timestamp = get_timestamp()
    plot_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_loss_history_vs_iterations.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Loss history plot saved: {plot_file}")

def create_pvalue_histograms(pvalues):
    """Create p-value histograms for all optimizers."""
    logger.info("Creating p-value histograms...")
    
    if not pvalues:
        logger.warning("No p-values found for plotting")
        return
    
    n_optimizers = len(pvalues)
    
    # Create a single subplot for now (simplified)
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    colors = plt.cm.viridis(np.linspace(0, 1, n_optimizers))
    
    for i, (opt_name, pvalue_list) in enumerate(pvalues.items()):
        
        # Create histogram
        n, bins, patches = ax.hist(pvalue_list, bins=20, alpha=0.7, 
                                  color=colors[i], edgecolor='black', linewidth=0.5)
        
        # Add statistics
        mean_pvalue = np.mean(pvalue_list)
        std_pvalue = np.std(pvalue_list)
        prop_above_05 = np.mean(np.array(pvalue_list) > 0.05)
        
        ax.axvline(mean_pvalue, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_pvalue:.3f}')
        ax.axvline(0.05, color='orange', linestyle='-', linewidth=2, alpha=0.7, label='p=0.05')
        
        ax.set_xlabel('P-value')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{opt_name}\nMean: {mean_pvalue:.3f}, Prop>0.05: {prop_above_05:.3f}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add text box with statistics
        stats_text = f'Mean: {mean_pvalue:.4f}\nStd: {std_pvalue:.4f}\nProp>0.05: {prop_above_05:.3f}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # No need to hide subplots since we're using a single plot
    
    plt.tight_layout()
    
    # Save the plot
    timestamp = get_timestamp()
    plot_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_pvalue_histograms.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"P-value histograms saved: {plot_file}")

def create_hardware_comparison_plot(results, pvalues):
    """Create comparison plots across different hardware types."""
    logger.info("Creating hardware comparison plots...")
    
    if not results or not pvalues:
        logger.warning("No results or p-values found for hardware comparison")
        return
    
    # Extract data for comparison
    hardware_data = {}
    for opt_name, result_data in results.items():
        if result_data.get('success', False):
            hardware_type = result_data.get('hardware_type', 'unknown')
            final_loss = result_data.get('final_loss', 0)
            
            if hardware_type not in hardware_data:
                hardware_data[hardware_type] = {'losses': [], 'pvalues': []}
            
            hardware_data[hardware_type]['losses'].append(final_loss)
            
            # Get corresponding p-values
            if opt_name in pvalues:
                mean_pvalue = np.mean(pvalues[opt_name])
                hardware_data[hardware_type]['pvalues'].append(mean_pvalue)
    
    if not hardware_data:
        logger.warning("No valid hardware data found for comparison")
        return
    
    # Create comparison plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Final losses by hardware type
    hardware_types = list(hardware_data.keys())
    losses_by_hardware = [hardware_data[hw]['losses'] for hw in hardware_types]
    
    bp1 = ax1.boxplot(losses_by_hardware, labels=hardware_types, patch_artist=True)
    ax1.set_ylabel('Final KL Divergence')
    ax1.set_title('Final Loss by Hardware Type')
    # Explicitly set tick positions and labels to avoid dislocated xticklabels
    ax1.set_xticks(list(range(1, len(hardware_types) + 1)))
    ax1.set_xticklabels(hardware_types, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3)
    
    # Color the boxes
    colors = plt.cm.Set3(np.linspace(0, 1, len(hardware_types)))
    for patch, color in zip(bp1['boxes'], colors):
        patch.set_facecolor(color)
    
    # Plot 2: Mean p-values by hardware type
    pvalues_by_hardware = [hardware_data[hw]['pvalues'] for hw in hardware_types]
    
    bp2 = ax2.boxplot(pvalues_by_hardware, labels=hardware_types, patch_artist=True)
    ax2.set_ylabel('Mean P-value')
    ax2.set_title('P-value Distribution by Hardware Type')
    # Explicit tick control to align labels with boxes
    ax2.set_xticks(list(range(1, len(hardware_types) + 1)))
    ax2.set_xticklabels(hardware_types, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0.05, color='red', linestyle='--', alpha=0.7, label='p=0.05')
    ax2.legend()
    
    # Color the boxes
    for patch, color in zip(bp2['boxes'], colors):
        patch.set_facecolor(color)
    
    plt.tight_layout()
    
    # Save the plot
    timestamp = get_timestamp()
    plot_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_hardware_comparison.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Hardware comparison plot saved: {plot_file}")

def create_summary_table(results, pvalues):
    """Create a summary table plot."""
    logger.info("Creating summary table...")
    
    if not results:
        logger.warning("No results found for summary table")
        return
    
    # Prepare data for table
    table_data = []
    for opt_name, result_data in results.items():
        if result_data.get('success', False):
            hardware_type = result_data.get('hardware_type', 'unknown')
            final_loss = result_data.get('final_loss', 0)
            time_taken = result_data.get('time', 0)
            
            # Get p-value statistics
            mean_pvalue = 0
            prop_above_05 = 0
            if opt_name in pvalues:
                mean_pvalue = np.mean(pvalues[opt_name])
                prop_above_05 = np.mean(np.array(pvalues[opt_name]) > 0.05)
            
            table_data.append([
                opt_name,
                hardware_type,
                f"{final_loss:.6f}",
                f"{mean_pvalue:.4f}",
                f"{prop_above_05:.3f}",
                f"{time_taken:.1f}s"
            ])
    
    if not table_data:
        logger.warning("No valid data for summary table")
        return
    
    # Create table plot
    fig, ax = plt.subplots(figsize=(12, len(table_data) * 0.5 + 2))
    ax.axis('tight')
    ax.axis('off')
    
    # Create table
    table = ax.table(cellText=table_data,
                    colLabels=['Optimizer', 'Hardware', 'Final Loss', 'Mean P-value', 'Prop>0.05', 'Time'],
                    cellLoc='center',
                    loc='center')
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Style the table
    for i in range(len(table_data) + 1):
        for j in range(6):
            cell = table[(i, j)]
            if i == 0:  # Header row
                cell.set_facecolor('#40466e')
                cell.set_text_props(weight='bold', color='white')
            else:
                if i % 2 == 0:
                    cell.set_facecolor('#f1f1f2')
                else:
                    cell.set_facecolor('white')
    
    plt.title('Optimization Results Summary', fontsize=16, fontweight='bold', pad=20)
    
    # Save the plot
    timestamp = get_timestamp()
    plot_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_summary_table.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Summary table saved: {plot_file}")

def main():
    """Main execution function."""
    global logger
    
    # Setup logging
    logger = setup_logging()
    
    logger.info("=" * 60)
    logger.info("Creating Plots for Realistic Noise Optimization")
    logger.info("=" * 60)
    
    try:
        # Find and load results
        results_file = find_latest_results()
        if not results_file:
            logger.error("No optimization results found!")
            return
        
        logger.info(f"Loading results from: {results_file}")
        results = load_results(results_file)
        if not results:
            logger.error("Failed to load results!")
            return
        
        # Find and load p-values
        pvalues_file = find_latest_pvalues()
        pvalues = None
        if pvalues_file:
            logger.info(f"Loading p-values from: {pvalues_file}")
            pvalues = load_pvalues(pvalues_file)
        else:
            logger.warning("No p-values file found, creating plots without p-values")
        
        # Create plots
        create_loss_history_plots(results)
        
        if pvalues:
            create_pvalue_histograms(pvalues)
            create_hardware_comparison_plot(results, pvalues)
        
        create_summary_table(results, pvalues)
        
        logger.info("=" * 60)
        logger.info("Plot creation completed successfully!")
        logger.info(f"Plots saved in: {OUTPUT_DIRS['figures']}")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Script failed with error: {e}")
        logger.exception("Full traceback:")
        raise

if __name__ == "__main__":
    main()
