#!/usr/bin/env python3
"""
Create hardware comparison plots using stability investigation data.
- Box plot of final KL divergence across hardware types
- Violin plot of final KL divergence across hardware types
Reproduces the hardware comparison plot but using distributions from multiple runs.
"""

import os
import json
import logging
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

# Setup paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIRS = {
    'data': os.path.join(SCRIPT_DIR, 'optimization_data'),
    'figures': os.path.join(SCRIPT_DIR, 'optimization_figures'),
    'logs': os.path.join(SCRIPT_DIR, 'logs')
}

def setup_logging():
    """Setup logging for the plotting script."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(OUTPUT_DIRS['logs'], f'plotting_hardware_comparison_{timestamp}.log')
    
    logger = logging.getLogger('plotting_hardware_comparison')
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

def find_stability_result_files():
    """Find all stability result files in the data directory."""
    data_dir = OUTPUT_DIRS['data']
    if not os.path.exists(data_dir):
        return []
    
    # Look for files matching the pattern
    files = [f for f in os.listdir(data_dir) if f.startswith('stability_results_') and f.endswith('.json')]
    
    # Return full paths
    return [os.path.join(data_dir, f) for f in files]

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

def order_hardware_types(hardware_types):
    """Order hardware types according to specified order."""
    # Desired order
    desired_order = [
        'depolarizing_1q_000',
        'depolarizing_1q_01',
        'depolarizing_2q_01',
        'readout_only_01',
        'thermal_only_01',
        'ibm_quantum'
    ]
    
    # Create ordered list: first items in desired_order that exist, then any others
    ordered = []
    for hw_type in desired_order:
        if hw_type in hardware_types:
            ordered.append(hw_type)
    
    # Add any remaining hardware types not in desired_order
    for hw_type in hardware_types:
        if hw_type not in ordered:
            ordered.append(hw_type)
    
    return ordered

def collect_hardware_data():
    """Collect final loss data for all hardware types."""
    hardware_data = {}
    
    result_files = find_stability_result_files()
    
    if not result_files:
        logger.error("No stability result files found!")
        logger.error(f"Looking in: {OUTPUT_DIRS['data']}")
        return hardware_data
    
    logger.info(f"Found {len(result_files)} stability result file(s)")
    
    for results_file in result_files:
        logger.info(f"Processing: {os.path.basename(results_file)}")
        
        data = load_stability_results(results_file)
        if data is None:
            continue
        
        hardware_type = data.get('hardware_type', 'unknown')
        final_losses = extract_final_losses(data)
        
        if len(final_losses) > 0:
            hardware_data[hardware_type] = final_losses
            logger.info(f"  Hardware type: {hardware_type}")
            logger.info(f"  Number of runs: {len(final_losses)}")
            logger.info(f"  Final losses range: [{np.min(final_losses):.6f}, {np.max(final_losses):.6f}]")
            logger.info(f"  Mean: {np.mean(final_losses):.6f}, Median: {np.median(final_losses):.6f}")
        else:
            logger.warning(f"  No final losses found for {hardware_type}")
    
    return hardware_data

def create_box_plot(hardware_data, output_dir):
    """Create box plot comparing final KL divergence across hardware types."""
    if not hardware_data:
        logger.warning("No hardware data available for box plot")
        return None
    
    # Prepare data for plotting - order hardware types
    hardware_types = order_hardware_types(list(hardware_data.keys()))
    losses_by_hardware = [hardware_data[hw] for hw in hardware_types]
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    
    # Create box plot
    bp = ax.boxplot(losses_by_hardware, labels=hardware_types, patch_artist=True, 
                    showmeans=True, meanline=True)
    
    # Color the boxes
    colors = plt.cm.Set3(np.linspace(0, 1, len(hardware_types)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # Set median line color to green
    for median in bp['medians']:
        median.set_color('green')
        median.set_linewidth(2)
    
    # Set mean line color to red
    for mean in bp['means']:
        mean.set_color('red')
        mean.set_linewidth(2)
    
    # Style the plot
    ax.set_ylabel('Final KL Divergence', fontsize=14, fontweight='bold')
    ax.set_title('Final KL Divergence by Hardware Type\n(Box Plot - Multiple Runs)', 
                 fontsize=16, fontweight='bold')
    ax.set_xticks(list(range(1, len(hardware_types) + 1)))
    ax.set_xticklabels(hardware_types, rotation=45, ha='right', fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(output_dir, 'hardware_comparison_boxplot.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Box plot saved: {plot_file}")
    return plot_file

def create_violin_plot(hardware_data, output_dir):
    """Create violin plot comparing final KL divergence across hardware types."""
    if not hardware_data:
        logger.warning("No hardware data available for violin plot")
        return None
    
    # Order hardware types
    hardware_types = order_hardware_types(list(hardware_data.keys()))
    
    # Prepare data for plotting (long format for seaborn)
    data_list = []
    for hardware_type in hardware_types:
        losses = hardware_data[hardware_type]
        for loss in losses:
            data_list.append({'Hardware Type': hardware_type, 'Final KL Divergence': loss})
    
    df = pd.DataFrame(data_list)
    
    # Set categorical order for seaborn
    df['Hardware Type'] = pd.Categorical(df['Hardware Type'], categories=hardware_types, ordered=True)
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    
    # Create violin plot
    sns.violinplot(data=df, x='Hardware Type', y='Final KL Divergence', ax=ax, 
                   hue='Hardware Type', palette='Set3', inner='box', cut=0, legend=False)
    
    # Style the plot
    ax.set_ylabel('Final KL Divergence', fontsize=14, fontweight='bold')
    ax.set_xlabel('Hardware Type', fontsize=14, fontweight='bold')
    ax.set_title('Final KL Divergence by Hardware Type\n(Violin Plot - Multiple Runs)', 
                 fontsize=16, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(output_dir, 'hardware_comparison_violinplot.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Violin plot saved: {plot_file}")
    return plot_file

def create_combined_plot(hardware_data, output_dir):
    """Create combined plot with both box and violin plots side by side."""
    if not hardware_data:
        logger.warning("No hardware data available for combined plot")
        return None
    
    # Order hardware types
    hardware_types = order_hardware_types(list(hardware_data.keys()))
    losses_by_hardware = [hardware_data[hw] for hw in hardware_types]
    
    # Prepare data for violin plot (long format for seaborn)
    data_list = []
    for hardware_type in hardware_types:
        losses = hardware_data[hardware_type]
        for loss in losses:
            data_list.append({'Hardware Type': hardware_type, 'Final KL Divergence': loss})
    
    df = pd.DataFrame(data_list)
    
    # Set categorical order for seaborn
    df['Hardware Type'] = pd.Categorical(df['Hardware Type'], categories=hardware_types, ordered=True)
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
    
    # Box plot
    bp = ax1.boxplot(losses_by_hardware, labels=hardware_types, patch_artist=True, 
                     showmeans=True, meanline=True)
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(hardware_types)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # Set median line color to green
    for median in bp['medians']:
        median.set_color('green')
        median.set_linewidth(2)
    
    # Set mean line color to red
    for mean in bp['means']:
        mean.set_color('red')
        mean.set_linewidth(2)
    
    ax1.set_ylabel('Final KL Divergence', fontsize=14, fontweight='bold')
    ax1.set_title('Box Plot', fontsize=14, fontweight='bold')
    ax1.set_xticks(list(range(1, len(hardware_types) + 1)))
    ax1.set_xticklabels(hardware_types, rotation=45, ha='right', fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Violin plot
    sns.violinplot(data=df, x='Hardware Type', y='Final KL Divergence', ax=ax2, 
                   hue='Hardware Type', palette='Set3', inner='box', cut=0, legend=False)
    
    ax2.set_ylabel('Final KL Divergence', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Hardware Type', fontsize=14, fontweight='bold')
    ax2.set_title('Violin Plot', fontsize=14, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add overall title
    fig.suptitle('Final KL Divergence by Hardware Type (Multiple Runs)', 
                 fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(output_dir, 'hardware_comparison_combined.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Combined plot saved: {plot_file}")
    return plot_file

def main():
    """Main execution function."""
    global logger
    logger = setup_logging()
    
    logger.info("=" * 80)
    logger.info("Hardware Comparison Plot Generation (Stability Investigation)")
    logger.info("=" * 80)
    
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIRS['figures'], exist_ok=True)
    
    # Collect data from all hardware types
    hardware_data = collect_hardware_data()
    
    if not hardware_data:
        logger.error("No hardware data collected! Exiting.")
        return
    
    logger.info(f"\nCollected data for {len(hardware_data)} hardware type(s)")
    
    # Create plots
    logger.info("\nCreating plots...")
    create_box_plot(hardware_data, OUTPUT_DIRS['figures'])
    create_violin_plot(hardware_data, OUTPUT_DIRS['figures'])
    create_combined_plot(hardware_data, OUTPUT_DIRS['figures'])
    
    logger.info("\n" + "=" * 80)
    logger.info("Hardware comparison plot generation completed!")
    logger.info(f"Plots saved in: {OUTPUT_DIRS['figures']}")
    logger.info("=" * 80)

if __name__ == "__main__":
    main()

