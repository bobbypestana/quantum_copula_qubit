#!/usr/bin/env python3
"""
Enhanced Plotting Script for Realistic Noise Optimization
Creates comprehensive visualizations with adaptive styling and individual plots
Based on the working noise_bitflip version
"""

import os
import sys
import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import importlib.util
import logging

# Set up paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIRS = {
    'data': os.path.join(SCRIPT_DIR, 'optimization_data'),
    'figures': os.path.join(SCRIPT_DIR, 'optimization_figures'),
    'logs': os.path.join(SCRIPT_DIR, 'logs')
}

def setup_logging():
    """Set up logging for the plotting script."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(OUTPUT_DIRS['logs'], f'plotting_{timestamp}.log')
    
    logger = logging.getLogger('plotting')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger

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

def find_latest_results():
    """Find the latest optimization results file."""
    logger = logging.getLogger('plotting')
    
    # Look for the main optimization results file
    pattern = "_optimization_results_all_hardware.json"
    files = [f for f in os.listdir(OUTPUT_DIRS['data']) if f.endswith(pattern)]
    
    if not files:
        logger.error(f"No optimization results found in {OUTPUT_DIRS['data']}")
        return None
    
    # Sort by modification time and get the latest
    files.sort(key=lambda x: os.path.getmtime(os.path.join(OUTPUT_DIRS['data'], x)), reverse=True)
    latest_file = files[0]
    
    logger.info(f"Using results file: {latest_file}")
    return os.path.join(OUTPUT_DIRS['data'], latest_file)

def load_optimization_module():
    """Dynamically load the optimization module."""
    logger = logging.getLogger('plotting')
    
    try:
        # Import the optimization module dynamically
        spec = importlib.util.spec_from_file_location(
            "optimization_module", 
            os.path.join(SCRIPT_DIR, "01_run_optimization_only.py")
        )
        optimization_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(optimization_module)
        
        # Initialize logger in the optimization module
        optimization_module.logger = logger
        
        # Load data
        optimization_module.load_data()
        
        logger.info("Successfully loaded optimization module")
        return optimization_module
        
    except Exception as e:
        logger.error(f"Failed to load optimization module: {e}")
        return None

def create_loss_history_plot(results_data, timestamp):
    """Create enhanced loss history plot with adaptive styling."""
    logger = logging.getLogger('plotting')
    logger.info("Creating enhanced loss history plot...")
    
    # Extract optimization results
    if 'optimization_results' in results_data:
        results_dict = results_data['optimization_results']
    else:
        results_dict = results_data
    
    hardware_types = list(results_dict.keys())
    num_series = len(hardware_types)
    
    # Get adaptive styling
    colors, line_styles, markers, line_widths, marker_sizes = get_plot_style(num_series)
    
    plt.figure(figsize=(12, 8))
    
    for i, hardware_type in enumerate(hardware_types):
        if 'loss_history' in results_dict[hardware_type]:
            loss_history = results_dict[hardware_type]['loss_history']
            
            if isinstance(loss_history, list) and len(loss_history) > 0:
                # Create smoother lines using interpolation
                x_original = np.arange(len(loss_history))
                x_smooth = np.linspace(0, len(loss_history)-1, len(loss_history)*3)  # 3x more points
                y_smooth = np.interp(x_smooth, x_original, loss_history)
                
                plt.plot(y_smooth, 
                        color=colors[i % len(colors)],
                        linestyle=line_styles[i % len(line_styles)],
                        linewidth=line_widths[i % len(line_widths)],
                        label=f'{hardware_type} (Final: {loss_history[-1]:.6f})',
                        alpha=0.8)
            else:
                logger.warning(f"Invalid loss_history for {hardware_type}: {type(loss_history)}")
    
    plt.xlabel('Iteration', fontsize=14, fontweight='bold')
    plt.ylabel('KL Divergence Loss', fontsize=14, fontweight='bold')
    plt.title('Optimization Loss History', fontsize=16, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    plt.tight_layout()
    
    # Save plot
    plot_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_enhanced_loss_history.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    logger.info(f"Saved enhanced loss history plot: {plot_file}")
    
    plt.close()
    return plot_file

def create_individual_pvalue_histogram(hardware_type, pvalues, timestamp):
    """Create individual p-value histogram for a specific hardware type."""
    logger = logging.getLogger('plotting')
    
    if not pvalues or len(pvalues) == 0:
        logger.warning(f"No p-values available for {hardware_type}")
        return None
    
    plt.figure(figsize=(10, 6))
    
    # Create histogram
    n, bins, patches = plt.hist(pvalues, bins=20, alpha=0.7, color='skyblue', 
                               edgecolor='black', density=True)
    
    # Calculate statistics
    mean_pval = np.mean(pvalues)
    std_pval = np.std(pvalues)
    median_pval = np.median(pvalues)
    prop_above_05 = np.mean(np.array(pvalues) > 0.05)
    
    # Add reference lines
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
    plt.title(f'P-value Distribution: {hardware_type}\n(KS2D tests)', 
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1)
    
    plt.tight_layout()
    
    # Save the plot with timestamp
    plot_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_pvalue_histogram_{hardware_type}.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    logger.info(f"Saved p-value histogram for {hardware_type}: {plot_file}")
    plt.close()
    
    return plot_file

def create_all_pvalue_histograms(pvalues_data, timestamp):
    """Create individual p-value histograms for each hardware type."""
    logger = logging.getLogger('plotting')
    logger.info("Creating individual p-value histograms...")
    
    plot_files = []
    
    for hardware_type, pvalues in pvalues_data.items():
        try:
            plot_file = create_individual_pvalue_histogram(hardware_type, pvalues, timestamp)
            if plot_file:
                plot_files.append(plot_file)
        except Exception as e:
            logger.error(f"Error creating histogram for {hardware_type}: {e}")
    
    return plot_files

def create_individual_qc_prediction_plots(results_data, optimization_module, timestamp):
    """Create individual QC prediction plots for each hardware type."""
    logger = logging.getLogger('plotting')
    logger.info("Creating individual QC prediction plots...")
    
    # Extract optimization results
    if 'optimization_results' in results_data:
        results_dict = results_data['optimization_results']
    else:
        results_dict = results_data
    
    hardware_types = list(results_dict.keys())
    plot_files = []
    
    for hardware_type in hardware_types:
        if 'final_params' in results_dict[hardware_type]:
            try:
                # Get final parameters
                final_params = results_dict[hardware_type]['final_params']
                
                # Extract the actual hardware type (remove SPSA_ prefix if present)
                actual_hardware_type = hardware_type.replace('SPSA_', '') if hardware_type.startswith('SPSA_') else hardware_type
                
                # Get empirical data first to know the target size
                empirical_aapl = np.array(optimization_module.u_aapl)
                empirical_msft = np.array(optimization_module.v_msft)
                target_size = len(empirical_aapl)
                
                # Calculate shots needed to get approximately the same number of points
                # QC_prediction generates 8 * shots points (2^3 qubits = 8 states per shot)
                shots_needed = max(1, target_size // 8)
                
                # Generate quantum data using the optimization module's method
                quantum_data = optimization_module.QC_prediction(final_params, shots=shots_needed, device_type=actual_hardware_type)
                
                if quantum_data is not None and len(quantum_data) > 0:
                    # Extract quantum data (QC_prediction returns (u, v) tuple)
                    qc_aapl = np.array(quantum_data[0])  # u values
                    qc_msft = np.array(quantum_data[1])  # v values
                    
                    # Ensure same size (truncate quantum data to match empirical size)
                    if len(qc_aapl) > target_size:
                        qc_aapl = qc_aapl[:target_size]
                        qc_msft = qc_msft[:target_size]
                    elif len(qc_aapl) < target_size:
                        # If we don't have enough quantum data, repeat the last values
                        repeat_factor = target_size // len(qc_aapl) + 1
                        qc_aapl = np.tile(qc_aapl, repeat_factor)[:target_size]
                        qc_msft = np.tile(qc_msft, repeat_factor)[:target_size]
                    
                    # Calculate Pearson correlations
                    empirical_corr = np.corrcoef(empirical_aapl, empirical_msft)[0, 1]
                    quantum_corr = np.corrcoef(qc_aapl, qc_msft)[0, 1]
                    
                    # Create plot
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
                    
                    # Empirical data plot
                    ax1.scatter(empirical_aapl, empirical_msft, alpha=0.6, s=20, color='blue', label='Empirical')
                    ax1.set_xlabel('AAPL (Empirical)', fontsize=12, fontweight='bold')
                    ax1.set_ylabel('MSFT (Empirical)', fontsize=12, fontweight='bold')
                    ax1.set_title(f'Empirical Data - {hardware_type}\nPearson r = {empirical_corr:.4f}', 
                                fontsize=14, fontweight='bold')
                    ax1.grid(True, alpha=0.3)
                    ax1.legend()
                    
                    # Quantum data plot
                    ax2.scatter(qc_aapl, qc_msft, alpha=0.6, s=20, color='red', label='Quantum')
                    ax2.set_xlabel('AAPL (Quantum)', fontsize=12, fontweight='bold')
                    ax2.set_ylabel('MSFT (Quantum)', fontsize=12, fontweight='bold')
                    ax2.set_title(f'Quantum Data - {hardware_type}\nPearson r = {quantum_corr:.4f}', 
                                fontsize=14, fontweight='bold')
                    ax2.grid(True, alpha=0.3)
                    ax2.legend()
                    
                    plt.tight_layout()
                    
                    # Save individual plot
                    filename = f"{timestamp}_qc_prediction_{hardware_type}.pdf"
                    filepath = os.path.join(OUTPUT_DIRS['figures'], filename)
                    plt.savefig(filepath, dpi=300, bbox_inches='tight')
                    logger.info(f"Saved QC prediction plot for {hardware_type}: {filename}")
                    plot_files.append(filepath)
                    
                    plt.close()
                    
                else:
                    logger.warning(f"No quantum data generated for {hardware_type}")
                    
            except Exception as e:
                logger.error(f"Error creating QC prediction plot for {hardware_type}: {e}")
    
    return plot_files

def create_hardware_comparison_plot(results_data, pvalues_data, timestamp):
    """Create comparison plots across different hardware types."""
    logger = logging.getLogger('plotting')
    logger.info("Creating hardware comparison plots...")
    
    if not results_data or not pvalues_data:
        logger.warning("No results or p-values found for hardware comparison")
        return None
    
    # Extract data for comparison
    hardware_data = {}
    
    # Get optimization results
    if 'optimization_results' in results_data:
        results_dict = results_data['optimization_results']
    else:
        results_dict = results_data
    
    for opt_name, result_data in results_dict.items():
        if 'final_loss' in result_data:
            # Extract hardware type (remove SPSA_ prefix)
            hardware_type = opt_name.replace('SPSA_', '') if opt_name.startswith('SPSA_') else opt_name
            final_loss = result_data['final_loss']
            
            if hardware_type not in hardware_data:
                hardware_data[hardware_type] = {'losses': [], 'pvalues': []}
            
            hardware_data[hardware_type]['losses'].append(final_loss)
            
            # Get corresponding p-values
            if opt_name in pvalues_data:
                mean_pvalue = np.mean(pvalues_data[opt_name])
                hardware_data[hardware_type]['pvalues'].append(mean_pvalue)
    
    if not hardware_data:
        logger.warning("No valid hardware data found for comparison")
        return None
    
    # Create comparison plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Final losses by hardware type
    hardware_types = list(hardware_data.keys())
    losses_by_hardware = [hardware_data[hw]['losses'] for hw in hardware_types]
    
    bp1 = ax1.boxplot(losses_by_hardware, labels=hardware_types, patch_artist=True)
    ax1.set_ylabel('Final KL Divergence', fontsize=12, fontweight='bold')
    ax1.set_title('Final Loss by Hardware Type', fontsize=14, fontweight='bold')
    # Ensure xticklabels align exactly with their corresponding box positions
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
    ax2.set_ylabel('Mean P-value', fontsize=12, fontweight='bold')
    ax2.set_title('P-value Distribution by Hardware Type', fontsize=14, fontweight='bold')
    # Explicit tick control to prevent dislocated labels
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
    plot_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_hardware_comparison.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Hardware comparison plot saved: {plot_file}")
    
    return plot_file

def create_summary_table(results_data, pvalues_data, timestamp):
    """Create a summary table plot."""
    logger = logging.getLogger('plotting')
    logger.info("Creating summary table...")
    
    if not results_data:
        logger.warning("No results found for summary table")
        return None
    
    # Prepare data for table
    table_data = []
    
    # Get optimization results
    if 'optimization_results' in results_data:
        results_dict = results_data['optimization_results']
    else:
        results_dict = results_data
    
    for opt_name, result_data in results_dict.items():
        if 'final_loss' in result_data:
            # Extract hardware type (remove SPSA_ prefix)
            hardware_type = opt_name.replace('SPSA_', '') if opt_name.startswith('SPSA_') else opt_name
            final_loss = result_data['final_loss']
            time_taken = result_data.get('time', 0)
            
            # Get p-value statistics
            mean_pvalue = 0
            prop_above_05 = 0
            if opt_name in pvalues_data:
                mean_pvalue = np.mean(pvalues_data[opt_name])
                prop_above_05 = np.mean(np.array(pvalues_data[opt_name]) > 0.05)
            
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
        return None
    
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
    plot_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_summary_table.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Summary table saved: {plot_file}")
    
    return plot_file

def main():
    """Main execution function."""
    logger = setup_logging()
    logger.info("Starting enhanced plotting script...")
    
    # Generate timestamp for all plots
    timestamp = get_timestamp()
    logger.info(f"Using timestamp: {timestamp}")
    
    # Find latest results
    results_file = find_latest_results()
    if not results_file:
        logger.error("No results file found. Exiting.")
        return False
    
    # Load results
    logger.info("Loading optimization results...")
    with open(results_file, 'r') as f:
        results_data = json.load(f)
    
    # Extract optimization results
    if 'optimization_results' in results_data:
        results_dict = results_data['optimization_results']
        num_hardware = len(results_dict)
    else:
        results_dict = results_data
        num_hardware = len(results_dict)
    
    logger.info(f"Loaded results for {num_hardware} hardware types")
    
    # Create loss history plot
    logger.info("Creating enhanced loss history plot...")
    try:
        loss_plot = create_loss_history_plot(results_data, timestamp)
        logger.info("✓ Loss history plot created successfully")
    except Exception as e:
        logger.error(f"Error creating loss history plot: {e}")
        loss_plot = None
    
    # Find and load latest p-values
    logger.info("Loading p-values...")
    pvalue_files = [f for f in os.listdir(OUTPUT_DIRS['data']) if f.startswith('pvalues_') and f.endswith('.json')]
    
    if pvalue_files:
        # Get the latest p-value file
        pvalue_files.sort(reverse=True)
        latest_pvalue_file = os.path.join(OUTPUT_DIRS['data'], pvalue_files[0])
        
        logger.info(f"Loading p-values from: {latest_pvalue_file}")
        
        with open(latest_pvalue_file, 'r') as f:
            pvalues_data = json.load(f)
        
        logger.info(f"Loaded p-values for {len(pvalues_data)} hardware types")
        
        # Create individual p-value histograms
        logger.info("Creating individual p-value histograms...")
        try:
            pvalue_plots = create_all_pvalue_histograms(pvalues_data, timestamp)
            logger.info(f"✓ Created {len(pvalue_plots)} p-value histograms")
        except Exception as e:
            logger.error(f"Error creating p-value histograms: {e}")
        
        # Create hardware comparison plots
        logger.info("Creating hardware comparison plots...")
        try:
            comparison_plot = create_hardware_comparison_plot(results_data, pvalues_data, timestamp)
            if comparison_plot:
                logger.info("✓ Created hardware comparison plot")
        except Exception as e:
            logger.error(f"Error creating hardware comparison plot: {e}")
        
        # Create summary table
        logger.info("Creating summary table...")
        try:
            summary_table = create_summary_table(results_data, pvalues_data, timestamp)
            if summary_table:
                logger.info("✓ Created summary table")
        except Exception as e:
            logger.error(f"Error creating summary table: {e}")
    else:
        logger.warning("No p-value files found!")
    
    # Load optimization module for QC prediction plots
    optimization_module = load_optimization_module()
    if optimization_module:
        # Create individual QC prediction plots
        logger.info("Creating individual QC prediction plots...")
        try:
            qc_plots = create_individual_qc_prediction_plots(results_data, optimization_module, timestamp)
            logger.info(f"✓ Created {len(qc_plots)} QC prediction plots")
        except Exception as e:
            logger.error(f"Error creating QC prediction plots: {e}")
    else:
        logger.warning("Could not load optimization module for QC prediction plots")
    
    logger.info("Enhanced plotting completed successfully!")
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("[OK] Enhanced plotting completed successfully!")
    else:
        print("[ERROR] Enhanced plotting failed!")
        sys.exit(1)