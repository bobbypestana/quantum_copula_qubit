#!/usr/bin/env python3
"""
Analyze copula predictions for realistic noise optimization results.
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
from scipy import stats

# Import from the main optimization script
import importlib.util
spec = importlib.util.spec_from_file_location("optimization", "01_run_optimization_only.py")
optimization_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(optimization_module)

# Import required functions and variables
load_data = optimization_module.load_data
QC_prediction = optimization_module.QC_prediction
CONFIG = optimization_module.CONFIG
OUTPUT_DIRS = optimization_module.OUTPUT_DIRS
get_timestamp = optimization_module.get_timestamp
setup_logging = optimization_module.setup_logging
num_qubits = optimization_module.num_qubits
num_params = optimization_module.num_params

# Import global variables
u_aapl = optimization_module.u_aapl
v_msft = optimization_module.v_msft

def find_latest_results():
    """Find the most recent optimization results file."""
    data_dir = OUTPUT_DIRS['data']
    if not os.path.exists(data_dir):
        return None
    
    # Look for JSON files with timestamp pattern (exclude p-values files)
    json_files = [f for f in os.listdir(data_dir) if f.endswith('_optimization_results.json') and not f.startswith('pvalues_')]
    
    if not json_files:
        return None
    
    # Sort by timestamp (newest first)
    json_files.sort(reverse=True)
    latest_file = os.path.join(data_dir, json_files[0])
    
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

def calculate_correlation_statistics(u_empirical, v_empirical, u_quantum, v_quantum):
    """Calculate correlation statistics between empirical and quantum data."""
    # Pearson correlation
    pearson_emp = stats.pearsonr(u_empirical, v_empirical)[0]
    pearson_qc = stats.pearsonr(u_quantum, v_quantum)[0]
    
    # Spearman correlation
    spearman_emp = stats.spearmanr(u_empirical, v_empirical)[0]
    spearman_qc = stats.spearmanr(u_quantum, v_quantum)[0]
    
    # Kendall tau
    kendall_emp = stats.kendalltau(u_empirical, v_empirical)[0]
    kendall_qc = stats.kendalltau(u_quantum, v_quantum)[0]
    
    return {
        'pearson_empirical': pearson_emp,
        'pearson_quantum': pearson_qc,
        'pearson_diff': abs(pearson_emp - pearson_qc),
        'spearman_empirical': spearman_emp,
        'spearman_quantum': spearman_qc,
        'spearman_diff': abs(spearman_emp - spearman_qc),
        'kendall_empirical': kendall_emp,
        'kendall_quantum': kendall_qc,
        'kendall_diff': abs(kendall_emp - kendall_qc)
    }

def create_copula_scatter_plots(results):
    """Create scatter plots comparing empirical vs quantum copula predictions."""
    logger.info("Creating copula scatter plots...")
    
    # Load empirical data
    load_data()
    
    # Group results by hardware type
    hardware_groups = {}
    for opt_name, result_data in results.items():
        if result_data.get('success', False) and result_data.get('final_params') is not None:
            hardware_type = result_data.get('hardware_type', 'unknown')
            if hardware_type not in hardware_groups:
                hardware_groups[hardware_type] = []
            hardware_groups[hardware_type].append((opt_name, result_data))
    
    if not hardware_groups:
        logger.warning("No valid results found for copula analysis")
        return
    
    # Create plots for each hardware type
    for hardware_type, opt_results in hardware_groups.items():
        n_optimizers = len(opt_results)
        n_cols = min(3, n_optimizers)
        n_rows = (n_optimizers + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        if n_optimizers == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()
        
        for i, (opt_name, result_data) in enumerate(opt_results):
            ax = axes[i]
            
            try:
                # Get optimized parameters
                final_params = result_data['final_params']
                if not isinstance(final_params, np.ndarray):
                    final_params = np.array(final_params)
                
                # Generate quantum predictions
                logger.info(f"Generating quantum predictions for {opt_name}...")
                u_qc, v_qc = QC_prediction(final_params, shots=2000, device_type=hardware_type)
                
                # Sample empirical data for comparison (same size as quantum data)
                n_samples = min(len(u_qc), len(u_aapl))
                u_emp_sample = np.array(u_aapl[:n_samples])
                v_emp_sample = np.array(v_msft[:n_samples])
                u_qc_sample = np.array(u_qc[:n_samples])
                v_qc_sample = np.array(v_qc[:n_samples])
                
                # Create scatter plot
                ax.scatter(u_emp_sample, v_emp_sample, alpha=0.6, s=10, 
                          color='blue', label='Empirical', marker='o')
                ax.scatter(u_qc_sample, v_qc_sample, alpha=0.6, s=10, 
                          color='red', label='Quantum', marker='s')
                
                # Calculate correlation statistics
                corr_stats = calculate_correlation_statistics(
                    u_emp_sample, v_emp_sample, u_qc_sample, v_qc_sample
                )
                
                # Add title and labels
                ax.set_xlabel('U (AAPL)')
                ax.set_ylabel('V (MSFT)')
                ax.set_title(f'{opt_name}\nPearson: Emp={corr_stats["pearson_empirical"]:.3f}, QC={corr_stats["pearson_quantum"]:.3f}')
                ax.legend()
                ax.grid(True, alpha=0.3)
                
                # Add correlation difference as text
                ax.text(0.02, 0.98, f'Pearson diff: {corr_stats["pearson_diff"]:.3f}\nSpearman diff: {corr_stats["spearman_diff"]:.3f}', 
                       transform=ax.transAxes, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
                
            except Exception as e:
                logger.error(f"Error creating plot for {opt_name}: {e}")
                ax.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{opt_name} - Error')
        
        # Hide unused subplots
        for i in range(n_optimizers, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        # Save the plot
        timestamp = get_timestamp()
        plot_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_copula_scatter_{hardware_type}.pdf')
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Copula scatter plot for {hardware_type} saved: {plot_file}")

def create_correlation_comparison_plot(results):
    """Create correlation comparison plots across different hardware types."""
    logger.info("Creating correlation comparison plots...")
    
    # Load empirical data
    load_data()
    
    # Collect correlation data for each hardware type
    hardware_correlations = {}
    
    for opt_name, result_data in results.items():
        if result_data.get('success', False) and result_data.get('final_params') is not None:
            hardware_type = result_data.get('hardware_type', 'unknown')
            
            try:
                # Get optimized parameters
                final_params = result_data['final_params']
                if not isinstance(final_params, np.ndarray):
                    final_params = np.array(final_params)
                
                # Generate quantum predictions
                logger.info(f"Generating quantum predictions for {opt_name}...")
                u_qc, v_qc = QC_prediction(final_params, shots=2000, device_type=hardware_type)
                
                # Sample empirical data for comparison
                n_samples = min(len(u_qc), len(u_aapl))
                u_emp_sample = np.array(u_aapl[:n_samples])
                v_emp_sample = np.array(v_msft[:n_samples])
                u_qc_sample = np.array(u_qc[:n_samples])
                v_qc_sample = np.array(v_qc[:n_samples])
                
                # Calculate correlation statistics
                corr_stats = calculate_correlation_statistics(
                    u_emp_sample, v_emp_sample, u_qc_sample, v_qc_sample
                )
                
                if hardware_type not in hardware_correlations:
                    hardware_correlations[hardware_type] = {
                        'pearson_diffs': [],
                        'spearman_diffs': [],
                        'kendall_diffs': []
                    }
                
                hardware_correlations[hardware_type]['pearson_diffs'].append(corr_stats['pearson_diff'])
                hardware_correlations[hardware_type]['spearman_diffs'].append(corr_stats['spearman_diff'])
                hardware_correlations[hardware_type]['kendall_diffs'].append(corr_stats['kendall_diff'])
                
            except Exception as e:
                logger.error(f"Error processing {opt_name}: {e}")
    
    if not hardware_correlations:
        logger.warning("No valid correlation data found")
        return
    
    # Create comparison plots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    correlation_types = ['pearson', 'spearman', 'kendall']
    correlation_labels = ['Pearson', 'Spearman', 'Kendall']
    
    for i, (corr_type, corr_label) in enumerate(zip(correlation_types, correlation_labels)):
        ax = axes[i]
        
        # Prepare data for boxplot
        hardware_types = list(hardware_correlations.keys())
        corr_data = [hardware_correlations[hw][f'{corr_type}_diffs'] for hw in hardware_types]
        
        # Create boxplot
        bp = ax.boxplot(corr_data, labels=hardware_types, patch_artist=True)
        ax.set_ylabel(f'{corr_label} Correlation Difference')
        ax.set_title(f'{corr_label} Correlation Differences by Hardware')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
        
        # Color the boxes
        colors = plt.cm.Set3(np.linspace(0, 1, len(hardware_types)))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
    
    plt.tight_layout()
    
    # Save the plot
    timestamp = get_timestamp()
    plot_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_correlation_comparison.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Correlation comparison plot saved: {plot_file}")

def create_density_plots(results):
    """Create 2D density plots comparing empirical vs quantum distributions."""
    logger.info("Creating density plots...")
    
    # Load empirical data
    load_data()
    
    # Select a few representative results for density plots
    representative_results = []
    for opt_name, result_data in results.items():
        if result_data.get('success', False) and result_data.get('final_params') is not None:
            hardware_type = result_data.get('hardware_type', 'unknown')
            final_loss = result_data.get('final_loss', 0)
            representative_results.append((opt_name, result_data, hardware_type, final_loss))
    
    # Sort by final loss and take top 3
    representative_results.sort(key=lambda x: x[3])
    top_results = representative_results[:3]
    
    if not top_results:
        logger.warning("No valid results found for density plots")
        return
    
    # Create density plots
    fig, axes = plt.subplots(2, len(top_results), figsize=(6 * len(top_results), 12))
    if len(top_results) == 1:
        axes = axes.reshape(2, 1)
    
    for i, (opt_name, result_data, hardware_type, final_loss) in enumerate(top_results):
        try:
            # Get optimized parameters
            final_params = result_data['final_params']
            if not isinstance(final_params, np.ndarray):
                final_params = np.array(final_params)
            
            # Generate quantum predictions
            logger.info(f"Generating quantum predictions for {opt_name}...")
            u_qc, v_qc = QC_prediction(final_params, shots=2000, device_type=hardware_type)
            
            # Sample data for density plots
            n_samples = min(len(u_qc), len(u_aapl), 1000)  # Limit for performance
            u_emp_sample = np.array(u_aapl[:n_samples])
            v_emp_sample = np.array(v_msft[:n_samples])
            u_qc_sample = np.array(u_qc[:n_samples])
            v_qc_sample = np.array(v_qc[:n_samples])
            
            # Empirical density plot
            ax_emp = axes[0, i]
            ax_emp.hexbin(u_emp_sample, v_emp_sample, gridsize=20, cmap='Blues', alpha=0.8)
            ax_emp.set_xlabel('U (AAPL)')
            ax_emp.set_ylabel('V (MSFT)')
            ax_emp.set_title(f'{opt_name} - Empirical\n{hardware_type}')
            
            # Quantum density plot
            ax_qc = axes[1, i]
            ax_qc.hexbin(u_qc_sample, v_qc_sample, gridsize=20, cmap='Reds', alpha=0.8)
            ax_qc.set_xlabel('U (AAPL)')
            ax_qc.set_ylabel('V (MSFT)')
            ax_qc.set_title(f'{opt_name} - Quantum\n{hardware_type}')
            
        except Exception as e:
            logger.error(f"Error creating density plot for {opt_name}: {e}")
            for ax in [axes[0, i], axes[1, i]]:
                ax.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{opt_name} - Error')
    
    plt.tight_layout()
    
    # Save the plot
    timestamp = get_timestamp()
    plot_file = os.path.join(OUTPUT_DIRS['figures'], f'{timestamp}_density_plots.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Density plots saved: {plot_file}")

def main():
    """Main execution function."""
    global logger
    
    # Setup logging
    logger = setup_logging()
    
    # Also initialize logger in the optimization module
    optimization_module.logger = logger
    
    logger.info("=" * 60)
    logger.info("Analyzing Copula Predictions for Realistic Noise Optimization")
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
        
        # Create analysis plots
        create_copula_scatter_plots(results)
        create_correlation_comparison_plot(results)
        create_density_plots(results)
        
        logger.info("=" * 60)
        logger.info("Copula analysis completed successfully!")
        logger.info(f"Analysis plots saved in: {OUTPUT_DIRS['figures']}")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Script failed with error: {e}")
        logger.exception("Full traceback:")
        raise

if __name__ == "__main__":
    main()
