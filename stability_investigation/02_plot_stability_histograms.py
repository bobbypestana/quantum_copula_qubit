#!/usr/bin/env python3
"""
Create histograms for stability optimization results.
- Histogram of final KL divergence for each hardware
- Histogram of average of last X values (default 30) of KL divergence for each run
"""

import os
import json
import logging
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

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
    log_file = os.path.join(OUTPUT_DIRS['logs'], f'plotting_stability_{timestamp}.log')
    
    logger = logging.getLogger('plotting_stability')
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

def extract_average_last_n_losses(data, n=30):
    """Extract average of last N values from loss_history for each run."""
    averages = []
    for run in data.get('runs', []):
        if run.get('success', False) and run.get('loss_history'):
            loss_history = run['loss_history']
            if len(loss_history) >= n:
                # Get last N values
                last_n = loss_history[-n:]
                avg = np.mean(last_n)
                averages.append(avg)
            elif len(loss_history) > 0:
                # If less than N values, use all available
                avg = np.mean(loss_history)
                averages.append(avg)
    return np.array(averages) if averages else np.array([])

def create_final_loss_histogram(hardware_type, final_losses, output_dir):
    """Create histogram of final KL divergence values."""
    if len(final_losses) == 0:
        logger.warning(f"No final losses available for {hardware_type}")
        return None
    
    # Debug: log what we're actually plotting
    logger.info(f"  [DEBUG] Creating histogram for {hardware_type} with {len(final_losses)} values")
    logger.info(f"  [DEBUG] Data range: [{np.min(final_losses):.6f}, {np.max(final_losses):.6f}]")
    logger.info(f"  [DEBUG] Data values: {final_losses.tolist()}")
    
    plt.figure(figsize=(10, 6))
    
    # Create histogram
    n, bins, patches = plt.hist(final_losses, bins=20, alpha=0.7, color='skyblue', 
                               edgecolor='black', linewidth=1.2, density=False)
    
    # Calculate statistics
    mean_loss = np.mean(final_losses)
    std_loss = np.std(final_losses)
    median_loss = np.median(final_losses)
    min_loss = np.min(final_losses)
    max_loss = np.max(final_losses)
    
    # Debug: log statistics that will appear in the plot
    logger.info(f"  [DEBUG] Statistics for histogram: mean={mean_loss:.6f}, median={median_loss:.6f}, min={min_loss:.6f}, max={max_loss:.6f}")
    
    # Add reference lines
    plt.axvline(x=mean_loss, color='red', linestyle='--', linewidth=2, 
                label=f'Mean ({mean_loss:.4f})', alpha=0.8)
    plt.axvline(x=median_loss, color='green', linestyle=':', linewidth=2,
                label=f'Median ({median_loss:.4f})', alpha=0.8)
    
    # Add statistics text box
    stats_text = (f"n = {len(final_losses)}\n"
                  f"Mean = {mean_loss:.4f}\n"
                  f"Std = {std_loss:.4f}\n"
                  f"Median = {median_loss:.4f}\n"
                  f"Min = {min_loss:.4f}\n"
                  f"Max = {max_loss:.4f}")
    
    plt.text(0.02, 0.98, stats_text, 
            transform=plt.gca().transAxes, fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))
    
    plt.xlabel('Final KL Divergence', fontsize=14, fontweight='bold')
    plt.ylabel('Frequency', fontsize=14, fontweight='bold')
    plt.title(f'Final KL Divergence Distribution: {hardware_type}\n(Stability Analysis)', 
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Save the plot (overwrite existing file)
    plot_file = os.path.join(output_dir, f'final_loss_histogram_{hardware_type}.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved final loss histogram for {hardware_type}: {plot_file}")
    return plot_file

def create_average_last_n_histogram(hardware_type, averages, n, output_dir):
    """Create histogram of average of last N KL divergence values."""
    if len(averages) == 0:
        logger.warning(f"No average losses available for {hardware_type}")
        return None
    
    # Debug: log what we're actually plotting
    logger.info(f"  [DEBUG] Creating average histogram for {hardware_type} with {len(averages)} values")
    logger.info(f"  [DEBUG] Data range: [{np.min(averages):.6f}, {np.max(averages):.6f}]")
    logger.info(f"  [DEBUG] Data values: {averages.tolist()}")
    
    plt.figure(figsize=(10, 6))
    
    # Create histogram
    n_bins, bins, patches = plt.hist(averages, bins=20, alpha=0.7, color='lightcoral', 
                                    edgecolor='black', linewidth=1.2, density=False)
    
    # Calculate statistics
    mean_avg = np.mean(averages)
    std_avg = np.std(averages)
    median_avg = np.median(averages)
    min_avg = np.min(averages)
    max_avg = np.max(averages)
    
    # Debug: log statistics that will appear in the plot
    logger.info(f"  [DEBUG] Statistics for average histogram: mean={mean_avg:.6f}, median={median_avg:.6f}, min={min_avg:.6f}, max={max_avg:.6f}")
    
    # Add reference lines
    plt.axvline(x=mean_avg, color='red', linestyle='--', linewidth=2, 
                label=f'Mean ({mean_avg:.4f})', alpha=0.8)
    plt.axvline(x=median_avg, color='green', linestyle=':', linewidth=2,
                label=f'Median ({median_avg:.4f})', alpha=0.8)
    
    # Add statistics text box
    stats_text = (f"n = {len(averages)}\n"
                  f"Mean = {mean_avg:.4f}\n"
                  f"Std = {std_avg:.4f}\n"
                  f"Median = {median_avg:.4f}\n"
                  f"Min = {min_avg:.4f}\n"
                  f"Max = {max_avg:.4f}\n"
                  f"Last {n} iterations")
    
    plt.text(0.02, 0.98, stats_text, 
            transform=plt.gca().transAxes, fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))
    
    plt.xlabel(f'Average of Last {n} KL Divergence Values', fontsize=14, fontweight='bold')
    plt.ylabel('Frequency', fontsize=14, fontweight='bold')
    plt.title(f'Average Last {n} KL Divergence Distribution: {hardware_type}\n(Stability Analysis)', 
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Save the plot (overwrite existing file)
    plot_file = os.path.join(output_dir, f'average_last_{n}_histogram_{hardware_type}.pdf')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved average last {n} histogram for {hardware_type}: {plot_file}")
    return plot_file

def main():
    """Main execution function."""
    global logger
    logger = setup_logging()
    
    logger.info("=" * 80)
    logger.info("Stability Analysis - Histogram Generation")
    logger.info("=" * 80)
    
    # Configuration
    last_n_values = 30  # Average of last 30 values
    
    # Find all stability result files
    result_files = find_stability_result_files()
    
    if not result_files:
        logger.error("No stability result files found!")
        logger.error(f"Looking in: {OUTPUT_DIRS['data']}")
        logger.error("Expected files: stability_results_*.json")
        return
    
    logger.info(f"Found {len(result_files)} stability result file(s)")
    
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIRS['figures'], exist_ok=True)
    
    # Process each file
    for results_file in result_files:
        logger.info(f"\nProcessing: {os.path.basename(results_file)}")
        
        # Load results
        data = load_stability_results(results_file)
        if data is None:
            continue
        
        hardware_type = data.get('hardware_type', 'unknown')
        num_runs = data.get('num_runs', 0)
        
        logger.info(f"  Hardware type: {hardware_type}")
        logger.info(f"  Number of runs: {num_runs}")
        
        # Extract final losses
        final_losses = extract_final_losses(data)
        logger.info(f"  Final losses extracted: {len(final_losses)} values")
        if len(final_losses) > 0:
            logger.info(f"  Final losses range: [{np.min(final_losses):.6f}, {np.max(final_losses):.6f}], mean: {np.mean(final_losses):.6f}")
            logger.info(f"  Final losses values: {final_losses.tolist()}")
        
        # Extract average of last N losses
        avg_last_n = extract_average_last_n_losses(data, n=last_n_values)
        logger.info(f"  Average last {last_n_values} losses extracted: {len(avg_last_n)} values")
        if len(avg_last_n) > 0:
            logger.info(f"  Average last {last_n_values} range: [{np.min(avg_last_n):.6f}, {np.max(avg_last_n):.6f}], mean: {np.mean(avg_last_n):.6f}")
        
        # Create histograms
        if len(final_losses) > 0:
            create_final_loss_histogram(hardware_type, final_losses, OUTPUT_DIRS['figures'])
        else:
            logger.warning(f"  Skipping final loss histogram for {hardware_type}: no data")
        
        if len(avg_last_n) > 0:
            create_average_last_n_histogram(hardware_type, avg_last_n, last_n_values, OUTPUT_DIRS['figures'])
        else:
            logger.warning(f"  Skipping average last {last_n_values} histogram for {hardware_type}: no data")
    
    logger.info("\n" + "=" * 80)
    logger.info("Histogram generation completed!")
    logger.info(f"Plots saved in: {OUTPUT_DIRS['figures']}")
    logger.info("=" * 80)

if __name__ == "__main__":
    main()



