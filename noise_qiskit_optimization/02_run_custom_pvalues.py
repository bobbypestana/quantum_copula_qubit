#!/usr/bin/env python3
"""
Generate p-values for realistic noise optimization results using KS2D tests.
"""

import os
import time
import json
import logging
from datetime import datetime
import numpy as np
import pandas as pd
import sys

# Add parent directory to path for KS2D import
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'KS2D'))
from KS2D import ks2d2s

# Import from the main optimization script
import importlib.util
spec = importlib.util.spec_from_file_location("optimization", "01_run_optimization_only.py")
optimization_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(optimization_module)

# Import required functions and variables
load_data = optimization_module.load_data
QC_prediction = optimization_module.QC_prediction
Kl_div = optimization_module.Kl_div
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
    
    # Look for pickle files with timestamp pattern
    pickle_files = [f for f in os.listdir(data_dir) if f.endswith('_optimization_results_all_hardware.pkl')]
    
    if not pickle_files:
        return None
    
    # Sort by timestamp (newest first)
    pickle_files.sort(reverse=True)
    latest_file = os.path.join(data_dir, pickle_files[0])
    
    return latest_file

def load_results(results_file):
    """
    Load optimization results from a file.
    
    Args:
        results_file (str): Path to the results file (can be .pkl or .json)
    
    Returns:
        dict: Loaded results or None if loading failed
    """
    if not os.path.exists(results_file):
        logger.error(f"Results file not found: {results_file}")
        return None
    
    try:
        if results_file.endswith('.pkl'):
            import pickle
            with open(results_file, 'rb') as f:
                loaded_data = pickle.load(f)
            logger.info(f"Successfully loaded results from pickle file: {results_file}")
        elif results_file.endswith('.json'):
            with open(results_file, 'r') as f:
                loaded_data = json.load(f)
            logger.info(f"Successfully loaded results from JSON file: {results_file}")
        else:
            logger.error(f"Unsupported file format: {results_file}")
            return None
        
        # Handle both old format (direct results) and new format (with metadata)
        if 'optimization_results' in loaded_data:
            # New format with metadata
            results = loaded_data['optimization_results']
            metadata = {k: v for k, v in loaded_data.items() if k != 'optimization_results'}
            logger.info(f"Loaded results with metadata: {list(metadata.keys())}")
        else:
            # Old format (direct results)
            results = loaded_data
            logger.info("Loaded results in legacy format")
        
        # Convert numpy arrays back from JSON if needed
        if results_file.endswith('.json'):
            for key, result_data in results.items():
                if isinstance(result_data, dict) and 'final_params' in result_data:
                    if isinstance(result_data['final_params'], list):
                        result_data['final_params'] = np.array(result_data['final_params'])
        
        logger.info(f"Loaded results for {len(results)} optimizers: {list(results.keys())}")
        return results
        
    except Exception as e:
        logger.error(f"Error loading results from {results_file}: {e}")
        return None

def run_ks2d_tests(params, hardware_type, num_tests=50, shots=None):
    """
    Run KS2D tests to generate p-values.
    
    For each test:
    1. Generate fresh quantum circuit data using optimized parameters
    2. Compare with full empirical dataset
    3. Test statistical equivalence
    
    Args:
        params: Optimized parameters
        hardware_type: Hardware type used in optimization
        num_tests: Number of KS2D tests to run
        shots: Number of shots for quantum circuit (if None, calculated to match empirical data)
    
    Returns:
        list: P-values from KS2D tests
    """
    pvalues = []
    
    # Get the updated global variables from the optimization module
    u_aapl_current = optimization_module.u_aapl
    v_msft_current = optimization_module.v_msft
    
    # Calculate shots needed to match empirical data size
    if shots is None:
        # QC_prediction generates 8 * shots points (2^3 qubits = 8 states per shot)
        empirical_size = len(u_aapl_current)
        shots = max(1, empirical_size // 8)
    
    # Prepare empirical data once (full datasets)
    logger.info(f"  Using empirical data: {len(u_aapl_current)} AAPL points, {len(v_msft_current)} MSFT points")
    logger.info(f"  Using {shots} shots for quantum circuit generation")
    X_empirical = np.column_stack((np.array(u_aapl_current), np.array(v_msft_current)))
    
    for i in range(num_tests):
        try:
            # Generate fresh quantum circuit data for this test
            logger.info(f"  Test {i+1}/{num_tests}: Generating fresh quantum data with {shots} shots...")
            u_qc, v_qc = QC_prediction(params, shots=shots, device_type=hardware_type)
            
            # Use full quantum dataset
            X_quantum = np.column_stack((np.array(u_qc), np.array(v_qc)))
            
            logger.info(f"    Quantum data: {len(u_qc)} points")
            logger.info(f"    Data ranges - Empirical: [{X_empirical.min():.3f}, {X_empirical.max():.3f}], Quantum: [{X_quantum.min():.3f}, {X_quantum.max():.3f}]")
            
            # Run KS2D test: compare empirical vs quantum data
            # High p-value (>0.05) means distributions are statistically similar
            # Low p-value (<0.05) means distributions are statistically different
            pvalue = ks2d2s(X_empirical, X_quantum)[1]
            pvalues.append(pvalue)
            
            logger.info(f"    P-value: {pvalue:.6f}")
            
            if (i + 1) % 10 == 0:
                logger.info(f"  Completed {i+1}/{num_tests} tests")
            
        except Exception as e:
            logger.error(f"  Test {i+1} failed: {e}")
            pvalues.append(0.0)  # Default to 0 if test fails
    
    return pvalues

def generate_pvalues_for_results(results_file=None, p_value_samples=50, shots=None):
    """
    Generate p-values for optimization results using KS2D tests.
    
    Args:
        results_file: Path to results file (if None, finds latest)
        p_value_samples: Number of samples for p-value analysis
        shots: Number of shots for quantum circuit generation
    """
    # Initialize logger if not already done
    global logger
    if logger is None:
        logger = setup_logging()
    
    # Also initialize logger in the optimization module
    optimization_module.logger = logger
    
    # Load data first
    logger.info("Loading empirical data...")
    load_data()
    
    # Calculate appropriate shots to match empirical data size
    if shots is None:
        # Get empirical data size from the optimization module
        empirical_size = len(optimization_module.u_aapl)
        # Calculate shots needed: empirical_size / (2^n_qubits)
        n_qubits = optimization_module.CONFIG['n_qubits']
        shots = max(1, empirical_size // (2 ** n_qubits))
        logger.info(f"Auto-calculated shots: {shots} (to match empirical data size: {empirical_size})")
    
    logger.info("="*80)
    logger.info("P-VALUE GENERATION")
    logger.info("="*80)
    logger.info(f"Configuration: {p_value_samples} tests, {shots} shots per test")
    
    # Load results using the load_results function
    if results_file is None:
        results_file = find_latest_results()
    
    if not results_file:
        logger.error("No optimization results found!")
        return
    
    logger.info(f"Loading results from: {results_file}")
    
    # Use the load_results function to properly handle metadata
    results = load_results(results_file)
    if results is None:
        logger.error("Failed to load results!")
        return
    
    # Generate p-values for each optimizer
    all_pvalues = {}
    
    for result_key, result_data in results.items():
        if result_key in ['timestamp', 'config', 'num_qubits', 'num_params']:
            continue
            
        logger.info(f"Generating p-values for {result_key}...")
        
        if not result_data.get('success', False) or result_data.get('final_params') is None:
            logger.warning(f"Skipping {result_key}: No valid results")
            continue
        
        final_params = result_data['final_params']
        if not isinstance(final_params, np.ndarray):
            final_params = np.array(final_params)
        final_loss = result_data['final_loss']
        hardware_type = result_data.get('hardware_type', 'ideal')
        
        logger.info(f"  Final loss: {final_loss:.6f}")
        logger.info(f"  Hardware type: {hardware_type}")
        
        # Generate p-values (shots=None will calculate to match empirical data size)
        pvalues = run_ks2d_tests(final_params, hardware_type, num_tests=p_value_samples, shots=None)
        all_pvalues[result_key] = pvalues
        
        # Log summary
        mean_pvalue = np.mean(pvalues)
        std_pvalue = np.std(pvalues)
        prop_above_05 = np.mean(np.array(pvalues) > 0.05)
        
        logger.info(f"  Results for {result_key}:")
        logger.info(f"    Mean p-value: {mean_pvalue:.6f}")
        logger.info(f"    Std p-value: {std_pvalue:.6f}")
        logger.info(f"    Proportion > 0.05: {prop_above_05:.3f}")
    
    # Save p-values
    timestamp = get_timestamp()
    pvalues_file = os.path.join(OUTPUT_DIRS['data'], f"pvalues_{timestamp}_optimization_results.json")
    
    with open(pvalues_file, 'w') as f:
        json.dump(all_pvalues, f, indent=2)
    
    logger.info(f"P-values saved to: {pvalues_file}")
    
    # Print summary table
    logger.info("\n" + "="*80)
    logger.info("P-VALUE SUMMARY")
    logger.info("="*80)
    logger.info(f"{'Optimizer':<20} {'Hardware':<15} {'Mean P-value':<15} {'Std P-value':<15} {'Prop >0.05':<10}")
    logger.info("-" * 80)
    
    for opt_name, pvalues in all_pvalues.items():
        mean_pvalue = np.mean(pvalues)
        std_pvalue = np.std(pvalues)
        prop_above_05 = np.mean(np.array(pvalues) > 0.05)
        
        # Extract hardware type from result data
        hardware_type = results.get(opt_name, {}).get('hardware_type', 'unknown')
        logger.info(f"{opt_name:<20} {hardware_type:<15} {mean_pvalue:<15.6f} {std_pvalue:<15.6f} {prop_above_05:<10.3f}")
    
    logger.info("="*80)
    logger.info(f"Successfully generated p-values for {len(all_pvalues)} optimizers")
    logger.info("P-value generation completed!")
    
    return all_pvalues

def main():
    """Main execution function."""
    global logger
    
    # Setup logging
    logger = setup_logging()
    
    # Also initialize logger in the optimization module
    optimization_module.logger = logger
    
    logger.info("=" * 60)
    logger.info("P-Value Generation for Realistic Noise Optimization")
    logger.info("=" * 60)
    
    try:
        # Read p_value_samples from CONFIG
        p_value_samples = optimization_module.CONFIG.get('p_value_samples', 50)
        shots = optimization_module.CONFIG.get('shots', 2000)
        
        logger.info(f"Using p_value_samples: {p_value_samples} from CONFIG")
        logger.info(f"Using shots: {shots} from CONFIG")
        
        generate_pvalues_for_results(p_value_samples=p_value_samples)
        
    except Exception as e:
        logger.error(f"Script failed with error: {e}")
        logger.exception("Full traceback:")
        raise

if __name__ == "__main__":
    main()
