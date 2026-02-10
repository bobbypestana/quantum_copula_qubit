#!/usr/bin/env python3
"""
Full analysis pipeline for realistic noise optimization.
Runs all steps sequentially: optimization, p-values, plots, and copula analysis.
"""

import os
import sys
import subprocess
import time
import logging
from datetime import datetime

def setup_logging():
    """Setup logging for the batch script."""
    # Don't create log files - only console output
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler()  # Only console output, no file
        ]
    )
    return logging.getLogger(__name__)

def run_command(command, description, allow_failure=False):
    """
    Run a command and log the results.
    
    Args:
        command: Command to run
        description: Description of what the command does
        allow_failure: Whether to continue if command fails
    
    Returns:
        bool: True if command succeeded, False otherwise
    """
    logger.info(f"Running: {description}")
    logger.info(f"Command: {command}")
    
    start_time = time.time()
    
    try:
        # Run command with real-time output to console (no capture_output)
        result = subprocess.run(command, shell=True, check=True)
        elapsed = time.time() - start_time
        
        logger.info(f"[OK] {description} completed successfully in {elapsed:.2f} seconds")
        
        return True
        
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        logger.error(f"[ERROR] {description} failed after {elapsed:.2f} seconds")
        logger.error(f"Error: {e}")
        
        if not allow_failure:
            logger.error(f"Critical failure in {description}. Stopping pipeline.")
            return False
        else:
            logger.warning(f"Non-critical failure in {description}. Continuing pipeline.")
            return True

def main():
    """Main execution function."""
    global logger
    logger = setup_logging()
    
    logger.info("=" * 80)
    logger.info("REALISTIC NOISE OPTIMIZATION - FULL ANALYSIS PIPELINE")
    logger.info("=" * 80)
    logger.info("This pipeline will run the following steps:")
    logger.info("1. Optimization with realistic noise models")
    logger.info("2. P-value generation using KS2D tests")
    logger.info("3. Plot creation and visualization")
    logger.info("4. Copula analysis and correlation studies")
    logger.info("=" * 80)
    
    # Get the directory of this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # Define the pipeline steps
    pipeline_steps = [
        {
            'command': 'python 01_run_optimization_only.py',
            'description': 'Step 1: Realistic Noise Optimization',
            'allow_failure': False
        },
        {
            'command': 'python 02_run_custom_pvalues.py',
            'description': 'Step 2: P-value Generation',
            'allow_failure': True  # Can continue without p-values
        },
        {
            'command': 'python 03_create_plots_enhanced.py',
            'description': 'Step 3: Enhanced Plot Creation',
            'allow_failure': True  # Can continue without plots
        },
        {
            'command': 'python 04_analyze_copula_predictions.py',
            'description': 'Step 4: Copula Analysis',
            'allow_failure': True  # Can continue without analysis
        }
    ]
    
    # Track success/failure of each step
    step_results = {}
    overall_start_time = time.time()
    
    # Run each step
    for i, step in enumerate(pipeline_steps, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"STEP {i}/{len(pipeline_steps)}: {step['description']}")
        logger.info(f"{'='*60}")
        
        success = run_command(
            step['command'], 
            step['description'], 
            allow_failure=step['allow_failure']
        )
        
        step_results[step['description']] = success
        
        if not success and not step['allow_failure']:
            logger.error(f"Pipeline stopped due to critical failure in: {step['description']}")
            break
    
    # Calculate total time
    total_elapsed = time.time() - overall_start_time
    
    # Print final summary
    logger.info("\n" + "="*80)
    logger.info("PIPELINE EXECUTION SUMMARY")
    logger.info("="*80)
    
    for step_name, success in step_results.items():
        status = "[OK] SUCCESS" if success else "[ERROR] FAILED"
        logger.info(f"{step_name:<40} {status}")
    
    successful_steps = sum(1 for success in step_results.values() if success)
    total_steps = len(step_results)
    
    logger.info(f"\nOverall: {successful_steps}/{total_steps} steps completed successfully")
    logger.info(f"Total execution time: {total_elapsed:.2f} seconds")
    
    if successful_steps == total_steps:
        logger.info("[SUCCESS] All steps completed successfully!")
    elif successful_steps > 0:
        logger.info("[WARN] Some steps completed with warnings or failures")
    else:
        logger.error("[ERROR] Pipeline failed completely")
    
    logger.info("="*80)
    
    # Check if optimization step succeeded (most critical)
    optimization_success = step_results.get('Step 1: Realistic Noise Optimization', False)
    if optimization_success:
        logger.info("[OK] Optimization completed - results available in optimization_data/")
        logger.info("[INFO] Check optimization_figures/ for generated plots")
    else:
        logger.error("[ERROR] Optimization failed - no results generated")
    
    return successful_steps == total_steps

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
