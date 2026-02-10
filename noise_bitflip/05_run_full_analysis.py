#!/usr/bin/env python3
"""
Full analysis pipeline: optimization -> p-values -> plots
"""

import sys
import os
import subprocess
import time
from datetime import datetime

def run_command(command, description, allow_failure=False):
    """Run a command and handle errors."""
    print(f"\n{'='*80}")
    print(f"{description}")
    print(f"{'='*80}")
    print(f"Running: {command}")
    
    start_time = time.time()
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        elapsed = time.time() - start_time
        print(f"✓ {description} completed successfully ({elapsed:.1f}s)")
        if result.stdout:
            print("Output:")
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"❌ {description} failed ({elapsed:.1f}s)")
        print(f"Error: {e}")
        if e.stdout:
            print("Output:")
            print(e.stdout)
        if e.stderr:
            print("Error output:")
            print(e.stderr)
        
        if not allow_failure:
            print("\nPipeline stopped due to error.")
            return False
        return False

def main():
    """Main pipeline function."""
    print("="*80)
    print("QUANTUM COPULA FULL ANALYSIS PIPELINE")
    print("="*80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Check if we're in the right directory
    if not os.path.exists('01_run_optimization_only.py'):
        print("❌ Error: 01_run_optimization_only.py not found!")
        print("Please run this script from the noise_bitflip directory.")
        return False
    
    pipeline_start = time.time()
    
    # Step 1: Run optimization
    if not run_command("python 01_run_optimization_only.py", 
                      "[1/4] Running quantum copula optimization"):
        return False
    
    # Step 2: Generate p-values
    if not run_command("python 02_run_custom_pvalues.py", 
                      "[2/4] Generating p-values with KS tests"):
        return False
    
    # Step 3: Create plots
    if not run_command("python 03_create_plots.py", 
                      "[3/4] Creating visualization plots", 
                      allow_failure=True):
        # Fallback: create plots inline
        print("\nCreating plots using inline code...")
        try:
            exec(open('03_create_plots.py').read())
            print("✓ Plot creation completed successfully (inline)")
        except FileNotFoundError:
            print("❌ 03_create_plots.py not found, skipping plot creation")
        except Exception as e:
            print(f"❌ Plot creation failed: {e}")
    
    # Step 4: Analyze copula predictions
    if not run_command("python 04_analyze_copula_predictions.py", 
                      "[4/4] Analyzing copula predictions", 
                      allow_failure=True):
        print("❌ Copula analysis failed, but continuing...")
    
    # Final summary
    total_time = time.time() - pipeline_start
    print("\n" + "="*80)
    print("FULL ANALYSIS PIPELINE COMPLETED SUCCESSFULLY")
    print("="*80)
    print(f"Total execution time: {total_time:.1f} seconds")
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nResults saved in:")
    print("- Optimization data: optimization_data/")
    print("- Figures: optimization_figures/")
    print("- Logs: logs/")
    print("\nYou can now view the generated plots and analyze the results.")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)

