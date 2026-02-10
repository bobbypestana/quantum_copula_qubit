#!/usr/bin/env python3
"""
Run p-value generation with custom parameters.
"""

from run_optimization_only import generate_pvalues_for_results

# Custom parameters
NUM_KS_TESTS = 500  # Change this to desired number of KS tests
NUM_SHOTS = 300     # Change this to desired number of shots

if __name__ == "__main__":
    print(f"Running KS tests with {NUM_KS_TESTS} tests and {NUM_SHOTS} shots...")
    generate_pvalues_for_results(
        p_value_samples=NUM_KS_TESTS,
        shots=NUM_SHOTS
    )
