#!/usr/bin/env python3
"""
Realistic Quantum Noise Optimization Script
Uses Qiskit Aer realistic noise models instead of bitflip noise.
Each optimization run uses a different hardware configuration.
"""

import os
import time
import pickle
import json
import logging
import warnings
from datetime import datetime
import numpy as np
import pandas as pd

# Suppress Qiskit warnings
warnings.filterwarnings('ignore', category=UserWarning, module='qiskit')
warnings.filterwarnings('ignore', category=FutureWarning, module='qiskit')
warnings.filterwarnings('ignore', category=DeprecationWarning, module='qiskit')
warnings.filterwarnings('ignore', message='.*all-qubit error already exists.*')

# Suppress Qiskit logging warnings
import logging
logging.getLogger('qiskit').setLevel(logging.ERROR)
logging.getLogger('qiskit_aer').setLevel(logging.ERROR)
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from scipy import stats
from itertools import product
import random

# Setup logging
def setup_logging(hardware_type="all"):
    """Setup logging configuration with robust error handling."""
    if global_timestamp is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
    else:
        timestamp = global_timestamp
    
    # Create a new logger instance for each hardware type
    logger = logging.getLogger(f'optimization_{hardware_type}')
    logger.setLevel(logging.INFO)
    
    # Clear any existing handlers
    logger.handlers.clear()
    
    # Create console handler (always works)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    
    # Add console handler first
    logger.addHandler(console_handler)
    
    # Try to create file handler with error handling
    try:
        log_file = os.path.join(OUTPUT_DIRS['logs'], f'optimization_{hardware_type}_{timestamp}.log')
        # Ensure directory exists
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        # Create file handler with error handling
        file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
    except (OSError, IOError) as e:
        # If file logging fails, continue with console only
        print(f"Warning: Could not create log file for {hardware_type}: {e}")
        print("Continuing with console logging only...")
    
    return logger

logger = None  # Will be initialized in main()

def get_timestamp():
    """Generate a timestamp string for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

# Qiskit imports
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives import StatevectorSampler

# Try to import Qiskit Aer for realistic noise simulation
try:
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error, ReadoutError
    # Using qiskit-aer for realistic noise simulation
    AER_AVAILABLE = True
except ImportError:
    try:
        from qiskit.providers.aer import AerSimulator
        from qiskit.providers.aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error, ReadoutError
        # Using qiskit.providers.aer for realistic noise simulation
        AER_AVAILABLE = True
    except ImportError:
        print("[ERROR] qiskit-aer not found. Please install: pip install qiskit-aer")
        AER_AVAILABLE = False

# Try to import optimizers
try:
    from qiskit_algorithms.optimizers import SPSA
except ImportError:
    print("Warning: SPSA optimizer not available")
    SPSA = None

# Custom imports
import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'KS2D'))
from KS2D import ks2d2s

# Create output directories
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)

OUTPUT_DIRS = {
    'figures': os.path.join(SCRIPT_DIR, 'optimization_figures'),
    'data': os.path.join(SCRIPT_DIR, 'optimization_data'),
    'logs': os.path.join(SCRIPT_DIR, 'logs')
}

for dir_name in OUTPUT_DIRS.values():
    os.makedirs(dir_name, exist_ok=True)

# Configuration
CONFIG = {
    'start_date': '2010-01-01',
    'end_date': '2018-12-31',
    'shots': 2000,
    'max_iterations': 500,  # Full iterations for production
    'n_qubits': 3,
    'layers': 3,
    'p_value_samples': 50,
    'stability_runs': 100,  # Number of optimization runs per hardware for stability analysis
    'hardware_types': [
        # 'ideal',
        'ibm_quantum',
        # 'google_sycamore', 
        # 'rigetti',
        # 'ionq',
        # 'depolarizing_only_1q', 
        # 'depolarizing_only_2q', 
        # 'thermal_only', 
        # 'readout_only'
    ],
    'hardware_types_1q' : [
        'depolarizing_1q_000',
        # 'depolarizing_1q_001',
        # 'depolarizing_1q_005',
        # 'depolarizing_1q_01', # --
        # 'depolarizing_1q_02',
        # 'depolarizing_1q_05',
        # 'depolarizing_1q_10',
        # 'depolarizing_1q_15',
        # 'depolarizing_1q_20',
        # 'depolarizing_1q_30',
        # 'depolarizing_1q_40',
        # 'depolarizing_1q_50',
        # 'depolarizing_1q_60',
        # 'depolarizing_1q_70',
        # 'depolarizing_1q_80',
        # 'depolarizing_1q_90',
        # 'depolarizing_1q_100'
    ],

    'hardware_types_2q' : [
    #     'depolarizing_2q_000',
    #     'depolarizing_2q_001',
    #     'depolarizing_2q_005',
        'depolarizing_2q_01',
    #     'depolarizing_2q_02',
    #     'depolarizing_2q_05',
    #     'depolarizing_2q_10',
    #     'depolarizing_2q_15',
    #     'depolarizing_2q_20',
    #     'depolarizing_2q_30',
    #     'depolarizing_2q_40',
    #     'depolarizing_2q_50',
    #     'depolarizing_2q_60',
    #     'depolarizing_2q_70',
    #     'depolarizing_2q_80',
    #     'depolarizing_2q_90',
    #     'depolarizing_2q_100',
    ],
    'hardware_types_thermal' : [
    #     'thermal_only_000',
    #     'thermal_only_001',
    #     'thermal_only_005',
        'thermal_only_01',
    #     'thermal_only_02',
    #     'thermal_only_05',
    #     'thermal_only_10',
    #     'thermal_only_15',
    #     'thermal_only_20',
    #     'thermal_only_30',
    #     'thermal_only_40',
    #     'thermal_only_50',
    #     'thermal_only_60',
    #     'thermal_only_70',
    #     'thermal_only_80',
    #     'thermal_only_90',
    #     'thermal_only_100',
    ],
    'hardware_types_readout': [
        # 'readout_only_000',
        # 'readout_only_001', 
        # 'readout_only_005',
        'readout_only_01',
        # 'readout_only_02',
        # 'readout_only_05',
        # 'readout_only_10',
        # 'readout_only_15',
        # 'readout_only_20',
        # 'readout_only_30',
        # 'readout_only_40',
        # 'readout_only_50',
        # 'readout_only_60',
        # 'readout_only_70',
        # 'readout_only_80',
        # 'readout_only_90',
        # 'readout_only_100',
    ]

}

CONFIG['hardware_types'] =  CONFIG['hardware_types']


# CONFIG['hardware_types'] + CONFIG['hardware_types_1q'] + CONFIG['hardware_types_2q'] + CONFIG['hardware_types_thermal'] + CONFIG['hardware_types_readout']

# Global variables
aapl_daily = None
msft_daily = None
aapl_Return = None
msft_Return = None
u_aapl = None
v_msft = None
num_qubits = 3
num_params = 36
global_timestamp = None

# Context for logging
CURRENT_OPTIMIZER = None
CURRENT_HARDWARE_TYPE = None

def load_data():
    """Load and prepare stock price data."""
    global aapl_daily, msft_daily, aapl_Return, msft_Return, u_aapl, v_msft
    
    logger.info("Loading stock price data...")
    
    # Load AAPL data
    logger.info(f"Loading AAPL data from {os.path.join(PARENT_DIR, 'data_input', 'AAPL.csv')}")
    aapl_daily = pd.read_csv(os.path.join(PARENT_DIR, 'data_input', 'AAPL.csv'))
    aapl_daily = aapl_daily[aapl_daily['Date'] >= CONFIG['start_date']]
    aapl_daily = aapl_daily[aapl_daily['Date'] <= CONFIG['end_date']]
    logger.info(f"AAPL data filtered: {len(aapl_daily)} records from {CONFIG['start_date']} to {CONFIG['end_date']}")
    
    # Load MSFT data
    logger.info(f"Loading MSFT data from {os.path.join(PARENT_DIR, 'data_input', 'MSFT.csv')}")
    msft_daily = pd.read_csv(os.path.join(PARENT_DIR, 'data_input', 'MSFT.csv'))
    msft_daily = msft_daily[msft_daily['Date'] >= CONFIG['start_date']]
    msft_daily = msft_daily[msft_daily['Date'] <= CONFIG['end_date']]
    logger.info(f"MSFT data filtered: {len(msft_daily)} records from {CONFIG['start_date']} to {CONFIG['end_date']}")
    
    # Extract Close prices
    aapl_daily = aapl_daily['Close'].to_numpy()
    msft_daily = msft_daily['Close'].to_numpy()
    
    # Calculate returns
    logger.info("Calculating returns...")
    aapl_Return = (aapl_daily[1:] - aapl_daily[:-1]) / aapl_daily[:-1]
    msft_Return = (msft_daily[1:] - msft_daily[:-1]) / msft_daily[:-1]
    
    # Apply PIT (Probability Integral Transform)
    logger.info("Applying Probability Integral Transform...")
    def pit(X):
        N = len(X)
        return [sum(X <= i)/N for i in X]
    
    u_aapl = pit(aapl_Return)
    v_msft = pit(msft_Return)
    
    logger.info(f"Data loading completed: {len(u_aapl)} data points")
    logger.info(f"AAPL returns stats - Mean: {np.mean(aapl_Return):.6f}, Std: {np.std(aapl_Return):.6f}")
    logger.info(f"MSFT returns stats - Mean: {np.mean(msft_Return):.6f}, Std: {np.std(msft_Return):.6f}")
    
    return aapl_Return, msft_Return

def pepare_state_i(state, qc):
    """This function takes you from '000' -> state (e.g (010))"""
    for i, bit in enumerate(state):
        if bit == '1':
            qc.x(i)
    return qc

def create_Quantumcircuit(params, state):
    """This function creates circuit"""
    n_qubits = num_qubits
    layers = CONFIG['layers']
    
    qc = QuantumCircuit(n_qubits)  # We create a circuit with all qubit in '000'
    qc.name = "copula_circuit"  # Simple generic circuit name
    pepare_state_i(state, qc)  # We send '000' -> 'state'
    
    for i in range(layers):
        # Unitary parameterized gate
        qc.u(params[0 + i*12], params[1 + i*12], params[2 + i*12], 2)  
        qc.u(params[3 + i*12], params[4 + i*12], params[5 + i*12], 1)
        qc.u(params[6 + i*12], params[7 + i*12], params[8 + i*12], 0)
        qc.rxx(params[9 + i*12], 1, 0)
        qc.rxx(params[10 + i*12], 2, 1)
        qc.rxx(params[11 + i*12], 2, 0)
    
    return qc

def generate_all_possible_state(n):
    """Generate all possible binary states for n qubits."""
    if n <= 0:
        return []
    binary_combinations = product([0, 1], repeat=n)
    return ["".join(map(str, combination)) for combination in binary_combinations]

def create_realistic_noise_model(depol_1q=None, depol_2q=None, t1=None, t2=None, readout_error=None, gate_time=100):
    """
    Create a comprehensive realistic noise model with multiple error sources.
    
    Args:
        depol_1q: Single-qubit depolarizing error probability (0.0 to 1.0)
        depol_2q: Two-qubit depolarizing error probability (0.0 to 1.0)
        t1: T1 relaxation time in nanoseconds
        t2: T2 relaxation time in nanoseconds  
        readout_error: Readout error probability (0.0 to 1.0)
        gate_time: Gate time in nanoseconds
    
    Returns:
        NoiseModel: Comprehensive noise model
    """
    if not AER_AVAILABLE:
        raise ImportError("qiskit-aer is required for noise simulation")
    
    noise_model = NoiseModel()
    
    # 1. Single-qubit gate errors (depolarizing)
    if depol_1q and depol_1q > 0:
        error_depol_1q = depolarizing_error(depol_1q, 1)
        noise_model.add_all_qubit_quantum_error(error_depol_1q, ['u', 'x', 'y', 'z', 'h', 's', 't'])
    
    # 2. Two-qubit gate errors (depolarizing)
    if depol_2q and depol_2q > 0:
        error_2q = depolarizing_error(depol_2q, 2)
        noise_model.add_all_qubit_quantum_error(error_2q, ['rxx', 'ryy', 'rzz', 'cx', 'cz'])
    
    # 3. Thermal relaxation
    if t1 and t2 and t1 > 0 and t2 > 0:
        error_thermal = thermal_relaxation_error(t1, t2, gate_time)
        noise_model.add_all_qubit_quantum_error(error_thermal, ['u', 'x', 'y', 'z', 'h', 's', 't'])
    
    # 4. Readout errors
    if readout_error and readout_error > 0:
        readout_matrix = [[1-readout_error, readout_error], 
                         [readout_error, 1-readout_error]]
        for qubit in range(3):
            noise_model.add_readout_error(ReadoutError(readout_matrix), [qubit])
    
    return noise_model

def create_hardware_specific_noise_model(device_type='ibm_quantum'):
    """
    Create noise models based on real hardware specifications.
    
    Args:
        device_type: Hardware type for noise model
    
    Returns:
        NoiseModel: Hardware-specific noise model
    """
    if device_type == 'ibm_quantum':
        # IBM Quantum (e.g., Falcon, Eagle processors)
        return create_realistic_noise_model(
            depol_1q=0.0005,     # 0.05% 1-qubit depolarization error
            depol_2q=0.01,       # 1% 2-qubit depolarization error
            t1=100e3,            # 100 μs T1 relaxation time
            t2=80e3,             # 80 μs T2 dephasing time
            readout_error=0.01,  # 1% probability of readout error
            gate_time=100        # 100 ns gate execution time
        )

    elif device_type == 'google_sycamore':
        # Google Sycamore (53-qubit superconducting processor)
        return create_realistic_noise_model(
            depol_1q=0.0003,     # 0.03% 1-qubit gate error
            depol_2q=0.003,      # 0.3% 2-qubit gate error
            t1=50e3,             # 50 μs T1
            t2=40e3,             # 40 μs T2
            readout_error=0.02,  # 2% readout error
            gate_time=25         # 25 ns gate time
        )

    elif device_type == 'rigetti':
        # Rigetti Aspen (superconducting qubit architecture)
        return create_realistic_noise_model(
            depol_1q=0.001,      # 0.1% 1-qubit gate error
            depol_2q=0.02,       # 2% 2-qubit gate error
            t1=30e3,             # 30 μs T1
            t2=25e3,             # 25 μs T2
            readout_error=0.03,  # 3% readout error
            gate_time=200        # 200 ns gate time
        )

    elif device_type == 'ionq':
        # IonQ trapped-ion system
        return create_realistic_noise_model(
            depol_1q=0.0001,     # 0.01% 1-qubit error
            depol_2q=0.001,      # 0.1% 2-qubit error
            t1=1e6,              # 1,000,000 ns = 1 s T1
            t2=1e6,              # 1,000,000 ns = 1 s T2
            readout_error=0.01,  # 1% readout error
            gate_time=10000      # 10 μs gate time
        )

    elif device_type == 'quantinuum':
        # Quantinuum H1-1 (trapped-ion device)
        return create_realistic_noise_model(
            depol_1q=0.00005,    # 0.005% 1-qubit gate error
            depol_2q=0.0005,     # 0.05% 2-qubit gate error
            t1=1e6,              # 1 s T1
            t2=1e6,              # 1 s T2
            readout_error=0.005, # 0.5% readout error
            gate_time=5000       # 5 μs gate time
        )

    elif device_type == 'depolarizing_only_1q': 
        # Test case: Only 1-qubit depolarizing errors 
        return create_realistic_noise_model(
            depol_1q=0.1,        # 10% gate error (high for testing)
            depol_2q=None,      # Disable 2-qubit depolarizing
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )
    elif device_type == 'depolarizing_only_2q':
        # Test case: Only 2-qubit depolarizing errors
        return create_realistic_noise_model(
            depol_1q=None,      # Disable 1-qubit depolarizing
            depol_2q=0.1,       # 10% two-qubit gate error
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )
    elif device_type == 'thermal_only':
        # Test case: Only thermal relaxation
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=100e3,           # Enable thermal relaxation
            t2=80e3,            # Enable thermal relaxation
            readout_error=0,    # Disable readout
            gate_time=100
        )
    elif device_type == 'readout_only':
        # Test case: Only readout errors
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.5, # Enable readout errors
            gate_time=None
        )
    elif device_type == 'ideal':
        # No noise
        return None

    elif device_type == 'depolarizing_1q_000':
        # No 1-qubit depolarizing noise
        return create_realistic_noise_model(
            depol_1q=None,      # No 1-qubit depolarizing
            depol_2q=None,      # Disable 2-qubit depolarizing
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_1q_001':
        # 1-qubit depolarizing only: 0.1% error
        return create_realistic_noise_model(
            depol_1q=0.001,     # 0.1% 1-qubit error
                depol_2q=None,      # Disable 2-qubit depolarizing
                t1=None,            # Disable thermal relaxation
                t2=None,            # Disable thermal relaxation
                readout_error=0,    # Disable readout errors
                gate_time=None      # Not used
            )

    elif device_type == 'depolarizing_1q_005':
        # 1-qubit depolarizing only: 0.5% error
        return create_realistic_noise_model(
            depol_1q=0.005,     # 0.5% 1-qubit error
            depol_2q=None,      # Disable 2-qubit depolarizing
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_1q_01':
        # 1-qubit depolarizing only: 1% error
        return create_realistic_noise_model(
            depol_1q=0.01,      # 1% 1-qubit error
            depol_2q=None,      # Disable 2-qubit depolarizing
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_1q_02':
        # 1-qubit depolarizing only: 2% error
        return create_realistic_noise_model(
            depol_1q=0.02,      # 2% 1-qubit error
            depol_2q=None,      # Disable 2-qubit depolarizing
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_1q_05':
        # 1-qubit depolarizing only: 5% error
        return create_realistic_noise_model(
            depol_1q=0.05,      # 5% 1-qubit error
            depol_2q=None,      # Disable 2-qubit depolarizing
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_1q_10':
        # 1-qubit depolarizing only: 10% error
        return create_realistic_noise_model(
            depol_1q=0.1,       # 10% 1-qubit error
            depol_2q=None,      # Disable 2-qubit depolarizing
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_1q_15':
        # 1-qubit depolarizing only: 15% error
        return create_realistic_noise_model(
            depol_1q=0.15,      # 15% 1-qubit error
            depol_2q=None,      # Disable 2-qubit depolarizing
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_1q_20':
        # 1-qubit depolarizing only: 20% error
        return create_realistic_noise_model(
            depol_1q=0.2,       # 20% 1-qubit error
            depol_2q=None,      # Disable 2-qubit depolarizing
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_1q_30':
        # 1-qubit depolarizing only: 30% error
        return create_realistic_noise_model(
            depol_1q=0.3,       # 30% 1-qubit error
            depol_2q=None,      # Disable 2-qubit depolarizing
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )
    elif device_type == 'depolarizing_1q_40':
        return create_realistic_noise_model(depol_1q=0.40, depol_2q=None, t1=None, t2=None, readout_error=0, gate_time=None)
    elif device_type == 'depolarizing_1q_50':
        return create_realistic_noise_model(depol_1q=0.50, depol_2q=None, t1=None, t2=None, readout_error=0, gate_time=None)
    elif device_type == 'depolarizing_1q_60':
        return create_realistic_noise_model(depol_1q=0.60, depol_2q=None, t1=None, t2=None, readout_error=0, gate_time=None)
    elif device_type == 'depolarizing_1q_70':
        return create_realistic_noise_model(depol_1q=0.70, depol_2q=None, t1=None, t2=None, readout_error=0, gate_time=None)
    elif device_type == 'depolarizing_1q_80':
        return create_realistic_noise_model(depol_1q=0.80, depol_2q=None, t1=None, t2=None, readout_error=0, gate_time=None)
    elif device_type == 'depolarizing_1q_90':
        return create_realistic_noise_model(depol_1q=0.90, depol_2q=None, t1=None, t2=None, readout_error=0, gate_time=None)
    elif device_type == 'depolarizing_1q_100':
        return create_realistic_noise_model(depol_1q=1.00, depol_2q=None, t1=None, t2=None, readout_error=0, gate_time=None)
    
    elif device_type == 'depolarizing_2q_000':
    # No 2-qubit depolarizing noise
        return create_realistic_noise_model(
            depol_1q=None,      # Disable 1-qubit depolarizing
            depol_2q=None,      # No 2-qubit depolarizing
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_2q_001':
        # 2-qubit depolarizing only: 0.1% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable 1-qubit depolarizing
            depol_2q=0.001,     # 0.1% 2-qubit error
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_2q_005':
        # 2-qubit depolarizing only: 0.5% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable 1-qubit depolarizing
            depol_2q=0.005,     # 0.5% 2-qubit error
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_2q_01':
        # 2-qubit depolarizing only: 1% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable 1-qubit depolarizing
            depol_2q=0.01,      # 1% 2-qubit error
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_2q_02':
        # 2-qubit depolarizing only: 2% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable 1-qubit depolarizing
            depol_2q=0.02,      # 2% 2-qubit error
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_2q_05':
        # 2-qubit depolarizing only: 5% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable 1-qubit depolarizing
            depol_2q=0.05,      # 5% 2-qubit error
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_2q_10':
        # 2-qubit depolarizing only: 10% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable 1-qubit depolarizing
            depol_2q=0.1,       # 10% 2-qubit error
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_2q_15':
        # 2-qubit depolarizing only: 15% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable 1-qubit depolarizing
            depol_2q=0.15,      # 15% 2-qubit error
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_2q_20':
        # 2-qubit depolarizing only: 20% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable 1-qubit depolarizing
            depol_2q=0.2,       # 20% 2-qubit error
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'depolarizing_2q_30':
        # 2-qubit depolarizing only: 30% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable 1-qubit depolarizing
            depol_2q=0.3,       # 30% 2-qubit error
            t1=None,            # Disable thermal relaxation
            t2=None,            # Disable thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )
    elif device_type == 'depolarizing_2q_40':
        return create_realistic_noise_model(depol_1q=None, depol_2q=0.40, t1=None, t2=None, readout_error=0, gate_time=None)
    elif device_type == 'depolarizing_2q_50':
        return create_realistic_noise_model(depol_1q=None, depol_2q=0.50, t1=None, t2=None, readout_error=0, gate_time=None)
    elif device_type == 'depolarizing_2q_60':
        return create_realistic_noise_model(depol_1q=None, depol_2q=0.60, t1=None, t2=None, readout_error=0, gate_time=None)
    elif device_type == 'depolarizing_2q_70':
        return create_realistic_noise_model(depol_1q=None, depol_2q=0.70, t1=None, t2=None, readout_error=0, gate_time=None)
    elif device_type == 'depolarizing_2q_80':
        return create_realistic_noise_model(depol_1q=None, depol_2q=0.80, t1=None, t2=None, readout_error=0, gate_time=None)
    elif device_type == 'depolarizing_2q_90':
        return create_realistic_noise_model(depol_1q=None, depol_2q=0.90, t1=None, t2=None, readout_error=0, gate_time=None)
    elif device_type == 'depolarizing_2q_100':
        return create_realistic_noise_model(depol_1q=None, depol_2q=1.00, t1=None, t2=None, readout_error=0, gate_time=None)

    elif device_type == 'thermal_only_000':
        # No thermal relaxation noise
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # No thermal relaxation
            t2=None,            # No thermal relaxation
            readout_error=0,    # Disable readout errors
            gate_time=None      # Not used
        )

    elif device_type == 'thermal_only_001':
        # Thermal relaxation only: very long coherence
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=1000e3,          # 1000 μs T1
            t2=800e3,           # 800 μs T2
            readout_error=0,    # Disable readout
            gate_time=100       # 100 ns gate time
        )

    elif device_type == 'thermal_only_005':
        # Thermal relaxation only: long coherence
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=200e3,           # 200 μs T1
            t2=160e3,           # 160 μs T2
            readout_error=0,    # Disable readout
            gate_time=100       # 100 ns gate time
        )

    elif device_type == 'thermal_only_01':
        # Thermal relaxation only: medium-long coherence
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=100e3,           # 100 μs T1
            t2=80e3,            # 80 μs T2
            readout_error=0,    # Disable readout
            gate_time=100       # 100 ns gate time
        )

    elif device_type == 'thermal_only_02':
        # Thermal relaxation only: medium coherence
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=50e3,            # 50 μs T1
            t2=40e3,            # 40 μs T2
            readout_error=0,    # Disable readout
            gate_time=100       # 100 ns gate time
        )

    elif device_type == 'thermal_only_05':
        # Thermal relaxation only: short-medium coherence
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=20e3,            # 20 μs T1
            t2=16e3,            # 16 μs T2
            readout_error=0,    # Disable readout
            gate_time=100       # 100 ns gate time
        )

    elif device_type == 'thermal_only_10':
        # Thermal relaxation only: short coherence
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=10e3,            # 10 μs T1
            t2=8e3,             # 8 μs T2
            readout_error=0,    # Disable readout
            gate_time=100       # 100 ns gate time
        )

    elif device_type == 'thermal_only_15':
        # Thermal relaxation only: very short coherence
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=6.7e3,           # 6.7 μs T1
            t2=5.3e3,           # 5.3 μs T2
            readout_error=0,    # Disable readout
            gate_time=100       # 100 ns gate time
        )

    elif device_type == 'thermal_only_20':
        # Thermal relaxation only: extremely short coherence
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=5e3,             # 5 μs T1
            t2=4e3,             # 4 μs T2
            readout_error=0,    # Disable readout
            gate_time=100       # 100 ns gate time
        )

    elif device_type == 'thermal_only_30':
        # Thermal relaxation only: ultra-short coherence
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=3.3e3,           # 3.3 μs T1
            t2=2.7e3,           # 2.7 μs T2
            readout_error=0,    # Disable readout
            gate_time=100       # 100 ns gate time
        )
    elif device_type == 'thermal_only_40':
        return create_realistic_noise_model(depol_1q=None, depol_2q=None, t1=2.5e3, t2=2.0e3, readout_error=0, gate_time=100)
    elif device_type == 'thermal_only_50':
        return create_realistic_noise_model(depol_1q=None, depol_2q=None, t1=2.0e3, t2=1.6e3, readout_error=0, gate_time=100)
    elif device_type == 'thermal_only_60':
        return create_realistic_noise_model(depol_1q=None, depol_2q=None, t1=1.7e3, t2=1.3e3, readout_error=0, gate_time=100)
    elif device_type == 'thermal_only_70':
        return create_realistic_noise_model(depol_1q=None, depol_2q=None, t1=1.4e3, t2=1.1e3, readout_error=0, gate_time=100)
    elif device_type == 'thermal_only_80':
        return create_realistic_noise_model(depol_1q=None, depol_2q=None, t1=1.25e3, t2=1.0e3, readout_error=0, gate_time=100)
    elif device_type == 'thermal_only_90':
        return create_realistic_noise_model(depol_1q=None, depol_2q=None, t1=1.1e3, t2=0.9e3, readout_error=0, gate_time=100)
    elif device_type == 'thermal_only_100':
        return create_realistic_noise_model(depol_1q=None, depol_2q=None, t1=1.0e3, t2=0.8e3, readout_error=0, gate_time=100)
        
    elif device_type == 'readout_only_000':
        # No readout noise
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0,    # No readout error
            gate_time=None      # Not used
        )

    elif device_type == 'readout_only_001':
        # Readout errors only: 0.1% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.001, # 0.1% readout error
            gate_time=None      # Not used
        )

    elif device_type == 'readout_only_005':
        # Readout errors only: 0.5% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.005, # 0.5% readout error
            gate_time=None      # Not used
        )

    elif device_type == 'readout_only_01':
        # Readout errors only: 1% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.01,  # 1% readout error
            gate_time=None      # Not used
        )

    elif device_type == 'readout_only_02':
        # Readout errors only: 2% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.02,  # 2% readout error
            gate_time=None      # Not used
        )

    elif device_type == 'readout_only_05':
        # Readout errors only: 5% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.05,  # 5% readout error
            gate_time=None      # Not used
        )

    elif device_type == 'readout_only_10':
        # Readout errors only: 10% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.1,   # 10% readout error
            gate_time=None      # Not used
        )

    elif device_type == 'readout_only_15':
        # Readout errors only: 15% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.15,  # 15% readout error
            gate_time=None      # Not used
        )

    elif device_type == 'readout_only_20':
        # Readout errors only: 20% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.2,   # 20% readout error
            gate_time=None      # Not used
        )

    elif device_type == 'readout_only_30':
        # Readout errors only: 30% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.3,   # 30% readout error
            gate_time=None      # Not used
        )   

    elif device_type == 'readout_only_40':
        # Readout errors only: 10% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.4,   # 10% readout error
            gate_time=None      # Not used
        )

    elif device_type == 'readout_only_50':
        # Readout errors only: 15% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.5,  # 15% readout error
            gate_time=None      # Not used
        )

    elif device_type == 'readout_only_60':
        # Readout errors only: 20% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.6,   # 20% readout error
            gate_time=None      # Not used
        )

    elif device_type == 'readout_only_70':
        # Readout errors only: 30% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.7,   # 30% readout error
            gate_time=None      # Not used
        )

    elif device_type == 'readout_only_80':
        # Readout errors only: 15% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.8,  # 15% readout error
            gate_time=None      # Not used
        )

    elif device_type == 'readout_only_90':
        # Readout errors only: 20% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=0.9,   # 20% readout error
            gate_time=None      # Not used
        )

    elif device_type == 'readout_only_100':
        # Readout errors only: 30% error
        return create_realistic_noise_model(
            depol_1q=None,      # Disable depolarizing
            depol_2q=None,      # Disable depolarizing
            t1=None,            # Disable thermal
            t2=None,            # Disable thermal
            readout_error=1.0,   # 30% readout error
            gate_time=None      # Not used
        )
    
    else:
        raise ValueError(f"Unknown device type: {device_type}")

def run_circuit_with_realistic_noise(params, state, device_type='ibm_quantum', shots=1000):
    """
    Run quantum circuit with realistic hardware-specific noise models.
    
    Args:
        params: Circuit parameters
        state: Initial state
        device_type: Hardware type for noise model
        shots: Number of shots
    
    Returns:
        List of bitstrings from noisy simulation
    """
    if not AER_AVAILABLE:
        print("[WARN] qiskit-aer not available, using noiseless simulation")
        # Fallback to noiseless simulation
        qc = create_Quantumcircuit(params, state)
        qc.measure_all()
        sampler = StatevectorSampler()
        job = sampler.run([qc], shots=shots)
        result = job.result()
        return result[0].data['meas'].get_bitstrings()
    
    # Create circuit
    qc = create_Quantumcircuit(params, state)
    qc.measure_all()
    
    # Create hardware-specific noise model
    noise_model = create_hardware_specific_noise_model(device_type)
    
    if noise_model:
        simulator = AerSimulator(noise_model=noise_model)
        # Using {device_type} noise model
    else:
        simulator = AerSimulator()
        # Using noiseless simulation
    
    # Run simulation
    job = simulator.run([qc], shots=shots)
    result = job.result()
    
    # AerSimulator returns counts, we need to convert to bitstrings
    counts = result.get_counts()
    bitstrings = []
    for bitstring, count in counts.items():
        bitstrings.extend([bitstring] * count)
    
    return bitstrings

def run_Quantumcircuit_with_realistic_noise(params, shots=1_000, device_type='ibm_quantum'):
    """
    Run quantum circuit and get results with realistic noise injection.
    
    Args:
        params: Circuit parameters
        shots: Number of shots
        device_type: Hardware type for noise model
    
    Returns:
        tuple: (u_bitstrings, v_bitstrings) with realistic noise applied
    """
    logger.debug(f"Running quantum circuit with {shots} shots and {device_type} noise")
    
    u = []
    v = []
    all_possible_states = generate_all_possible_state(num_qubits)
    logger.debug(f"Generated {len(all_possible_states)} possible states: {all_possible_states}")
    
    # We need to run through all possible states
    for i, state in enumerate(all_possible_states): 
        logger.debug(f"Processing state {i+1}/{len(all_possible_states)}: {state}")
        
        # Get bitstrings with realistic noise
        qc_bitstrings = run_circuit_with_realistic_noise(params, state, device_type, shots)
        logger.debug(f"Got {len(qc_bitstrings)} bitstrings for state {state}")
        
        for bits in qc_bitstrings:
            # Add random bits to make them continuous
            variable1_bits = bits + "".join(str(e) for e in np.random.randint(0,2,size=20))
            variable2_bits = state + "".join(str(e) for e in np.random.randint(0,2,size=20))
            u.append(variable1_bits)
            v.append(variable2_bits)

    logger.debug(f"Quantum circuit completed with {device_type} noise. Generated {len(u)} u-values and {len(v)} v-values")
    return u, v

def transfrom_bitstring_to_copulaspace(bitstring):
    """This function transforms our bitstring to [0,1]"""
    num_bits = len(bitstring)
    variable1 = bitstring
    u = 1/2**(num_bits + 1)
    for i in range(num_bits):
        x_i = int(variable1[i])
        u += 1/2**(i+1) * x_i
    return u

def QC_prediction(params, shots=None, device_type='ibm_quantum'):
    """This gives us list of pair of (u,v) from the quantum circuit with realistic noise"""
    if shots is None:
        shots = CONFIG['shots']
    
    start_time = time.time()
    
    # Use the realistic noise quantum circuit function
    u_bits, v_bits = run_Quantumcircuit_with_realistic_noise(params, shots=shots, device_type=device_type)
    
    u = []
    v = []
    logger.debug("Transforming bitstring to copula space...")
    for i, (u_bit, v_bit) in enumerate(zip(u_bits, v_bits)):
        if i % 1000 == 0:  # Log progress every 1000 transformations
            logger.debug(f"Transformed {i}/{len(u_bits)} bitstrings")
        u_i = transfrom_bitstring_to_copulaspace(u_bit)
        v_i = transfrom_bitstring_to_copulaspace(v_bit)
        u.append(u_i)
        v.append(v_i)
    
    elapsed_time = time.time() - start_time
    logger.debug(f"QC prediction completed in {elapsed_time:.2f}s. Generated {len(u)} (u,v) pairs")
    logger.debug(f"U range: [{min(u):.6f}, {max(u):.6f}], V range: [{min(v):.6f}, {max(v):.6f}]")
    
    return u, v

def Kl_div(params, device_type='ibm_quantum'):
    """This function estimates the KL-divergence between our quantum data and the real data"""
    logger.debug(f"Calculating KL divergence with {device_type} noise...")
    start_time = time.time()
    
    n_u, n_v = 8, 8
    logger.debug(f"Creating histograms with {n_u}x{n_v} bins")
    
    # Create empirical histogram
    p_density, uedges, vedges = np.histogram2d(u_aapl, v_msft, bins=n_u, density=True)  # Estimates c_data(u,v)
    logger.debug(f"Empirical histogram created with shape {p_density.shape}")
    
    # Generate QC prediction with specified hardware noise
    u, v = QC_prediction(params, device_type=device_type)
    
    # Use the SAME bin edges for both histograms to ensure fair comparison
    q_density, _, _ = np.histogram2d(u, v, bins=[uedges, vedges], density=True)  # Estimates c_qc(u,v)
    logger.debug(f"QC histogram created with shape {q_density.shape}")
    
    du = (uedges[1:] - uedges[:-1])
    dv = (vedges[1:] - vedges[:-1])
    
    p = np.zeros((n_u, n_v))
    q = np.zeros((n_u, n_v))
    
    for i in range(n_u):
        for j in range(n_v):
            p[i,j] = p_density[i,j] * du[i] * dv[j]  # Estimates C_data(u,v)
            q[i,j] = q_density[i,j] * du[i] * dv[j]  # Estimates C_qc(u,v)
    
    logger.debug(f"Probability matrices created - P shape: {p.shape}, Q shape: {q.shape}")
    logger.debug(f"P range: [{p.min():.6f}, {p.max():.6f}], Q range: [{q.min():.6f}, {q.max():.6f}]")
            
    epsilon = 1e-6
    q_clipped = np.clip(q, epsilon, 1)  # This will help with division by zero error
    p_clipped = np.clip(p, epsilon, 1)  # This will help with division by zero error
    kl_div = np.sum(p_clipped * np.log(p_clipped/q_clipped))
    
    elapsed_time = time.time() - start_time
    logger.debug(f"KL divergence calculation completed in {elapsed_time:.2f}s. Result: {kl_div:.6f}")
    
    return kl_div

def callback(nfev, params, loss, stepsize, accepted):
    """Callback function for optimizers."""
    if nfev % 50 == 0:
        logger.info(f"Optimization iteration {nfev}, loss: {loss:.6f}, stepsize: {stepsize:.6f}, accepted: {accepted}")
    else:
        logger.debug(f"Optimization iteration {nfev}, loss: {loss:.6f}, stepsize: {stepsize:.6f}, accepted: {accepted}")

def load_existing_stability_results(hardware_type):
    """Load existing stability results for a hardware type if they exist."""
    results_file = os.path.join(OUTPUT_DIRS['data'], f'stability_results_{hardware_type}.json')
    
    if not os.path.exists(results_file):
        return None
    
    try:
        with open(results_file, 'r') as f:
            data = json.load(f)
        
        # Verify it's a valid stability results file
        if 'runs' in data and 'hardware_type' in data:
            return data
        else:
            logger.warning(f"File {results_file} exists but doesn't have expected format. Starting fresh.")
            return None
    except Exception as e:
        logger.warning(f"Error loading existing results from {results_file}: {e}. Starting fresh.")
        return None

def run_stability_optimization():
    """Run multiple optimizations per hardware type for stability analysis."""
    # Set global timestamp for this run
    global global_timestamp
    global_timestamp = get_timestamp()
    
    # Load data first
    logger.info("Loading empirical data...")
    load_data()
    
    num_runs = CONFIG.get('stability_runs', 100)
    logger.info("Starting stability optimization with multiple runs per hardware...")
    logger.info(f"Configuration: {CONFIG}")
    logger.info(f"Number of parameters: {num_params}")
    logger.info(f"Number of hardware types: {len(CONFIG['hardware_types'])}")
    logger.info(f"Number of runs per hardware: {num_runs}")
    
    # Dictionary to collect all results grouped by hardware type
    # Try to load existing results first
    all_results_by_hardware = {}
    for hw in CONFIG['hardware_types']:
        existing_data = load_existing_stability_results(hw)
        if existing_data and existing_data.get('runs'):
            existing_runs = existing_data['runs']
            all_results_by_hardware[hw] = existing_runs
            logger.info(f"  Loaded {len(existing_runs)} existing runs for {hw}")
        else:
            all_results_by_hardware[hw] = []
    
    # Determine how many runs are needed for each hardware
    runs_needed_by_hardware = {}
    for hw in CONFIG['hardware_types']:
        existing_count = len(all_results_by_hardware[hw])
        needed = max(0, num_runs - existing_count)
        runs_needed_by_hardware[hw] = needed
        
        if existing_count > 0:
            logger.info(f"  {hw}: {existing_count}/{num_runs} runs completed, {needed} runs needed")
        else:
            logger.info(f"  {hw}: Starting fresh ({needed} runs needed)")
    
    # Calculate total runs needed across all hardware
    total_runs_needed = sum(runs_needed_by_hardware.values())
    if total_runs_needed == 0:
        logger.info("=" * 80)
        logger.info("All runs already completed! No optimization needed.")
        logger.info("=" * 80)
        return
    
    logger.info(f"Total runs needed: {total_runs_needed}")
    logger.info("=" * 80)
    
    # Run optimization for each hardware type that needs more runs
    run_counter = 0
    for hardware_type in CONFIG['hardware_types']:
        existing_count = len(all_results_by_hardware[hardware_type])
        needed = runs_needed_by_hardware[hardware_type]
        
        if needed == 0:
            logger.info(f"Skipping {hardware_type}: already has {existing_count}/{num_runs} runs")
            continue
        
        logger.info("=" * 80)
        logger.info(f"Running {needed} additional runs for {hardware_type} ({existing_count}/{num_runs} already completed)")
        logger.info("=" * 80)
        
        # Run the needed number of optimizations for this hardware
        for i in range(needed):
            run_counter += 1
            actual_run_idx = existing_count + i  # Actual run index (continuing from where we left off)
            
            logger.info(f"  Run {i+1}/{needed} for {hardware_type} (overall: {actual_run_idx + 1}/{num_runs})")
            
            # Generate different random initial parameters for each run
            unique_seed = hash(f"stability_{hardware_type}_{actual_run_idx}_{time.time()}") % (2**31)
            np.random.seed(unique_seed)
            
            # Temporarily set CONFIG to only this hardware type for this run
            original_hardware_types = CONFIG['hardware_types']
            CONFIG['hardware_types'] = [hardware_type]
            
            try:
                # Call the standard run_optimization function
                results = run_optimization(use_random_init=True)
                
                # Extract result for this hardware type
                for opt_name, result_data in results.items():
                    if result_data.get('hardware_type') == hardware_type:
                        # Convert to JSON-serializable format
                        run_result = {
                            'run_index': actual_run_idx,
                            'optimizer': result_data.get('optimizer', 'SPSA'),
                            'hardware_type': hardware_type,
                            'final_params': result_data['final_params'].tolist() if isinstance(result_data.get('final_params'), np.ndarray) else result_data.get('final_params'),
                            'final_loss': float(result_data['final_loss']) if result_data.get('final_loss') is not None else None,
                            'initial_loss': float(result_data.get('initial_loss', 0)),
                            'initial_loss_no_noise': float(result_data.get('initial_loss_no_noise', 0)),
                            'loss_history': [float(x) for x in result_data.get('loss_history', [])],
                            'time': result_data.get('time', 0),
                            'success': result_data.get('success', False)
                        }
                        all_results_by_hardware[hardware_type].append(run_result)
                        
                        # Save results after EACH run (incremental saving)
                        save_stability_results(hardware_type, all_results_by_hardware[hardware_type], is_final=False)
                        logger.info(f"    Saved: {hardware_type} now has {len(all_results_by_hardware[hardware_type])}/{num_runs} runs")
                        break
            finally:
                # Restore original hardware types list
                CONFIG['hardware_types'] = original_hardware_types
    
    # Save final results for each hardware type
    for hardware_type, hardware_results in all_results_by_hardware.items():
        if hardware_results:
            save_stability_results(hardware_type, hardware_results, is_final=True)
            
            # Log summary for this hardware
            successful_runs = sum(1 for r in hardware_results if r['success'])
            final_losses = [r['final_loss'] for r in hardware_results if r['success'] and r['final_loss'] is not None]
            
            logger.info(f"\n{hardware_type} Summary:")
            logger.info(f"  Successful runs: {successful_runs}/{num_runs}")
            if final_losses:
                logger.info(f"  Final loss - Mean: {np.mean(final_losses):.6f}, Std: {np.std(final_losses):.6f}")
                logger.info(f"  Final loss - Min: {np.min(final_losses):.6f}, Max: {np.max(final_losses):.6f}")
    
    logger.info("=" * 80)
    logger.info("All stability optimization runs completed!")
    logger.info("=" * 80)

def save_stability_results(hardware_type, hardware_results, is_final=True):
    """Save stability optimization results for a specific hardware type."""
    results_file = os.path.join(OUTPUT_DIRS['data'], f'stability_results_{hardware_type}.json')
    
    # Prepare data for saving
    results_data = {
        'hardware_type': hardware_type,
        'timestamp': global_timestamp,
        'num_runs': len(hardware_results),
        'config': {
            'max_iterations': CONFIG['max_iterations'],
            'shots': CONFIG['shots'],
            'n_qubits': num_qubits,
            'num_params': num_params,
            'layers': CONFIG['layers']
        },
        'runs': hardware_results
    }
    
    # Save as JSON
    with open(results_file, 'w') as f:
        json.dump(results_data, f, indent=2, default=str)
    
    if is_final:
        logger.info(f"Final results saved for {hardware_type}: {results_file}")
    else:
        logger.info(f"Incremental save: {hardware_type} ({len(hardware_results)} runs so far)")

def run_optimization(use_random_init=False):
    """Run optimization with multiple hardware types (original single-run version).
    
    Args:
        use_random_init: If True, use random initial parameters. If False, use fixed seed (42).
    """
    # Set global timestamp for this run (only if not already set)
    global global_timestamp
    if global_timestamp is None:
        global_timestamp = get_timestamp()
    
    # Load data first (only if not already loaded)
    if u_aapl is None or v_msft is None:
        logger.info("Loading empirical data...")
        load_data()
    
    if not use_random_init:
        logger.info("Starting optimization with multiple hardware types...")
        logger.info(f"Configuration: {CONFIG}")
        logger.info(f"Number of parameters: {num_params}")
        logger.info(f"Number of hardware types: {len(CONFIG['hardware_types'])}")
    
    # Set up optimizers to test - SPSA only
    optimizers_to_run = ['SPSA']
    
    # Generate initial parameters
    if use_random_init:
        # Use random seed (already set by caller)
        init_params = np.random.uniform(0, 2*np.pi, num_params)
        # Reduced logging for stability mode
    else:
        # Generate ONE set of initial parameters for ALL optimizers to ensure fair comparison
        np.random.seed(42)  # Use fixed seed for reproducible initial parameters
        init_params = np.random.uniform(0, 2*np.pi, num_params)
        logger.info(f"Using SAME initial parameters for all optimizers: [{init_params.min():.6f}, {init_params.max():.6f}]")
    
    results = {}
    maxiter = CONFIG['max_iterations']
    total_runs = len(optimizers_to_run) * len(CONFIG['hardware_types'])
    current_run = 0
    
    if not use_random_init:
        logger.info(f"Total optimization runs: {total_runs}")
        logger.info("=" * 80)
    
    # In stability mode, use main logger. In normal mode, create separate loggers per hardware
    if use_random_init:
        # Reuse main logger in stability mode (less verbose)
        hw_logger = logger
    else:
        # Create loggers once per hardware type in normal mode
        hardware_loggers = {hw: setup_logging(hw) for hw in CONFIG['hardware_types']}
    
    for opt in optimizers_to_run:
        for hardware_type in CONFIG['hardware_types']:
            current_run += 1
            opt_hardware_name = f"{opt}_{hardware_type}"
            
            # Get appropriate logger
            if not use_random_init:
                hw_logger = hardware_loggers[hardware_type]
            
            if use_random_init:
                # In stability mode, show progress but less verbose
                logger.info(f"  [{current_run}/{total_runs}] {hardware_type}...")
            else:
                hw_logger.info(f"\nRun {current_run}/{total_runs}: {opt_hardware_name}")
                hw_logger.info(f"Hardware type: {hardware_type}")
                hw_logger.info(f"Using same initial parameters: [{init_params.min():.6f}, {init_params.max():.6f}]")
            
            # Calculate initial loss with the same hardware type as the optimization
            if not use_random_init:
                hw_logger.info(f"Calculating initial KL divergence for {opt_hardware_name}...")
            initial_loss = Kl_div(init_params, device_type=hardware_type)
            if not use_random_init:
                hw_logger.info(f"Initial KL divergence (with {hardware_type} noise): {initial_loss:.6f}")
            
            # Also calculate initial loss without noise for comparison
            initial_loss_no_noise = Kl_div(init_params, device_type='ideal')
            if not use_random_init:
                hw_logger.info(f"Initial KL divergence (no noise): {initial_loss_no_noise:.6f}")
                hw_logger.info(f"Difference (noise effect): {initial_loss_no_noise - initial_loss:.6f}")
            
            # Set context for logging
            global CURRENT_OPTIMIZER, CURRENT_HARDWARE_TYPE
            CURRENT_OPTIMIZER = opt
            CURRENT_HARDWARE_TYPE = hardware_type
            
            # Initialize loss history with the initial loss
            loss_history = [initial_loss]
            start_time = time.time()
            iteration_start_time = time.time()  # Track time for iteration logging
            result = None
            success = True
            
            if opt == 'SPSA':
                if SPSA is None:
                    logger.warning("Skipping SPSA: not available.")
                    continue
                    
                # Capture use_random_init for the callback
                _use_random_init = use_random_init
                _hardware_type = hardware_type
                _last_log_time = [iteration_start_time]  # Track last log time to calculate time per iteration
                _last_logged_iteration = [0]  # Track last logged iteration
                
                def spsa_callback(nfev, params, loss, stepsize, accepted):
                    loss_history.append(loss)
                    # Log every iteration in real-time (SPSA calls callback 3x per iteration)
                    # Reduce logging frequency in stability mode
                    if _use_random_init:
                        # In stability mode, log every 10 iterations to show progress
                        if nfev % 30 == 0:  # Every 10 iterations (3x per iteration)
                            actual_iteration = nfev // 3
                            current_time = time.time()
                            
                            # Calculate time per iteration (time since last log / iterations since last log)
                            iterations_since_last = actual_iteration - _last_logged_iteration[0]
                            if iterations_since_last > 0:
                                time_per_iter = (current_time - _last_log_time[0]) / iterations_since_last
                            else:
                                time_per_iter = 0
                            
                            # Update tracking
                            _last_log_time[0] = current_time
                            _last_logged_iteration[0] = actual_iteration
                            
                            # Use print instead of logger to avoid file handler issues in callbacks
                            try:
                                msg = (f"    {_hardware_type}: Iteration {actual_iteration}/{maxiter}, "
                                      f"Loss = {loss:.6f}, Time/iter = {time_per_iter:.2f}s")
                                print(msg)
                                # Also try to log, but don't fail if it doesn't work
                                try:
                                    logger.info(msg)
                                except Exception:
                                    pass
                            except Exception:
                                pass  # Silently continue in stability mode
                    else:
                        # Normal mode: log every iteration
                        if nfev % 3 == 0:
                            actual_iteration = nfev // 3
                            current_time = time.time()
                            
                            # Calculate time per iteration
                            iterations_since_last = actual_iteration - _last_logged_iteration[0]
                            if iterations_since_last > 0:
                                time_per_iter = (current_time - _last_log_time[0]) / iterations_since_last
                            else:
                                time_per_iter = 0
                            
                            # Update tracking
                            _last_log_time[0] = current_time
                            _last_logged_iteration[0] = actual_iteration
                            
                            try:
                                msg = (f"Iteration {actual_iteration}/{maxiter}: Loss = {loss:.6f}, "
                                      f"Time/iter = {time_per_iter:.2f}s")
                                hw_logger.info(msg)
                            except (OSError, IOError, Exception) as e:
                                # If logging fails, print to console and continue
                                print(f"Iteration {actual_iteration}/{maxiter}: Loss = {loss:.6f}, "
                                      f"Time/iter = {time_per_iter:.2f}s (logging error: {e})")
                        
                # Create a wrapper function that passes the hardware type
                def kl_div_with_hardware(params):
                    return Kl_div(params, device_type=hardware_type)
                        
                optimizer = SPSA(maxiter=maxiter, callback=spsa_callback)
                result = optimizer.minimize(fun=kl_div_with_hardware, x0=init_params)
                final_params = result.x
                final_loss = result.fun
                
            else:
                logger.warning(f"Unknown optimizer: {opt}")
                success = False
                final_params = None
                final_loss = None
                    
            elapsed = time.time() - start_time
            
            # Store results with hardware type information
            results[opt_hardware_name] = {
                'optimizer': opt,
                'hardware_type': hardware_type,
                'final_params': final_params,
                'final_loss': final_loss,
                'initial_loss': initial_loss,
                'initial_loss_no_noise': initial_loss_no_noise,
                'loss_history': loss_history,
                'time': elapsed,
                'success': success
            }
            
            if use_random_init:
                # In stability mode, show completion with final loss
                if success:
                    logger.info(f"    {hardware_type}: Completed in {elapsed:.1f}s, Final loss: {final_loss:.6f}")
                else:
                    logger.warning(f"    {hardware_type}: Failed after {elapsed:.1f}s")
            else:
                hw_logger.info(f"{opt_hardware_name} finished in {elapsed:.2f} seconds. Final loss: {final_loss}")
                logger.info("-" * 60)
    
    if not use_random_init:
        logger.info("=" * 80)
        logger.info("All optimization runs completed!")
        logger.info(f"Total successful runs: {sum(1 for r in results.values() if r['success'])}/{len(results)}")
    
    return results

def save_results(results):
    """Save optimization results with metadata."""
    logger.info("Saving optimization results...")
    logger.info(f"Global timestamp: {global_timestamp}")
    logger.info(f"Results keys: {list(results.keys())}")
    logger.info(f"Data directory: {OUTPUT_DIRS['data']}")
    
    # Add metadata to results
    results_with_metadata = {
        'timestamp': global_timestamp,
        'config': CONFIG,
        'num_qubits': num_qubits,
        'num_params': num_params,
        'optimization_results': results
    }
    
    # Save results as pickle
    results_file = os.path.join(OUTPUT_DIRS['data'], f'{global_timestamp}_optimization_results_all_hardware.pkl')
    logger.info(f"Pickle file path: {results_file}")
    with open(results_file, 'wb') as f:
        pickle.dump(results_with_metadata, f)
    logger.info(f"Results saved as pickle: {results_file}")
    
    # Save results as JSON (convert numpy arrays to lists for JSON compatibility)
    results_file_json = os.path.join(OUTPUT_DIRS['data'], f'{global_timestamp}_optimization_results_all_hardware.json')
    logger.info(f"JSON file path: {results_file_json}")
    
    # Create JSON-compatible version
    json_results = results_with_metadata.copy()
    for key, result_data in json_results['optimization_results'].items():
        if isinstance(result_data, dict) and 'final_params' in result_data:
            if isinstance(result_data['final_params'], np.ndarray):
                result_data['final_params'] = result_data['final_params'].tolist()
    
    with open(results_file_json, 'w') as f:
        json.dump(json_results, f, indent=2, default=str)
    logger.info(f"Results saved as JSON: {results_file_json}")
    
    # Log summary for all optimizers
    logger.info("\n" + "="*80)
    logger.info("OPTIMIZATION SUMMARY")
    logger.info("="*80)
    logger.info(f"{'Optimizer':<15} {'Hardware':<15} {'Init Loss':<12} {'Init (no noise)':<15} {'Final Loss':<12} {'Time (s)':<10} {'Success':<8}")
    logger.info("-"*80)
    
    for opt_name, opt_result in results.items():
        if opt_result['success'] and opt_result['final_params'] is not None:
            logger.info(f"{opt_name:<15} {opt_result['hardware_type']:<15} {opt_result['initial_loss']:<12.6f} {opt_result['initial_loss_no_noise']:<15.6f} {opt_result['final_loss']:<12.6f} {opt_result['time']:<10.2f} {opt_result['success']:<8}")
        else:
            logger.info(f"{opt_name:<15} {opt_result['hardware_type']:<15} {'FAILED':<12} {'FAILED':<15} {'FAILED':<12} {opt_result.get('time', 0):<10.2f} {opt_result['success']:<8}")
    
    # Count successful optimizers
    successful_count = sum(1 for r in results.values() if r['success'] and r['final_params'] is not None)
    logger.info(f"\nSuccessful optimizers: {successful_count}/{len(results)}")

def main():
    """Main execution function."""
    global logger, global_timestamp
    
    # Set global timestamp once at the start
    global_timestamp = get_timestamp()
    
    # Setup logging
    logger = setup_logging()
    
    logger.info("=" * 60)
    logger.info("Realistic Quantum Noise Optimization")
    logger.info("=" * 60)
    
    # Check if stability mode is enabled
    use_stability_mode = CONFIG.get('stability_runs', 0) > 0
    
    try:
        # Load data
        load_data()
        
        if use_stability_mode:
            # Run stability optimization (multiple runs per hardware)
            logger.info("Running in STABILITY MODE (multiple runs per hardware)")
            run_stability_optimization()
            
            logger.info("=" * 60)
            logger.info("Stability optimization completed successfully!")
            logger.info(f"Results saved in: {OUTPUT_DIRS['data']}")
            logger.info("=" * 60)
        else:
            # Run standard optimization (single run per hardware)
            logger.info("Running in STANDARD MODE (single run per hardware)")
            results = run_optimization()
            if results:
                # Save results
                save_results(results)

                logger.info("=" * 60)
                logger.info("Optimization completed successfully!")
                logger.info(f"Results saved in: {OUTPUT_DIRS['data']}")
                logger.info(f"Figures saved in: {OUTPUT_DIRS['figures']}")
                logger.info("=" * 60)
            else:
                logger.error("Optimization failed")
            
    except Exception as e:
        logger.error(f"Script failed with error: {e}")
        logger.exception("Full traceback:")
        raise

if __name__ == "__main__":
    main()
