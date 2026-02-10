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
    'hardware_types': [
        'ideal',
        'ibm_quantum',
        'google_sycamore', 
        'rigetti',
        'ionq',
        # 'depolarizing_only_1q', 
        # 'depolarizing_only_2q', 
        # 'thermal_only', 
        # 'readout_only'
    ],
    'hardware_types_1q' : [
        'depolarizing_1q_000',
        'depolarizing_1q_001',
        'depolarizing_1q_005',
        'depolarizing_1q_01',
        'depolarizing_1q_02',
        'depolarizing_1q_05',
        'depolarizing_1q_10',
        'depolarizing_1q_15',
        'depolarizing_1q_20',
        'depolarizing_1q_30',
        'depolarizing_1q_40',
        'depolarizing_1q_50',
        'depolarizing_1q_60',
        'depolarizing_1q_70',
        'depolarizing_1q_80',
        'depolarizing_1q_90',
        'depolarizing_1q_100'
    ],

    'hardware_types_2q' : [
        'depolarizing_2q_000',
        'depolarizing_2q_001',
        'depolarizing_2q_005',
        'depolarizing_2q_01',
        'depolarizing_2q_02',
        'depolarizing_2q_05',
        'depolarizing_2q_10',
        'depolarizing_2q_15',
        'depolarizing_2q_20',
        'depolarizing_2q_30',
        'depolarizing_2q_40',
        'depolarizing_2q_50',
        'depolarizing_2q_60',
        'depolarizing_2q_70',
        'depolarizing_2q_80',
        'depolarizing_2q_90',
        'depolarizing_2q_100',
    ],
    'hardware_types_thermal' : [
        'thermal_only_000',
        'thermal_only_001',
        'thermal_only_005',
        'thermal_only_01',
        'thermal_only_02',
        'thermal_only_05',
        'thermal_only_10',
        'thermal_only_15',
        'thermal_only_20',
        'thermal_only_30',
        'thermal_only_40',
        'thermal_only_50',
        'thermal_only_60',
        'thermal_only_70',
        'thermal_only_80',
        'thermal_only_90',
        'thermal_only_100',
    ],
    'hardware_types_readout': [
        'readout_only_000',
        'readout_only_001', 
        'readout_only_005',
        'readout_only_01',
        'readout_only_02',
        'readout_only_05',
        'readout_only_10',
        'readout_only_15',
        'readout_only_20',
        'readout_only_30',
        'readout_only_40',
        'readout_only_50',
        'readout_only_60',
        'readout_only_70',
        'readout_only_80',
        'readout_only_90',
        'readout_only_100',
    ]

}

CONFIG['hardware_types'] = CONFIG['hardware_types'] 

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

def run_optimization():
    """Run optimization with multiple hardware types."""
    # Set global timestamp for this run
    global global_timestamp
    global_timestamp = get_timestamp()
    
    # Load data first
    logger.info("Loading empirical data...")
    load_data()
    
    logger.info("Starting optimization with multiple hardware types...")
    logger.info(f"Configuration: {CONFIG}")
    logger.info(f"Number of parameters: {num_params}")
    logger.info(f"Number of hardware types: {len(CONFIG['hardware_types'])}")
    
    # Set up optimizers to test - SPSA only
    optimizers_to_run = ['SPSA']
    
    # Generate ONE set of initial parameters for ALL optimizers to ensure fair comparison
    np.random.seed(42)  # Use fixed seed for reproducible initial parameters
    init_params = np.random.uniform(0, 2*np.pi, num_params)
    logger.info(f"Using SAME initial parameters for all optimizers: [{init_params.min():.6f}, {init_params.max():.6f}]")
    
    results = {}
    maxiter = CONFIG['max_iterations']
    total_runs = len(optimizers_to_run) * len(CONFIG['hardware_types'])
    current_run = 0
    
    logger.info(f"Total optimization runs: {total_runs}")
    logger.info("=" * 80)
    
    for opt in optimizers_to_run:
        for hardware_type in CONFIG['hardware_types']:
            current_run += 1
            opt_hardware_name = f"{opt}_{hardware_type}"
            
            # Create separate logger for this hardware type
            hw_logger = setup_logging(hardware_type)
            
            hw_logger.info(f"\nRun {current_run}/{total_runs}: {opt_hardware_name}")
            hw_logger.info(f"Hardware type: {hardware_type}")
            hw_logger.info(f"Using same initial parameters: [{init_params.min():.6f}, {init_params.max():.6f}]")
            
            # Calculate initial loss with the same hardware type as the optimization
            hw_logger.info(f"Calculating initial KL divergence for {opt_hardware_name}...")
            initial_loss = Kl_div(init_params, device_type=hardware_type)
            hw_logger.info(f"Initial KL divergence (with {hardware_type} noise): {initial_loss:.6f}")
            
            # Also calculate initial loss without noise for comparison
            initial_loss_no_noise = Kl_div(init_params, device_type='ideal')
            hw_logger.info(f"Initial KL divergence (no noise): {initial_loss_no_noise:.6f}")
            hw_logger.info(f"Difference (noise effect): {initial_loss_no_noise - initial_loss:.6f}")
            
            # Set context for logging
            global CURRENT_OPTIMIZER, CURRENT_HARDWARE_TYPE
            CURRENT_OPTIMIZER = opt
            CURRENT_HARDWARE_TYPE = hardware_type
            
            # Initialize loss history with the initial loss
            loss_history = [initial_loss]
            start_time = time.time()
            result = None
            success = True
            
            if opt == 'SPSA':
                if SPSA is None:
                    logger.warning("Skipping SPSA: not available.")
                    continue
                    
                def spsa_callback(nfev, params, loss, stepsize, accepted):
                    loss_history.append(loss)
                    # Log every iteration in real-time (SPSA calls callback 3x per iteration)
                    if nfev % 3 == 0:
                        actual_iteration = nfev // 3
                        try:
                            hw_logger.info(f"Iteration {actual_iteration}/{maxiter}: Loss = {loss:.6f}")
                        except (OSError, IOError) as e:
                            # If logging fails, print to console and continue
                            print(f"Iteration {actual_iteration}/{maxiter}: Loss = {loss:.6f} (logging error: {e})")
                        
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
            
            hw_logger.info(f"{opt_hardware_name} finished in {elapsed:.2f} seconds. Final loss: {final_loss}")
            logger.info("-" * 60)
    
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
    
    try:
        # Load data
        load_data()
        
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
