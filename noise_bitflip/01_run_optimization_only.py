#!/usr/bin/env python3
"""
Stock Price Quantum Copula Optimization Script
Transformed from Jupyter notebook with organized output.
"""

import os
import time
import pickle
import json
import logging
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid tkinter issues
import matplotlib.pyplot as plt
from scipy import stats
# from scipy.optimize import minimize  # Not needed for SPSA-only version
from itertools import product
# from tqdm import tqdm  # Not needed for SPSA-only version
import random

# Setup logging
def setup_logging():
    """Setup logging configuration."""
    if global_timestamp is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
    else:
        timestamp = global_timestamp
    log_file = os.path.join(OUTPUT_DIRS['logs'], f'optimization_{timestamp}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

logger = None  # Will be initialized in main()

def get_timestamp():
    """Generate a timestamp string for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

# Qiskit imports
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives import StatevectorSampler
from qiskit.visualization import plot_histogram, plot_state_city

# Try to import optimizers
try:
    from qiskit_algorithms.optimizers import SPSA
except ImportError:
    print("Warning: SPSA optimizer not available")
    SPSA = None

try:
    import torch
    from torch.optim import Adam
except ImportError:
    print("Warning: PyTorch not available")
    torch = None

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
    'shots': 3_000,
    'max_iterations': 500,  
    'n_qubits': 3,
    'layers': 3,
    'p_value_samples': 50,  # Number of samples for p-value analysis
    'noise_seed': 42,  # Random seed for reproducible noise
    'noise_levels': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # Noise levels to test
    # 'noise_levels': [0.0, 0.1]  # Noise levels to test
}

# Global variables (matching notebook)
aapl_daily = None
msft_daily = None
aapl_Return = None
msft_Return = None
u_aapl = None
v_msft = None
num_qubits = 3
num_params = 31
global_timestamp = None  # Will be set once at the start of main()

# Global counter for scipy optimizers
# scipy_iter_count = 0  # Not needed for SPSA-only version

# Noise tracking statistics
NOISE_STATS = {
    'total_calls': 0,
    'total_bits_processed': 0,
    'total_bits_flipped': 0,
    'last_call_bits': 0,
    'last_call_flips': 0,
}

# Context for logging
CURRENT_OPTIMIZER = None
CURRENT_NOISE_LEVEL = None

# def make_recording_objective(noise_level, loss_history_ref):
#     """Return an objective function that appends each evaluation loss to loss_history_ref."""
#     def _obj(params):
#         loss_val = Kl_div(params, error_rate=noise_level)
#         loss_history_ref.append(loss_val)
#         return loss_val
#     return _obj

def reset_noise_stats():
    """Reset global noise statistics."""
    NOISE_STATS.update({
        'total_calls': 0,
        'total_bits_processed': 0,
        'total_bits_flipped': 0,
        'last_call_bits': 0,
        'last_call_flips': 0,
    })

def get_noise_stats():
    """Return a shallow copy of current noise statistics."""
    return dict(NOISE_STATS)

def _record_noise_call(bits_len, flips):
    """Record stats for a single inject_bit_flip_noise call."""
    NOISE_STATS['total_calls'] += 1
    NOISE_STATS['total_bits_processed'] += bits_len
    NOISE_STATS['total_bits_flipped'] += flips
    NOISE_STATS['last_call_bits'] = bits_len
    NOISE_STATS['last_call_flips'] = flips

def find_latest_results():
    """Find the most recent optimization results file."""
    data_dir = OUTPUT_DIRS['data']
    if not os.path.exists(data_dir):
        return None
    
    # Look for pickle files with timestamp pattern
    pickle_files = [f for f in os.listdir(data_dir) if f.endswith('_optimization_results.pkl')]
    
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


def load_latest_results():
    """Load the most recent optimization results."""
    latest_file = find_latest_results()
    
    if latest_file is None:
        logger.warning("No previous optimization results found.")
        return None
    
    return load_results(latest_file)


def load_data():
    """Load and prepare stock price data - EXACTLY matching the notebook."""
    global aapl_daily, msft_daily, aapl_Return, msft_Return, u_aapl, v_msft
    
    logger.info("Loading stock price data...")
    
    # Load AAPL data - EXACTLY like notebook
    logger.info(f"Loading AAPL data from {os.path.join(PARENT_DIR, 'data_input', 'AAPL.csv')}")
    aapl_daily = pd.read_csv(os.path.join(PARENT_DIR, 'data_input', 'AAPL.csv'))
    aapl_daily = aapl_daily[aapl_daily['Date'] >= CONFIG['start_date']]
    aapl_daily = aapl_daily[aapl_daily['Date'] <= CONFIG['end_date']]
    logger.info(f"AAPL data filtered: {len(aapl_daily)} records from {CONFIG['start_date']} to {CONFIG['end_date']}")
    
    # Load MSFT data - EXACTLY like notebook
    logger.info(f"Loading MSFT data from {os.path.join(PARENT_DIR, 'data_input', 'MSFT.csv')}")
    msft_daily = pd.read_csv(os.path.join(PARENT_DIR, 'data_input', 'MSFT.csv'))
    msft_daily = msft_daily[msft_daily['Date'] >= CONFIG['start_date']]
    msft_daily = msft_daily[msft_daily['Date'] <= CONFIG['end_date']]
    logger.info(f"MSFT data filtered: {len(msft_daily)} records from {CONFIG['start_date']} to {CONFIG['end_date']}")
    
    # Extract Close prices - EXACTLY like notebook
    aapl_daily = aapl_daily['Close'].to_numpy()
    msft_daily = msft_daily['Close'].to_numpy()
    
    # Calculate returns - EXACTLY like notebook
    logger.info("Calculating returns...")
    aapl_Return = (aapl_daily[1:] - aapl_daily[:-1]) / aapl_daily[:-1]
    msft_Return = (msft_daily[1:] - msft_daily[:-1]) / msft_daily[:-1]
    
    # Apply PIT - EXACTLY like notebook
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
    """This function take you from '000' -> state (e.g (010))"""
    for i, bit in enumerate(state):
        if bit == '1':
            qc.x(i)
    return qc

def create_Quantumcircuit(params, state):
    """This function creates circuit"""
    n_qubits = num_qubits
    layers = CONFIG['layers']
    
    qc = QuantumCircuit(n_qubits)  # We create a circuit with all qubit in '000'
    pepare_state_i(state, qc)  # We send '000' -> 'state'
    
    for i in range(layers):
        # Unitary parameterized gate
        qc.u(params[0 + i*10], params[1 + i*10], params[2 + i*10], 2)  
        qc.u(params[3 + i*10], params[4 + i*10], params[5 + i*10], 1)
        qc.u(params[6 + i*10], params[7 + i*10], params[8 + i*10], 0)
        qc.rxx(params[8 + i*10], 1, 0)
        qc.rxx(params[9 + i*10], 2, 1)
        qc.rxx(params[10 + i*10], 2, 0)
    
    return qc

def generate_all_possible_state(n):
    """example: 
    generate_binary_strings(3): 
    ['000', 001, 010, , 011, 100, 101, 110, 111]
    """
    if n <= 0:
        return []  # Return an empty list for invalid lengths
    binary_combinations = product([0, 1], repeat=n)
    return ["".join(map(str, combination)) for combination in binary_combinations]

def inject_bit_flip_noise(bitstring, error_rate):
    """
    Inject independent bit flip errors into a bitstring.
    
    Args:
        bitstring (str): Input bitstring
        error_rate (float): Probability of flipping each bit (0.0 to 1.0)
    
    Returns:
        str: Bitstring with potential bit flips
    """
    if error_rate <= 0.0:
        _record_noise_call(len(bitstring), 0)
        return bitstring
    
    # Convert to list for modification
    bits = list(bitstring)
    
    # Apply independent bit flips
    flips = 0
    rand = random.random
    for i in range(len(bits)):
        if rand() < error_rate:
            flips += 1
            bits[i] = '1' if bits[i] == '0' else '0'
    
    _record_noise_call(len(bits), flips)
    return ''.join(bits)

def run_Quantumcircuit_with_noise(params, shots=1_000, error_rate=0.0):
    """
    Run quantum circuit and get results with noise injection.
    
    Args:
        params: Circuit parameters
        shots: Number of shots
        error_rate: Bit flip error rate (0.0 to 1.0)
    
    Returns:
        tuple: (u_bitstrings, v_bitstrings) with noise applied
    """
    logger.debug(f"Running quantum circuit with {shots} shots and error_rate={error_rate}")
    
    # CRITICAL FIX: Don't set a fixed seed for noise - let it be truly stochastic
    # The previous implementation set random.seed(CONFIG['noise_seed']) which made
    # the noise deterministic and identical across all runs - this is wrong!
    # For truly stochastic noise, we should not set a fixed seed here.
    
    u = []
    v = []
    reset_noise_stats()
    all_possible_states = generate_all_possible_state(num_qubits)
    logger.debug(f"Generated {len(all_possible_states)} possible states: {all_possible_states}")
    
    # We need to run through all posible state, this gives us '000' -> 'state' and the 'state' is variable (v)
    for i, state in enumerate(all_possible_states): 
        logger.debug(f"Processing state {i+1}/{len(all_possible_states)}: {state}")
        qc = create_Quantumcircuit(params, state)
        qc.measure_all()
        sampler = StatevectorSampler()
        job = sampler.run([qc], shots=shots)
        result = job.result()
        
        # This gives us 'u'
        qc_bitstrings = result[0].data['meas'].get_bitstrings()
        logger.debug(f"Got {len(qc_bitstrings)} bitstrings for state {state}")
        
        for bits in qc_bitstrings:
            # The 'bits' string contains only the 3 qubit measurements (e.g., "010")
            noisy_qubits = inject_bit_flip_noise(bits, error_rate)
            
            # Add random bits AFTER noise injection to make them continuous
            variable1_bits = noisy_qubits + "".join(str(e) for e in np.random.randint(0,2,size=20))
            variable2_bits = state + "".join(str(e) for e in np.random.randint(0,2,size=20))
            u.append(variable1_bits)
            v.append(variable2_bits)

    stats = get_noise_stats()
    if error_rate > 0.0:
        total_processed = stats['total_bits_processed']
        total_flipped = stats['total_bits_flipped']
        flip_rate = (total_flipped / total_processed) if total_processed else 0.0
        logger.info(
            f"Noise summary [{CURRENT_OPTIMIZER or 'UNKNOWN'} | noise={CURRENT_NOISE_LEVEL if CURRENT_NOISE_LEVEL is not None else error_rate}]: "
            f"calls={stats['total_calls']}, bits={total_processed}, flipped={total_flipped}, observed_rate={flip_rate:.4f} (target={error_rate})"
        )
    logger.debug(f"Quantum circuit completed with noise. Generated {len(u)} u-values and {len(v)} v-values")
    return u, v

# def run_Quantumcircuit(params, shots=1_000):
#     """Run quantum circuit and get results."""
#     logger.debug(f"Running quantum circuit with {shots} shots")
#     u = []
#     v = []
#     all_possible_states = generate_all_possible_state(num_qubits)  # this creates all posible state for num_qubits
#     logger.debug(f"Generated {len(all_possible_states)} possible states: {all_possible_states}")
    
#     # We need to run through all posible state, this gives us '000' -> 'state' and the 'state' is variable (v)
#     for i, state in enumerate(all_possible_states): 
#         logger.debug(f"Processing state {i+1}/{len(all_possible_states)}: {state}")
#         qc = create_Quantumcircuit(params, state)
#         qc.measure_all()
#         sampler = StatevectorSampler()
#         job = sampler.run([qc], shots=shots)
#         result = job.result()   # https://github.com/Qiskit/qiskit
#         # This gives us 'u'
#         qc_bitstrings = result[0].data['meas'].get_bitstrings()  # retrives measurement form first circuit
#         logger.debug(f"Got {len(qc_bitstrings)} bitstrings for state {state}")
        
#         for bits in qc_bitstrings:
#             # We add random bits to v-bits and u-bits to make them continue 
#             variable1_bits = bits + "".join(str(e) for e in np.random.randint(0,2,size=20))
#             variable2_bits = state + "".join(str(e) for e in np.random.randint(0,2,size=20))
#             u.append(variable1_bits)
#             v.append(variable2_bits)

#     logger.debug(f"Quantum circuit completed. Generated {len(u)} u-values and {len(v)} v-values")
#     return u, v

def transfrom_bitstring_to_copulaspace(bitstring):
    """This function tranfroms our bitstring to [0,1]"""
    num_bits = len(bitstring)
    variable1 = bitstring
    u = 1/2**(num_bits + 1)
    for i in range(num_bits):
        x_i = int(variable1[i])
        u += 1/2**(i+1) * x_i
    return u

def QC_prediction(params, shots=None, error_rate=0.0):
    """This gives us list of pair of (u,v) from the qauntum circuit with noise injection"""
    if shots is None:
        shots = CONFIG['shots']
    # logger.info(f"Generating QC prediction with {shots} shots and error_rate={error_rate}")
    start_time = time.time()
    
    # Use the noise-enabled quantum circuit function
    u_bits, v_bits = run_Quantumcircuit_with_noise(params, shots=shots, error_rate=error_rate)
    # logger.debug(f"Got {len(u_bits)} bitstrings from quantum circuit")
    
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
    # logger.info(f"QC prediction completed in {elapsed_time:.2f}s. Generated {len(u)} (u,v) pairs")
    logger.debug(f"U range: [{min(u):.6f}, {max(u):.6f}], V range: [{min(v):.6f}, {max(v):.6f}]")
    
    return u, v

def Kl_div(params, error_rate=0.0):
    """This function estimate the kl-divergence bewteen our quantum data and the real data"""
    logger.debug(f"Calculating KL divergence with error_rate={error_rate}...")
    start_time = time.time()
    
    n_u, n_v = 8, 8
    logger.debug(f"Creating histograms with {n_u}x{n_v} bins")
    
    # Create empirical histogram
    p_density, uedges, vedges = np.histogram2d(u_aapl, v_msft, bins=n_u, density=True)  # Estimates c_data(u,v)
    logger.debug(f"Empirical histogram created with shape {p_density.shape}")
    
    # Generate QC prediction with specified noise level
    u, v = QC_prediction(params, error_rate=error_rate)
    
    # CRITICAL FIX: Use the SAME bin edges for both histograms to ensure fair comparison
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

# def Kl_div_torch(params_tensor, error_rate=0.0):
#     """Torch-compatible version of KL divergence for ADAM optimizer."""
#     # Convert tensor to numpy for computation
#     params_np = params_tensor.detach().numpy()
#     # Compute loss using numpy version
#     loss_np = Kl_div(params_np, error_rate=error_rate)
#     # Convert back to tensor with gradient support
#     return torch.tensor(loss_np, dtype=torch.float32, requires_grad=True)

def callback(nfev, params, loss, stepsize, accepted):
    """Callback function for optimizers."""
    if nfev % 50 == 0:
        logger.info(f"Optimization iteration {nfev}, loss: {loss:.6f}, stepsize: {stepsize:.6f}, accepted: {accepted}")
    else:
        logger.debug(f"Optimization iteration {nfev}, loss: {loss:.6f}, stepsize: {stepsize:.6f}, accepted: {accepted}")

def run_optimization():
    """Run optimization with multiple optimizers at multiple noise levels."""
    # Set global timestamp for this run
    global global_timestamp
    global_timestamp = get_timestamp()
    
    # Load data first
    logger.info("Loading empirical data...")
    load_data()
    
    logger.info("Starting optimization with multiple optimizers and noise levels...")
    logger.info(f"Configuration: {CONFIG}")
    logger.info(f"Number of parameters: {num_params}")
    logger.info(f"Number of noise levels: {len(CONFIG['noise_levels'])}")
    
    # Set up optimizers to test - SPSA only
    optimizers_to_run = [
        'SPSA'
    ]
    
    # FIXED: Generate ONE set of initial parameters for ALL optimizers to ensure fair comparison
    # All optimizers will start from the exact same point for fair comparison
    
    # Generate initial parameters once for all optimizers
    np.random.seed(42)  # Use fixed seed for reproducible initial parameters
    init_params = np.random.uniform(0, 2*np.pi, num_params)
    logger.info(f"Using SAME initial parameters for all optimizers: [{init_params.min():.6f}, {init_params.max():.6f}]")
    
    results = {}
    maxiter = CONFIG['max_iterations']
    total_runs = len(optimizers_to_run) * len(CONFIG['noise_levels'])
    current_run = 0
    
    logger.info(f"Total optimization runs: {total_runs}")
    logger.info("=" * 80)
    
    for opt in optimizers_to_run:
        for noise_level in CONFIG['noise_levels']:
            current_run += 1
            opt_noise_name = f"{opt}_noise_{noise_level:.1f}"
            
            logger.info(f"\nRun {current_run}/{total_runs}: {opt_noise_name}")
            logger.info(f"Noise level: {noise_level}")
            logger.info(f"Using same initial parameters: [{init_params.min():.6f}, {init_params.max():.6f}]")
            
            # Calculate initial loss with the same noise level as the optimization
            logger.info(f"Calculating initial KL divergence for {opt_noise_name}...")
            initial_loss = Kl_div(init_params, error_rate=noise_level)
            logger.info(f"Initial KL divergence (with noise {noise_level}): {initial_loss:.6f}")
            
            # TEST: Also calculate initial loss without noise for comparison
            initial_loss_no_noise = Kl_div(init_params, error_rate=0.0)
            logger.info(f"Initial KL divergence (no noise): {initial_loss_no_noise:.6f}")
            logger.info(f"Difference (noise effect): {initial_loss_no_noise - initial_loss:.6f}")
            
            # Set context for noise logging
            global CURRENT_OPTIMIZER, CURRENT_NOISE_LEVEL
            CURRENT_OPTIMIZER = opt
            CURRENT_NOISE_LEVEL = noise_level
            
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
                    # Only log every 50 function evaluations to avoid interference
                    if nfev % 50 == 0:
                        logger.info(f"SPSA Function eval {nfev}, Loss: {loss:.6f}")
                        
                # Create a wrapper function that passes the noise level
                def kl_div_with_noise(params):
                    return Kl_div(params, error_rate=noise_level)
                        
                optimizer = SPSA(maxiter=maxiter, callback=spsa_callback)
                result = optimizer.minimize(fun=kl_div_with_noise, x0=init_params)
                final_params = result.x
                final_loss = result.fun
                
            else:
                logger.warning(f"Unknown optimizer: {opt}")
                success = False
                final_params = None
                final_loss = None
                    
            elapsed = time.time() - start_time
            
            # Store results with noise level information
            results[opt_noise_name] = {
                'optimizer': opt,
                'noise_level': noise_level,
                'final_params': final_params,
                'final_loss': final_loss,
                'initial_loss': initial_loss,
                'initial_loss_no_noise': initial_loss_no_noise,
                'loss_history': loss_history,
                'time': elapsed,
                'success': success
            }
            
            logger.info(f"{opt_noise_name} finished in {elapsed:.2f} seconds. Final loss: {final_loss}")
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
    results_file = os.path.join(OUTPUT_DIRS['data'], f'{global_timestamp}_optimization_results.pkl')
    logger.info(f"Pickle file path: {results_file}")
    with open(results_file, 'wb') as f:
        pickle.dump(results_with_metadata, f)
    logger.info(f"Results saved as pickle: {results_file}")
    
    # Save results as JSON (convert numpy arrays to lists for JSON compatibility)
    results_file_json = os.path.join(OUTPUT_DIRS['data'], f'{global_timestamp}_optimization_results.json')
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
    logger.info(f"{'Optimizer':<15} {'Init Loss':<12} {'Init (no noise)':<15} {'Final Loss':<12} {'Time (s)':<10} {'Success':<8}")
    logger.info("-"*80)
    
    for opt_name, opt_result in results.items():
        if opt_result['success'] and opt_result['final_params'] is not None:
            logger.info(f"{opt_name:<15} {opt_result['initial_loss']:<12.6f} {opt_result['initial_loss_no_noise']:<15.6f} {opt_result['final_loss']:<12.6f} {opt_result['time']:<10.2f} {opt_result['success']:<8}")
        else:
            logger.info(f"{opt_name:<15} {'FAILED':<12} {'FAILED':<15} {'FAILED':<12} {opt_result.get('time', 0):<10.2f} {opt_result['success']:<8}")
    
    # Count successful optimizers
    successful_count = sum(1 for r in results.values() if r['success'] and r['final_params'] is not None)
    logger.info(f"\nSuccessful optimizers: {successful_count}/{len(results)}")


def create_quantum_circuit_figure():
    """Create and save a figure of the quantum circuit."""
    logger.info("Creating quantum circuit figure...")
    
    # Create a sample circuit with random parameters for visualization
    np.random.seed(42)  # For reproducible visualization
    sample_params = np.random.uniform(0, 2*np.pi, num_params)
    sample_state = '000'  # Use the first state for visualization
    
    # Create the circuit
    qc = create_Quantumcircuit(sample_params, sample_state)
    qc.measure_all()
    
    # Create the figure
    try:
        from qiskit.visualization import plot_circuit_layout
        fig = qc.draw(output='mpl', style='clifford')
        plt.tight_layout()
        
        # Save the figure
        circuit_file = os.path.join(OUTPUT_DIRS['figures'], f'{global_timestamp}_quantum_circuit.pdf')
        plt.savefig(circuit_file, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Quantum circuit figure saved: {circuit_file}")
        
    except Exception as e:
        logger.warning(f"Could not create quantum circuit figure: {e}")
        # Fallback: create a simple text representation
        try:
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.text(0.5, 0.5, f'Quantum Circuit\nQubits: {num_qubits}\nLayers: {CONFIG["layers"]}\nParameters: {num_params}', 
                   ha='center', va='center', fontsize=14, transform=ax.transAxes)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            
            circuit_file = os.path.join(OUTPUT_DIRS['figures'], f'{global_timestamp}_quantum_circuit.pdf')
            plt.savefig(circuit_file, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Quantum circuit text figure saved: {circuit_file}")
            
        except Exception as e2:
            logger.error(f"Failed to create any quantum circuit figure: {e2}")


def test_noise_functionality():
    """Test the noise injection functionality with different error rates."""
    logger.info("Testing noise injection functionality...")
    
    # Test the inject_bit_flip_noise function
    test_bitstring = "101010"
    error_rates = [0.0, 0.1, 0.5, 1.0]
    
    logger.info(f"Testing bit flip noise injection on bitstring: {test_bitstring}")
    for error_rate in error_rates:
        # Set seed for reproducible results
        random.seed(42)
        noisy_result = inject_bit_flip_noise(test_bitstring, error_rate)
        logger.info(f"Error rate {error_rate}: {test_bitstring} -> {noisy_result}")
    
    # Test with quantum circuit (using a small number of shots for speed)
    logger.info("Testing quantum circuit with noise...")
    np.random.seed(42)
    test_params = np.random.uniform(0, 2*np.pi, num_params)
    
    for error_rate in [0.0, 0.05, 0.1]:
        logger.info(f"Testing QC prediction with error_rate={error_rate}")
        try:
            u, v = QC_prediction(test_params, shots=CONFIG['shots'], error_rate=error_rate)
            logger.info(f"Generated {len(u)} (u,v) pairs with error_rate={error_rate}")
            logger.info(f"U range: [{min(u):.6f}, {max(u):.6f}], V range: [{min(v):.6f}, {max(v):.6f}]")
        except Exception as e:
            logger.error(f"Error testing QC prediction with error_rate={error_rate}: {e}")
    
    logger.info("Noise functionality test completed!")

def main():
    """Main execution function."""
    global logger, global_timestamp
    
    # Set global timestamp once at the start
    global_timestamp = get_timestamp()
    
    # Setup logging
    logger = setup_logging()
    
    logger.info("=" * 60)
    logger.info("Stock Price Quantum Copula Optimization")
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

def generate_pvalues_for_results(results_file=None, p_value_samples=50, shots=2000):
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
    
    # Load data first
    logger.info("Loading empirical data...")
    load_data()
    
    logger.info("="*80)
    logger.info("P-VALUE GENERATION")
    logger.info("="*80)
    logger.info(f"Configuration: {p_value_samples} tests, {shots} shots per test")
    
    # Import required modules
    import sys
    import json
    sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'KS2D'))
    from KS2D import ks2d2s
    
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
        noise_level = result_data.get('noise_level', 0.0)
        
        logger.info(f"  Final loss: {final_loss:.6f}")
        logger.info(f"  Noise level: {noise_level}")
        
        # Generate p-values
        pvalues = run_ks2d_tests(final_params, noise_level, num_tests=p_value_samples, shots=shots)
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
    logger.info(f"{'Optimizer':<20} {'Mean P-value':<15} {'Std P-value':<15} {'Prop >0.05':<10}")
    logger.info("-" * 80)
    
    for opt_name, pvalues in all_pvalues.items():
        mean_pvalue = np.mean(pvalues)
        std_pvalue = np.std(pvalues)
        prop_above_05 = np.mean(np.array(pvalues) > 0.05)
        logger.info(f"{opt_name:<20} {mean_pvalue:<15.6f} {std_pvalue:<15.6f} {prop_above_05:<10.3f}")
    
    logger.info("="*80)
    logger.info(f"Successfully generated p-values for {len(all_pvalues)} optimizers")
    logger.info("P-value generation completed!")
    
    return all_pvalues

def run_ks2d_tests(params, noise_level, num_tests=50, shots=10000):
    """
    Run KS2D tests to generate p-values.
    
    For each test:
    1. Generate fresh quantum circuit data using optimized parameters
    2. Compare with full empirical dataset
    3. Test statistical equivalence
    
    Args:
        params: Optimized parameters
        noise_level: Noise level used in optimization
        num_tests: Number of KS2D tests to run
        shots: Number of shots for quantum circuit (affects statistical power)
    
    Returns:
        list: P-values from KS2D tests
    """
    import sys
    sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'KS2D'))
    from KS2D import ks2d2s
    
    pvalues = []
    
    # Prepare empirical data once (full datasets)
    logger.info(f"  Using empirical data: {len(u_aapl)} AAPL points, {len(v_msft)} MSFT points")
    logger.info(f"  Using {shots} shots for quantum circuit generation")
    X_empirical = np.column_stack((np.array(u_aapl), np.array(v_msft)))
    
    for i in range(num_tests):
        try:
            # Generate fresh quantum circuit data for this test
            logger.info(f"  Test {i+1}/{num_tests}: Generating fresh quantum data with {shots} shots...")
            u_qc, v_qc = QC_prediction(params, shots=shots, error_rate=noise_level)
            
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

def test_shot_values():
    """Test how different shot values affect p-values."""
    global logger
    if logger is None:
        logger = setup_logging()
    
    # Load data first
    logger.info("Loading empirical data...")
    load_data()
    
    # Load one set of optimized parameters for testing
    results_file = find_latest_results()
    if not results_file:
        logger.error("No optimization results found!")
        return
    
    logger.info(f"Loading results from: {results_file}")
    
    if results_file.endswith('.pkl'):
        import pickle
        with open(results_file, 'rb') as f:
            results = pickle.load(f)
    elif results_file.endswith('.json'):
        with open(results_file, 'r') as f:
            results = json.load(f)
    
    # Get Powell optimizer results (best performing)
    powell_key = 'Powell_noise_0.0'
    if powell_key not in results:
        logger.error(f"Powell results not found in {results_file}")
        return
    
    final_params = results[powell_key]['final_params']
    if not isinstance(final_params, np.ndarray):
        final_params = np.array(final_params)
    
    logger.info(f"Testing with Powell optimizer parameters (final loss: {results[powell_key]['final_loss']:.6f})")
    
    # Test different shot values
    shot_values = [100, 500, 1000, 2000, 5000, 10000]
    
    for shots in shot_values:
        logger.info(f"\n{'='*60}")
        logger.info(f"TESTING WITH {shots} SHOTS")
        logger.info(f"{'='*60}")
        
        try:
            pvalues = run_ks2d_tests(final_params, noise_level=0.0, num_tests=10, shots=shots)
            
            mean_pvalue = np.mean(pvalues)
            std_pvalue = np.std(pvalues)
            prop_above_05 = np.mean(np.array(pvalues) > 0.05)
            
            logger.info(f"Results for {shots} shots:")
            logger.info(f"  Mean p-value: {mean_pvalue:.6f}")
            logger.info(f"  Std p-value: {std_pvalue:.6f}")
            logger.info(f"  Proportion > 0.05: {prop_above_05:.3f}")
            
        except Exception as e:
            logger.error(f"Failed with {shots} shots: {e}")

def main_with_pvalues():
    """Main function to run optimization and generate p-values."""
    global logger
    try:
        # Initialize logger first
        logger = setup_logging()
        
        # Run optimization
        results = run_optimization()
        
        # Save results
        if results:
            save_results(results)
            logger.info("=" * 60)
            logger.info("Optimization completed successfully!")
            logger.info(f"Results saved in: {OUTPUT_DIRS['data']}")
            logger.info("=" * 60)
        else:
            logger.error("Optimization failed")
        
        # Generate p-values
        print("\n" + "="*60)
        print("OPTIMIZATION COMPLETED")
        print("="*60)
       
        generate_pvalues_for_results()
        
    except Exception as e:
        if logger is not None:
            logger.error(f"Script failed with error: {e}")
            logger.exception("Full traceback:")
        else:
            print(f"Script failed with error: {e}")
        raise

if __name__ == "__main__":
    main()
