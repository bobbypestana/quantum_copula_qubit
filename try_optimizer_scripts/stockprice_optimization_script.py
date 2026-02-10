#!/usr/bin/env python3
"""
Stock Price Quantum Copula Optimization Script
Transformed from Jupyter notebook with organized output.
"""

import os
import time
import pickle
import logging
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid tkinter issues
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import minimize
from itertools import product
from tqdm import tqdm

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
    'results': os.path.join('optimization_results'),
    'figures': os.path.join( 'optimization_figures'),
    'data': os.path.join( 'optimization_data'),
    'logs': os.path.join( 'logs')
}

for dir_name in OUTPUT_DIRS.values():
    os.makedirs(dir_name, exist_ok=True)

# Configuration
CONFIG = {
    'start_date': '2010-01-01',
    'end_date': '2018-12-31',
    'shots': 1000,
    'max_iterations': 100,
    'n_qubits': 3,
    'layers': 3,
    'p_value_samples': 50  # Number of samples for p-value analysis
}

# Global variables (matching notebook)
u_aapl = None
v_msft = None
num_qubits = 3
num_params = 31
global_timestamp = None  # Will be set once at the start of main()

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

def load_latest_results():
    """Load the most recent optimization results."""
    latest_file = find_latest_results()
    
    if latest_file is None:
        logger.warning("No previous optimization results found.")
        return None
    
    try:
        with open(latest_file, 'rb') as f:
            results = pickle.load(f)
        logger.info(f"Successfully loaded results from: {latest_file}")
        return results
    except Exception as e:
        logger.error(f"Error loading results from {latest_file}: {e}")
        return None

def configure_p_value_samples():
    """Allow user to configure the number of p-value samples."""
    print(f"\nCurrent p-value samples: {CONFIG['p_value_samples']}")
    print("This setting controls how many KS tests are run for p-value analysis.")
    print("More samples = more accurate statistics but longer computation time.")
    
    while True:
        try:
            new_samples = input(f"Enter new number of samples (current: {CONFIG['p_value_samples']}): ").strip()
            if new_samples.lower() == 'cancel':
                print("Configuration cancelled.")
                return
            
            new_samples = int(new_samples)
            if new_samples > 0:
                CONFIG['p_value_samples'] = new_samples
                print(f"✓ P-value samples updated to: {CONFIG['p_value_samples']}")
                return
            else:
                print("Please enter a positive number.")
        except ValueError:
            print("Please enter a valid number.")
        except KeyboardInterrupt:
            print("\nConfiguration cancelled.")
            return

def get_user_choice():
    """Get user choice for whether to load latest results or run new optimization."""
    print("\n" + "="*60)
    print("STOCK PRICE QUANTUM COPULA OPTIMIZATION")
    print("="*60)
    
    latest_file = find_latest_results()
    if latest_file:
        print(f"Found previous results: {os.path.basename(latest_file)}")
        print(f"Current p-value samples: {CONFIG['p_value_samples']}")
        print("\nOptions:")
        print("1. Load latest results and create plots")
        print("2. Run new optimization")
        print("3. Load latest results and run additional p-value analysis")
        print("4. Run comprehensive analysis on latest results")
        print("5. Configure p-value samples (currently: {})".format(CONFIG['p_value_samples']))
        
        while True:
            try:
                choice = input("\nEnter your choice (1, 2, 3, 4, or 5): ").strip()
                if choice in ['1', '2', '3', '4', '5']:
                    if choice == '5':
                        configure_p_value_samples()
                        return get_user_choice()  # Recursive call to show menu again
                    return choice
                else:
                    print("Please enter 1, 2, 3, 4, or 5.")
            except KeyboardInterrupt:
                print("\nExiting...")
                return None
    else:
        print("No previous results found.")
        print(f"Current p-value samples: {CONFIG['p_value_samples']}")
        print("\nOptions:")
        print("1. Run new optimization")
        print("2. Configure p-value samples (currently: {})".format(CONFIG['p_value_samples']))
        
        while True:
            try:
                choice = input("\nEnter your choice (1 or 2): ").strip()
                if choice in ['1', '2']:
                    if choice == '2':
                        configure_p_value_samples()
                        return get_user_choice()  # Recursive call to show menu again
                    return choice
                else:
                    print("Please enter 1 or 2.")
            except KeyboardInterrupt:
                print("\nExiting...")
                return None

def load_data():
    """Load and prepare stock price data."""
    global u_aapl, v_msft
    
    logger.info("Loading stock price data...")
    
    # Load AAPL data
    logger.info(f"Loading AAPL data from {os.path.join(PARENT_DIR, 'data_input', 'AAPL.csv')}")
    aapl_daily = pd.read_csv(os.path.join(PARENT_DIR, 'data_input', 'AAPL.csv'))
    aapl_daily = aapl_daily[
        (aapl_daily['Date'] >= CONFIG['start_date']) & 
        (aapl_daily['Date'] <= CONFIG['end_date'])
    ]
    logger.info(f"AAPL data filtered: {len(aapl_daily)} records from {CONFIG['start_date']} to {CONFIG['end_date']}")
    
    # Load MSFT data
    logger.info(f"Loading MSFT data from {os.path.join(PARENT_DIR, 'data_input', 'MSFT.csv')}")
    msft_daily = pd.read_csv(os.path.join(PARENT_DIR, 'data_input', 'MSFT.csv'))
    msft_daily = msft_daily[
        (msft_daily['Date'] >= CONFIG['start_date']) & 
        (msft_daily['Date'] <= CONFIG['end_date'])
    ]
    logger.info(f"MSFT data filtered: {len(msft_daily)} records from {CONFIG['start_date']} to {CONFIG['end_date']}")
    
    # Calculate returns
    logger.info("Calculating returns...")
    aapl_returns = aapl_daily['Adj Close'].pct_change().dropna()
    msft_returns = msft_daily['Adj Close'].pct_change().dropna()
    
    # Align data
    common_dates = aapl_returns.index.intersection(msft_returns.index)
    aapl_returns = aapl_returns.loc[common_dates]
    msft_returns = msft_returns.loc[common_dates]
    
    # Probability Integral Transform
    logger.info("Applying Probability Integral Transform...")
    u_aapl = stats.rankdata(aapl_returns) / len(aapl_returns)
    v_msft = stats.rankdata(msft_returns) / len(msft_returns)
    
    logger.info(f"Data loading completed: {len(common_dates)} aligned data points")
    logger.info(f"AAPL returns stats - Mean: {np.mean(aapl_returns):.6f}, Std: {np.std(aapl_returns):.6f}")
    logger.info(f"MSFT returns stats - Mean: {np.mean(msft_returns):.6f}, Std: {np.std(msft_returns):.6f}")
    
    return aapl_returns, msft_returns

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

def run_Quantumcircuit(params, shots=1_000):
    """Run quantum circuit and get results."""
    logger.debug(f"Running quantum circuit with {shots} shots")
    u = []
    v = []
    all_possible_states = generate_all_possible_state(num_qubits)  # this creates all posible state for num_qubits
    logger.debug(f"Generated {len(all_possible_states)} possible states: {all_possible_states}")
    
    # We need to run through all posible state, this gives us '000' -> 'state' and the 'state' is variable (v)
    for i, state in enumerate(all_possible_states): 
        logger.debug(f"Processing state {i+1}/{len(all_possible_states)}: {state}")
        qc = create_Quantumcircuit(params, state)
        qc.measure_all()
        sampler = StatevectorSampler()
        job = sampler.run([qc], shots=shots)
        result = job.result()   # https://github.com/Qiskit/qiskit
        # This gives us 'u'
        qc_bitstrings = result[0].data['meas'].get_bitstrings()  # retrives measurement form first circuit
        logger.debug(f"Got {len(qc_bitstrings)} bitstrings for state {state}")
        
        for bits in qc_bitstrings:
            # We add random bits to v-bits and u-bits to make them continue 
            variable1_bits = bits + "".join(str(e) for e in np.random.randint(0,2,size=20))
            variable2_bits = state + "".join(str(e) for e in np.random.randint(0,2,size=20))
            u.append(variable1_bits)
            v.append(variable2_bits)

    logger.debug(f"Quantum circuit completed. Generated {len(u)} u-values and {len(v)} v-values")
    return u, v

def transfrom_bitstring_to_copulaspace(bitstring):
    """This function tranfroms our bitstring to [0,1]"""
    num_bits = len(bitstring)
    variable1 = bitstring
    u = 1/2**(num_bits + 1)
    for i in range(num_bits):
        x_i = int(variable1[i])
        u += 1/2**(i+1) * x_i
    return u

def QC_prediction(params, shots=10_000):
    """This gives us list of pair of (u,v) from the qauntum circuit"""
    # logger.info(f"Generating QC prediction with {shots} shots")
    start_time = time.time()
    
    u_bits, v_bits = run_Quantumcircuit(params, shots=shots)
    # logger.debug(f"Got {len(u_bits)} bitstrings from quantum circuit")
    
    u = []
    v = []
    logger.debug("Transforming bitstrings to copula space...")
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

def Kl_div(params):
    """This function estimate the kl-divergence bewteen our quantum data and the real data"""
    logger.debug("Calculating KL divergence...")
    start_time = time.time()
    
    n_u, n_v = 8, 8
    logger.debug(f"Creating histograms with {n_u}x{n_v} bins")
    
    # Create empirical histogram
    p_density, uedges, vedges = np.histogram2d(u_aapl, v_msft, bins=n_u, density=True)  # Estimates c_data(u,v)
    logger.debug(f"Empirical histogram created with shape {p_density.shape}")
    
    # Generate QC prediction
    u, v = QC_prediction(params)
    q_density, _, _ = np.histogram2d(u, v, bins=n_u, density=True)  # Estimates c_qc(u,v)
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
            
    epsilon = 1e-10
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
    """Run optimization with multiple optimizers like the notebook."""
    logger.info("Starting optimization with multiple optimizers...")
    logger.info(f"Configuration: {CONFIG}")
    logger.info(f"Number of parameters: {num_params}")
    
    # Set up optimizers to test
    optimizers_to_run = [
        'SPSA',
        # 'COBYLA',
        # 'L-BFGS-B',
        # 'Nelder-Mead',
        # 'ADAM',
        # 'Powell',
    ]
    
    # Use the same initial parameters for all runs
    np.random.seed(42)
    init_params = np.random.uniform(0, 2*np.pi, num_params)
    logger.info(f"Initial parameters range: [{init_params.min():.6f}, {init_params.max():.6f}]")
    
    # Calculate initial loss
    logger.info("Calculating initial KL divergence...")
    initial_loss = Kl_div(init_params)
    logger.info(f"Initial KL divergence: {initial_loss:.6f}")
    
    results = {}
    maxiter = CONFIG['max_iterations']
    
    # for opt in tqdm(optimizers_to_run, desc="Optimizers"):
    for opt in optimizers_to_run:
        logger.info(f"\nRunning optimizer: {opt}")
        loss_history = []
        start_time = time.time()
        result = None
        success = True
        
        if opt == 'SPSA':
            if SPSA is None:
                logger.warning("Skipping SPSA: not available.")
                continue
                
            def spsa_callback(nfev, params, loss, stepsize, accepted):
                loss_history.append(loss)
                if nfev % 10 == 0 or nfev == maxiter-1:
                    logger.info(f"SPSA Iter {nfev+1}, Loss: {loss:.6f}")
                    
            optimizer = SPSA(maxiter=maxiter, callback=spsa_callback)
            result = optimizer.minimize(fun=Kl_div, x0=init_params)
            final_params = result.x
            final_loss = result.fun
            
        elif opt == 'ADAM':
            if torch is None:
                logger.warning("Skipping ADAM: torch not available.")
                continue
                
            # ADAM implementation using torch
            lr = 0.05
            params = torch.tensor(init_params, dtype=torch.float32, requires_grad=True)
            optimizer = torch.optim.Adam([params], lr=lr)
            
            for i in tqdm(range(maxiter), desc="ADAM Progress"):
                optimizer.zero_grad()
                loss = torch.tensor(Kl_div(params.detach().numpy()), requires_grad=True)
                loss.backward()
                optimizer.step()
                loss_history.append(loss.item())
                if i % 10 == 0 or i == maxiter - 1:
                    logger.info(f"ADAM Iter {i+1}/{maxiter}, Loss: {loss.item():.6f}")
                    
            final_params = params.detach().numpy()
            final_loss = loss_history[-1]
            
        else:
            def scipy_callback(xk):
                loss = Kl_div(xk)
                loss_history.append(loss)
                iter_num = len(loss_history)
                if iter_num % 10 == 0 or iter_num == maxiter:
                    logger.info(f"{opt} Iter {iter_num}, Loss: {loss:.6f}")
                    
            try:
                result = minimize(
                    fun=Kl_div,
                    x0=init_params,
                    method=opt,
                    callback=scipy_callback,
                    options={'maxiter': maxiter}
                )
                final_params = result.x
                final_loss = result.fun
            except Exception as e:
                logger.error(f"Optimizer {opt} failed: {e}")
                success = False
                final_params = None
                final_loss = None
                
        elapsed = time.time() - start_time
        results[opt] = {
            'final_params': final_params,
            'final_loss': final_loss,
            'loss_history': loss_history,
            'time': elapsed,
            'success': success
        }
        logger.info(f"{opt} finished in {elapsed:.2f} seconds. Final loss: {final_loss}")
    
    return results

def save_results(results):
    """Save optimization results."""
    logger.info("Saving optimization results...")
    
    # Save results as pickle
    results_file = os.path.join(OUTPUT_DIRS['data'], f'{global_timestamp}_optimization_results.pkl')
    with open(results_file, 'wb') as f:
        pickle.dump(results, f)
    logger.info(f"Results saved as pickle: {results_file}")
    
    # Save results as JSON
    results_file_json = os.path.join(OUTPUT_DIRS['data'], f'{global_timestamp}_optimization_results.json')
    import json
    with open(results_file_json, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Results saved as JSON: {results_file_json}")
    
    # Log summary for all optimizers
    logger.info("\n" + "="*80)
    logger.info("OPTIMIZATION SUMMARY")
    logger.info("="*80)
    logger.info(f"{'Optimizer':<15} {'Final Loss':<12} {'Time (s)':<10} {'Success':<8}")
    logger.info("-"*80)
    
    for opt_name, opt_result in results.items():
        if opt_result['success'] and opt_result['final_params'] is not None:
            logger.info(f"{opt_name:<15} {opt_result['final_loss']:<12.6f} {opt_result['time']:<10.2f} {opt_result['success']:<8}")
        else:
            logger.info(f"{opt_name:<15} {'FAILED':<12} {opt_result.get('time', 0):<10.2f} {opt_result['success']:<8}")
    
    # Count successful optimizers
    successful_count = sum(1 for r in results.values() if r['success'] and r['final_params'] is not None)
    logger.info(f"\nSuccessful optimizers: {successful_count}/{len(results)}")

def create_marginal_distribution_analysis(results):
    """Create analysis of marginal distributions for each optimizer."""
    logger.info("Creating marginal distribution analysis...")
    
    successful_optimizers = [k for k in results.keys() if results[k]['success'] and results[k]['final_params'] is not None]
    
    if len(successful_optimizers) == 0:
        logger.warning("No successful optimizers found for marginal analysis")
        return
    
    # Create subplots for marginal distributions
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Marginal Distribution Analysis', fontsize=16, fontweight='bold')
    
    # Colors for different optimizers
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    # Plot 1: Marginal distribution of u (AAPL)
    ax1 = axes[0, 0]
    ax1.hist(u_aapl, bins=30, alpha=0.7, color='black', density=True, label='Original AAPL', edgecolor='white')
    for idx, opt_name in enumerate(successful_optimizers):
        opt_result = results[opt_name]
        u, v = QC_prediction(opt_result['final_params'], shots=1_000)
        u = np.array(u)  # Convert to numpy array
        ax1.hist(u, bins=30, alpha=0.5, color=colors[idx % len(colors)], 
                density=True, label=f'{opt_name} (Loss: {opt_result["final_loss"]:.4f})', edgecolor='white')
    ax1.set_xlabel('AAPL (u)', fontweight='bold')
    ax1.set_ylabel('Density', fontweight='bold')
    ax1.set_title('Marginal Distribution: AAPL', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Marginal distribution of v (MSFT)
    ax2 = axes[0, 1]
    ax2.hist(v_msft, bins=30, alpha=0.7, color='black', density=True, label='Original MSFT', edgecolor='white')
    for idx, opt_name in enumerate(successful_optimizers):
        opt_result = results[opt_name]
        u, v = QC_prediction(opt_result['final_params'], shots=1_000)
        v = np.array(v)  # Convert to numpy array
        ax2.hist(v, bins=30, alpha=0.5, color=colors[idx % len(colors)], 
                density=True, label=f'{opt_name} (Loss: {opt_result["final_loss"]:.4f})', edgecolor='white')
    ax2.set_xlabel('MSFT (v)', fontweight='bold')
    ax2.set_ylabel('Density', fontweight='bold')
    ax2.set_title('Marginal Distribution: MSFT', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Q-Q plot for AAPL
    ax3 = axes[1, 0]
    for idx, opt_name in enumerate(successful_optimizers):
        opt_result = results[opt_name]
        u, v = QC_prediction(opt_result['final_params'], shots=1_000)
        u = np.array(u)  # Convert to numpy array
        # Sort both arrays for Q-Q plot
        u_sorted = np.sort(u)
        u_aapl_sorted = np.sort(u_aapl)
        # Use percentiles for Q-Q plot
        percentiles = np.linspace(0, 100, min(len(u), len(u_aapl)))
        u_percentiles = np.percentile(u, percentiles)
        u_aapl_percentiles = np.percentile(u_aapl, percentiles)
        ax3.scatter(u_aapl_percentiles, u_percentiles, alpha=0.6, 
                   color=colors[idx % len(colors)], label=f'{opt_name}', s=20)
    
    # Add diagonal line for perfect match
    # Pre-compute all u predictions to avoid multiple QC_prediction calls
    u_predictions = []
    for opt in successful_optimizers:
        u_pred, _ = QC_prediction(results[opt]['final_params'], shots=1_000)
        u_predictions.append(np.array(u_pred))  # Convert to numpy array
    
    min_val = min(u_aapl.min(), min([u_pred.min() for u_pred in u_predictions]))
    max_val = max(u_aapl.max(), max([u_pred.max() for u_pred in u_predictions]))
    ax3.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='Perfect Match')
    ax3.set_xlabel('Original AAPL Quantiles', fontweight='bold')
    ax3.set_ylabel('Predicted AAPL Quantiles', fontweight='bold')
    ax3.set_title('Q-Q Plot: AAPL', fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Q-Q plot for MSFT
    ax4 = axes[1, 1]
    for idx, opt_name in enumerate(successful_optimizers):
        opt_result = results[opt_name]
        u, v = QC_prediction(opt_result['final_params'], shots=1_000)
        v = np.array(v)  # Convert to numpy array
        # Sort both arrays for Q-Q plot
        v_sorted = np.sort(v)
        v_msft_sorted = np.sort(v_msft)
        # Use percentiles for Q-Q plot
        percentiles = np.linspace(0, 100, min(len(v), len(v_msft)))
        v_percentiles = np.percentile(v, percentiles)
        v_msft_percentiles = np.percentile(v_msft, percentiles)
        ax4.scatter(v_msft_percentiles, v_percentiles, alpha=0.6, 
                   color=colors[idx % len(colors)], label=f'{opt_name}', s=20)
    
    # Add diagonal line for perfect match
    # Pre-compute all v predictions to avoid multiple QC_prediction calls
    v_predictions = []
    for opt in successful_optimizers:
        _, v_pred = QC_prediction(results[opt]['final_params'], shots=1_000)
        v_predictions.append(np.array(v_pred))  # Convert to numpy array
    
    min_val = min(v_msft.min(), min([v_pred.min() for v_pred in v_predictions]))
    max_val = max(v_msft.max(), max([v_pred.max() for v_pred in v_predictions]))
    ax4.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='Perfect Match')
    ax4.set_xlabel('Original MSFT Quantiles', fontweight='bold')
    ax4.set_ylabel('Predicted MSFT Quantiles', fontweight='bold')
    ax4.set_title('Q-Q Plot: MSFT', fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    marginal_file = os.path.join(OUTPUT_DIRS['figures'], f'{global_timestamp}_marginal_distribution_analysis.pdf')
    plt.savefig(marginal_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Marginal distribution analysis saved: {marginal_file}")

def create_convergence_detailed_analysis(results):
    """Create detailed convergence analysis to investigate optimizer behavior."""
    logger.info("Creating detailed convergence analysis...")
    
    successful_optimizers = [k for k in results.keys() if results[k]['success'] and results[k]['final_params'] is not None]
    
    if len(successful_optimizers) == 0:
        logger.warning("No successful optimizers found for convergence analysis")
        return
    
    # Create subplots for different convergence metrics
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Detailed Convergence Analysis', fontsize=16, fontweight='bold')
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    # Plot 1: Loss history with log scale
    ax1 = axes[0, 0]
    for idx, opt_name in enumerate(successful_optimizers):
        opt_result = results[opt_name]
        loss_history = opt_result['loss_history']
        if len(loss_history) > 0:
            iterations = range(1, len(loss_history) + 1)
            ax1.semilogy(iterations, loss_history, 
                        color=colors[idx % len(colors)], linewidth=2, 
                        label=f'{opt_name} (Final: {loss_history[-1]:.4f})')
    ax1.set_xlabel('Iteration', fontweight='bold')
    ax1.set_ylabel('KL Divergence (log scale)', fontweight='bold')
    ax1.set_title('Convergence: Log Scale', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Loss improvement rate
    ax2 = axes[0, 1]
    for idx, opt_name in enumerate(successful_optimizers):
        opt_result = results[opt_name]
        loss_history = opt_result['loss_history']
        if len(loss_history) > 1:
            iterations = range(2, len(loss_history) + 1)
            # Calculate improvement rate (negative of loss change)
            improvement_rate = [-np.diff(loss_history)]
            ax2.plot(iterations, improvement_rate[0], 
                    color=colors[idx % len(colors)], linewidth=2, 
                    label=f'{opt_name}')
    ax2.set_xlabel('Iteration', fontweight='bold')
    ax2.set_ylabel('Loss Improvement Rate', fontweight='bold')
    ax2.set_title('Convergence Rate', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    # Plot 3: Final loss vs convergence time
    ax3 = axes[1, 0]
    final_losses = []
    convergence_times = []
    opt_names = []
    
    for opt_name in successful_optimizers:
        opt_result = results[opt_name]
        final_losses.append(opt_result['final_loss'])
        convergence_times.append(opt_result['time'])
        opt_names.append(opt_name)
    
    scatter = ax3.scatter(convergence_times, final_losses, 
                         c=range(len(final_losses)), cmap='viridis', s=100, alpha=0.7)
    for i, opt_name in enumerate(opt_names):
        ax3.annotate(opt_name, (convergence_times[i], final_losses[i]), 
                    xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    ax3.set_xlabel('Convergence Time (seconds)', fontweight='bold')
    ax3.set_ylabel('Final KL Divergence', fontweight='bold')
    ax3.set_title('Final Loss vs Convergence Time', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Loss stability (variance of last 20% of iterations)
    ax4 = axes[1, 1]
    stability_metrics = []
    opt_names_stable = []
    
    for opt_name in successful_optimizers:
        opt_result = results[opt_name]
        loss_history = opt_result['loss_history']
        if len(loss_history) > 10:
            # Calculate stability as coefficient of variation of last 20% of iterations
            last_20_percent = int(0.2 * len(loss_history))
            recent_losses = loss_history[-last_20_percent:]
            stability = np.std(recent_losses) / np.mean(recent_losses) if np.mean(recent_losses) > 0 else 0
            stability_metrics.append(stability)
            opt_names_stable.append(opt_name)
    
    if stability_metrics:
        bars = ax4.bar(range(len(stability_metrics)), stability_metrics, 
                      color=colors[:len(stability_metrics)], alpha=0.7)
        ax4.set_xlabel('Optimizer', fontweight='bold')
        ax4.set_ylabel('Stability (CV of last 20%)', fontweight='bold')
        ax4.set_title('Convergence Stability', fontweight='bold')
        ax4.set_xticks(range(len(opt_names_stable)))
        ax4.set_xticklabels(opt_names_stable, rotation=45)
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    convergence_file = os.path.join(OUTPUT_DIRS['figures'], f'{global_timestamp}_detailed_convergence_analysis.pdf')
    plt.savefig(convergence_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Detailed convergence analysis saved: {convergence_file}")

def create_additional_statistical_tests(results):
    """Create additional statistical tests to better understand optimizer performance."""
    logger.info("Creating additional statistical tests...")
    
    successful_optimizers = [k for k in results.keys() if results[k]['success'] and results[k]['final_params'] is not None]
    
    if len(successful_optimizers) == 0:
        logger.warning("No successful optimizers found for statistical tests")
        return
    
    # Create results table
    logger.info("\n" + "="*100)
    logger.info("ADDITIONAL STATISTICAL TESTS")
    logger.info("="*100)
    logger.info(f"{'Optimizer':<15} {'KL Loss':<10} {'KS p-value':<12} {'Correlation':<12} {'Mutual Info':<12} {'Wasserstein':<12}")
    logger.info("-"*100)
    
    # Store results for plotting
    optimizer_names = []
    correlations = []
    mutual_infos = []
    wasserstein_distances = []
    
    for opt_name in successful_optimizers:
        opt_result = results[opt_name]
        
        # Generate predictions
        u, v = QC_prediction(opt_result['final_params'], shots=1_000)
        
        # 1. Correlation coefficient
        correlation = np.corrcoef(u, v)[0, 1]
        correlations.append(correlation)
        
        # 2. Mutual Information (approximate using histogram)
        from scipy.stats import entropy
        # Create 2D histograms
        hist_original, _, _ = np.histogram2d(u_aapl, v_msft, bins=20, density=True)
        hist_predicted, _, _ = np.histogram2d(u, v, bins=20, density=True)
        
        # Calculate marginal distributions
        marginal_u_orig = np.sum(hist_original, axis=1)
        marginal_v_orig = np.sum(hist_original, axis=0)
        marginal_u_pred = np.sum(hist_predicted, axis=1)
        marginal_v_pred = np.sum(hist_predicted, axis=0)
        
        # Calculate mutual information
        mi_original = 0
        mi_predicted = 0
        
        # Original data mutual information
        for i in range(hist_original.shape[0]):
            for j in range(hist_original.shape[1]):
                if hist_original[i, j] > 0 and marginal_u_orig[i] > 0 and marginal_v_orig[j] > 0:
                    mi_original += hist_original[i, j] * np.log(hist_original[i, j] / (marginal_u_orig[i] * marginal_v_orig[j]))
        
        # Predicted data mutual information
        for i in range(hist_predicted.shape[0]):
            for j in range(hist_predicted.shape[1]):
                if hist_predicted[i, j] > 0 and marginal_u_pred[i] > 0 and marginal_v_pred[j] > 0:
                    mi_predicted += hist_predicted[i, j] * np.log(hist_predicted[i, j] / (marginal_u_pred[i] * marginal_v_pred[j]))
        
        mutual_info_diff = abs(mi_original - mi_predicted)
        mutual_infos.append(mutual_info_diff)
        
        # 3. Wasserstein distance (1D approximation)
        from scipy.stats import wasserstein_distance
        w_dist_u = wasserstein_distance(u_aapl, u)
        w_dist_v = wasserstein_distance(v_msft, v)
        wasserstein_avg = (w_dist_u + w_dist_v) / 2
        wasserstein_distances.append(wasserstein_avg)
        
        # 4. KS test p-value (reuse from existing analysis)
        X_data = np.column_stack((u_aapl, v_msft))
        X_qc = np.column_stack((u, v))
        ks_pvalue = ks2d2s(X_data, X_qc)[1]
        
        optimizer_names.append(opt_name)
        
        logger.info(f"{opt_name:<15} {opt_result['final_loss']:<10.6f} {ks_pvalue:<12.6f} {correlation:<12.6f} {mutual_info_diff:<12.6f} {wasserstein_avg:<12.6f}")
    
    # Create comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Additional Statistical Metrics Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: Correlation comparison
    ax1 = axes[0, 0]
    original_corr = np.corrcoef(u_aapl, v_msft)[0, 1]
    ax1.bar(range(len(correlations)), correlations, alpha=0.7, color='skyblue')
    ax1.axhline(y=original_corr, color='red', linestyle='--', linewidth=2, label=f'Original: {original_corr:.4f}')
    ax1.set_xlabel('Optimizer', fontweight='bold')
    ax1.set_ylabel('Correlation Coefficient', fontweight='bold')
    ax1.set_title('Correlation Coefficient', fontweight='bold')
    ax1.set_xticks(range(len(optimizer_names)))
    ax1.set_xticklabels(optimizer_names, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Mutual Information difference
    ax2 = axes[0, 1]
    ax2.bar(range(len(mutual_infos)), mutual_infos, alpha=0.7, color='lightgreen')
    ax2.set_xlabel('Optimizer', fontweight='bold')
    ax2.set_ylabel('|MI_original - MI_predicted|', fontweight='bold')
    ax2.set_title('Mutual Information Difference', fontweight='bold')
    ax2.set_xticks(range(len(optimizer_names)))
    ax2.set_xticklabels(optimizer_names, rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Wasserstein distance
    ax3 = axes[1, 0]
    ax3.bar(range(len(wasserstein_distances)), wasserstein_distances, alpha=0.7, color='lightcoral')
    ax3.set_xlabel('Optimizer', fontweight='bold')
    ax3.set_ylabel('Average Wasserstein Distance', fontweight='bold')
    ax3.set_title('Wasserstein Distance', fontweight='bold')
    ax3.set_xticks(range(len(optimizer_names)))
    ax3.set_xticklabels(optimizer_names, rotation=45)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Combined metric (normalized)
    ax4 = axes[1, 1]
    # Normalize all metrics to [0,1] range and combine
    corr_norm = np.array(correlations) / max(correlations) if max(correlations) > 0 else np.array(correlations)
    mi_norm = np.array(mutual_infos) / max(mutual_infos) if max(mutual_infos) > 0 else np.array(mutual_infos)
    wass_norm = np.array(wasserstein_distances) / max(wasserstein_distances) if max(wasserstein_distances) > 0 else np.array(wasserstein_distances)
    
    # Combined score (lower is better for MI and Wasserstein, higher is better for correlation)
    combined_score = corr_norm - mi_norm - wass_norm
    ax4.bar(range(len(combined_score)), combined_score, alpha=0.7, color='gold')
    ax4.set_xlabel('Optimizer', fontweight='bold')
    ax4.set_ylabel('Combined Score', fontweight='bold')
    ax4.set_title('Combined Performance Score', fontweight='bold')
    ax4.set_xticks(range(len(optimizer_names)))
    ax4.set_xticklabels(optimizer_names, rotation=45)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    stats_file = os.path.join(OUTPUT_DIRS['figures'], f'{global_timestamp}_additional_statistical_tests.pdf')
    plt.savefig(stats_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Additional statistical tests saved: {stats_file}")

def create_optimizer_performance_comparison(results):
    """Create the Optimizer Performance Comparison plot showing two key metrics."""
    logger.info("Creating optimizer performance comparison plot...")
    
    successful_optimizers = [k for k in results.keys() if results[k]['success'] and results[k]['final_params'] is not None]
    
    if len(successful_optimizers) == 0:
        logger.warning("No successful optimizers found for performance comparison")
        return
    
    # Calculate metrics for each optimizer
    optimizer_names = []
    kl_losses = []
    p_value_success_rates = []
    
    for opt_name in successful_optimizers:
        opt_result = results[opt_name]
        
        # Metric 1: Normalized KL Loss (lower is better, so we'll invert it)
        kl_loss = opt_result['final_loss']
        
        # Metric 2: P-value success rate (calculate from existing p-value analysis)
        # We'll need to run a quick p-value test
        pvalues = []
        for i in range(50):  # Quick test with 50 samples
            u, v = QC_prediction(opt_result['final_params'], shots=300)
            u = np.array(u)
            v = np.array(v)
            X_data = np.column_stack((u_aapl, v_msft))
            X_qc = np.column_stack((u, v))
            pvalue = ks2d2s(X_data, X_qc)[1]
            pvalues.append(pvalue)
        
        p_value_success_rate = np.sum(np.array(pvalues) > 0.05) / len(pvalues)
        
        optimizer_names.append(opt_name)
        kl_losses.append(kl_loss)
        p_value_success_rates.append(p_value_success_rate)
    
    # Normalize KL losses to [0,1] range (inverted so higher is better)
    max_kl = max(kl_losses)
    min_kl = min(kl_losses)
    normalized_kl = [(max_kl - kl) / (max_kl - min_kl) if max_kl != min_kl else 0.5 for kl in kl_losses]
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    x = np.arange(len(optimizer_names))
    width = 0.35
    
    # Create bars
    bars1 = ax.bar(x - width/2, normalized_kl, width, label='Normalized KL Performance', 
                   color='blue', alpha=0.7)
    bars2 = ax.bar(x + width/2, p_value_success_rates, width, label='P-value Success Rate', 
                   color='orange', alpha=0.7)
    
    # Customize the plot
    ax.set_xlabel('Optimizer', fontsize=12, fontweight='bold')
    ax.set_ylabel('Value', fontsize=12, fontweight='bold')
    ax.set_title('Optimizer Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(optimizer_names)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Set y-axis limits
    ax.set_ylim(0, 1.0)
    
    # Add value labels on bars
    for bar, value in zip(bars1, normalized_kl):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontsize=9)
    
    for bar, value in zip(bars2, p_value_success_rates):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    # Save the plot
    performance_file = os.path.join(OUTPUT_DIRS['figures'], f'{global_timestamp}_optimizer_performance_comparison.pdf')
    plt.savefig(performance_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Optimizer performance comparison saved: {performance_file}")
    
    # Print the metrics
    logger.info("\n" + "="*80)
    logger.info("OPTIMIZER PERFORMANCE COMPARISON")
    logger.info("="*80)
    logger.info(f"{'Optimizer':<15} {'KL Loss':<12} {'Norm KL':<12} {'P-value Success':<15}")
    logger.info("-"*80)
    for i, opt_name in enumerate(optimizer_names):
        logger.info(f"{opt_name:<15} {kl_losses[i]:<12.6f} {normalized_kl[i]:<12.3f} {p_value_success_rates[i]:<15.3f}")

def create_plots(results):
    """Create and save visualization plots following notebook structure."""
    logger.info("Creating plots...")
    
    if results is None:
        logger.warning("No results to plot")
        return
    
    try:
        # 0. QUANTUM CIRCUIT FIGURE
        logger.info("Creating quantum circuit figure...")
        create_quantum_circuit_figure()
        
        # 1. CONVERGENCE COMPARISON
        logger.info("Creating convergence comparison plot...")
        create_convergence_comparison(results)
        
        # 2. QC PREDICTIONS
        logger.info("Creating QC predictions plots...")
        create_qc_predictions(results)
        
        # 3. P-VALUES ANALYSIS
        logger.info("Creating p-values analysis...")
        create_p_values_analysis(results)
        
        # 4. MARGINAL DISTRIBUTION ANALYSIS
        logger.info("Creating marginal distribution analysis...")
        create_marginal_distribution_analysis(results)

        # 5. DETAILED CONVERGENCE ANALYSIS
        logger.info("Creating detailed convergence analysis...")
        create_convergence_detailed_analysis(results)

        # 6. ADDITIONAL STATISTICAL TESTS
        logger.info("Creating additional statistical tests...")
        create_additional_statistical_tests(results)
        
        # 7. OPTIMIZER PERFORMANCE COMPARISON
        logger.info("Creating optimizer performance comparison plot...")
        create_optimizer_performance_comparison(results)
        
        logger.info(f"All plots saved to {OUTPUT_DIRS['figures']}")
        
    except Exception as e:
        logger.error(f"Error creating plots: {e}")
        raise

def create_convergence_comparison(results):
    """Create convergence comparison plot like the notebook."""
    logger.info("Creating convergence comparison plot...")
    
    # Create the comparison plot
    plt.figure(figsize=(12, 8))
    
    # Colors and line styles for different optimizers
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    line_styles = ['-', '--', '-.', ':', '-', '--']
    
    for idx, (opt_name, opt_result) in enumerate(results.items()):
        if not opt_result['success'] or opt_result['final_params'] is None:
            continue
        
        loss_history = opt_result['loss_history']
        if len(loss_history) > 0:
            iterations = range(1, len(loss_history) + 1)
            plt.plot(iterations, loss_history, 
                    color=colors[idx % len(colors)], 
                    linestyle=line_styles[idx % len(line_styles)],
                    linewidth=2, 
                    label=f'{opt_name} (Final: {loss_history[-1]:.4f})')
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('KL Divergence', fontsize=12)
    plt.title('Optimizer Convergence Comparison\nKL Divergence vs Iteration', fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Use log scale for better visualization of convergence
    
    # Add some statistics in the corner
    stats_text = "Optimizer Statistics:\n"
    for opt_name, opt_result in results.items():
        if opt_result['success'] and opt_result['final_params'] is not None:
            loss_history = opt_result['loss_history']
            if len(loss_history) > 0:
                initial_loss = loss_history[0]
                final_loss = loss_history[-1]
                improvement = (initial_loss - final_loss) / initial_loss * 100
                stats_text += f"{opt_name}: {improvement:.1f}% improvement\n"
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', fontsize=10, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    convergence_file = os.path.join(OUTPUT_DIRS['figures'], f'{global_timestamp}_convergence_comparison.pdf')
    plt.savefig(convergence_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Convergence comparison saved: {convergence_file}")
    
    # Print detailed convergence statistics
    logger.info("\n" + "="*80)
    logger.info("CONVERGENCE STATISTICS")
    logger.info("="*80)
    logger.info(f"{'Optimizer':<15} {'Initial':<10} {'Final':<10} {'Improvement':<12} {'Iterations':<12}")
    logger.info("-"*80)
    
    for opt_name, opt_result in results.items():
        if opt_result['success'] and opt_result['final_params'] is not None:
            loss_history = opt_result['loss_history']
            if len(loss_history) > 0:
                initial_loss = loss_history[0]
                final_loss = loss_history[-1]
                improvement = (initial_loss - final_loss) / initial_loss * 100
                logger.info(f"{opt_name:<15} {initial_loss:<10.6f} {final_loss:<10.6f} {improvement:<12.1f}% {len(loss_history):<12}")

def create_qc_predictions(results):
    """Create QC predictions plots like the notebook."""
    logger.info("Creating QC predictions plots...")
    timestamp = get_timestamp()
    
    # Create a figure with subplots for each optimizer
    successful_optimizers = [k for k in results.keys() if results[k]['success'] and results[k]['final_params'] is not None]
    n_optimizers = len(successful_optimizers)
    
    if n_optimizers == 0:
        logger.warning("No successful optimizers found for QC predictions")
        return
    
    # Calculate optimal subplot layout
    cols = min(3, n_optimizers)
    rows = (n_optimizers + cols - 1) // cols
    
    # Create figure with proper sizing
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
    if n_optimizers == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes.reshape(1, -1)
    else:
        axes = axes.flatten()
    
    # Colors for different optimizers
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    for idx, opt_name in enumerate(successful_optimizers):
        opt_result = results[opt_name]
        
        logger.info(f"Generating QC prediction for {opt_name}...")
        
        # Generate QC prediction using the optimized parameters
        u, v = QC_prediction(opt_result['final_params'], shots=1_000)
        
        # Create scatter plot
        ax = axes[idx]
        ax.scatter(u, v, s=10, alpha=0.6, color=colors[idx % len(colors)])
        ax.set_xlabel('AAPL')
        ax.set_ylabel('MSFT')
        ax.set_title(f'{opt_name}\nFinal Loss: {opt_result["final_loss"]:.4f}')
        ax.grid(True, alpha=0.3)
        
        # Add some statistics about the generated data
        stats_text = f'Points: {len(u)}\nMean u: {np.mean(u):.3f}\nMean v: {np.mean(v):.3f}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                verticalalignment='top', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Remove empty subplots if any
    for idx in range(n_optimizers, len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    qc_file = os.path.join(OUTPUT_DIRS['figures'], f'{global_timestamp}_qc_predictions_comparison.pdf')
    plt.savefig(qc_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"QC predictions comparison saved: {qc_file}")
    
    # Create a combined plot showing all optimizers together
    plt.figure(figsize=(10, 8))
    
    # Plot original data
    plt.scatter(u_aapl, v_msft, s=20, alpha=0.5, color='black', label='Original Data', zorder=1)
    
    # Plot each optimizer's prediction
    for idx, opt_name in enumerate(successful_optimizers):
        opt_result = results[opt_name]
        u, v = QC_prediction(opt_result['final_params'], shots=1_000)
        plt.scatter(u, v, s=10, alpha=0.6, color=colors[idx % len(colors)], 
                    label=f'{opt_name} (Loss: {opt_result["final_loss"]:.4f})', zorder=2)
    
    plt.xlabel('AAPL', fontsize=12)
    plt.ylabel('MSFT', fontsize=12)
    plt.title('QC Predictions Comparison\nAll Optimizers vs Original Data', fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    combined_file = os.path.join(OUTPUT_DIRS['figures'], f'{global_timestamp}_qc_predictions_combined.pdf')
    plt.savefig(combined_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"QC predictions combined saved: {combined_file}")
    
    # Print comparison statistics
    logger.info("\n" + "="*80)
    logger.info("QC PREDICTION COMPARISON")
    logger.info("="*80)
    logger.info(f"{'Optimizer':<15} {'Final Loss':<12} {'Mean u':<10} {'Mean v':<10} {'Std u':<10} {'Std v':<10}")
    logger.info("-"*80)
    
    for opt_name in successful_optimizers:
        opt_result = results[opt_name]
        u, v = QC_prediction(opt_result['final_params'], shots=1_000)
        logger.info(f"{opt_name:<15} {opt_result['final_loss']:<12.6f} {np.mean(u):<10.3f} {np.mean(v):<10.3f} {np.std(u):<10.3f} {np.std(v):<10.3f}")
    
    # Print original data statistics for comparison
    logger.info("-"*80)
    logger.info(f"{'Original':<15} {'N/A':<12} {np.mean(u_aapl):<10.3f} {np.mean(v_msft):<10.3f} {np.std(u_aapl):<10.3f} {np.std(v_msft):<10.3f}")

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

def create_p_values_analysis(results):
    """Create p-values analysis like the notebook."""
    logger.info("Creating p-values analysis...")
    
    # Set up matplotlib style for professional plots
    plt.style.use('default')
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.alpha'] = 0.3
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    
    # Calculate p-values for all successful optimizers
    successful_optimizers = [k for k in results.keys() if results[k]['success'] and results[k]['final_params'] is not None]
    all_pvalues = {}
    
    for opt_name in successful_optimizers:
        opt_result = results[opt_name]
        
        logger.info(f"\nCalculating p-values for {opt_name}...")
        logger.info(f"Final loss: {opt_result['final_loss']:.6f}")
        logger.info(f"Time taken: {opt_result['time']:.2f} seconds")
        
        # Generate p-values using the optimized parameters
        pvalues = []
        for i in range(CONFIG['p_value_samples']):  # Use CONFIG['p_value_samples']
            logger.info(f"Running KS test {i+1}/{CONFIG['p_value_samples']}...")
            X_data = np.column_stack((u_aapl, v_msft))
            u, v = QC_prediction(opt_result['final_params'], shots=1_000)
            X_qc = np.column_stack((u, v))
            pvalue = ks2d2s(X_data, X_qc)[1]
            pvalues.append(pvalue)
            logger.info(f"  P-value: {pvalue:.6f}")
        
        all_pvalues[opt_name] = pvalues
        
        # Calculate statistics
        pvalues_array = np.array(pvalues)
        prop_above_05 = np.sum(pvalues_array > 0.05) / len(pvalues_array)
        
        logger.info(f"\nResults for {opt_name}:")
        logger.info(f"Number of p-values: {len(pvalues)}")
        logger.info(f"Mean p-value: {np.mean(pvalues):.6f}")
        logger.info(f"Std p-value: {np.std(pvalues):.6f}")
        logger.info(f"Proportion > 0.05: {prop_above_05:.3f}")
    
    logger.info(f"\nP-value calculation completed for {len(successful_optimizers)} optimizers.")
    
    # Create beautiful side-by-side p-value histogram plots
    n_optimizers = len(successful_optimizers)
    
    if n_optimizers > 0:
        # Calculate optimal subplot layout
        cols = min(3, n_optimizers)
        rows = (n_optimizers + cols - 1) // cols
        
        # Create figure with proper sizing
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
        if n_optimizers == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes.reshape(1, -1)
        else:
            axes = axes.flatten()
        
        # Professional color palette
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
        
        # Plot histogram for each optimizer
        for idx, opt_name in enumerate(successful_optimizers):
            opt_result = results[opt_name]
            pvalues = all_pvalues[opt_name]
            
            # Create histogram
            ax = axes[idx]
            ax.hist(pvalues, bins=20, alpha=0.8, color=colors[idx % len(colors)], 
                   edgecolor='white', linewidth=1.5)
            
            # Add significance line
            ax.axvline(x=0.05, color='red', linestyle='--', linewidth=2, label='α=0.05')
            
            # Professional styling
            ax.set_xlabel('P-value', fontsize=11, fontweight='bold')
            ax.set_ylabel('Count', fontsize=11, fontweight='bold')
            ax.set_title(f'{opt_name}\nLoss: {opt_result["final_loss"]:.4f}', 
                        fontsize=12, fontweight='bold', pad=10)
            ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
            ax.legend(fontsize=9)
            
            # Add statistics text box
            pvalues_array = np.array(pvalues)
            prop_above_05 = np.sum(pvalues_array > 0.05) / len(pvalues_array)
            stats_text = f'Mean: {np.mean(pvalues):.3f}\nStd: {np.std(pvalues):.3f}\nProp >0.05: {prop_above_05:.3f}'
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                    verticalalignment='top', fontsize=9, fontweight='normal',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                             edgecolor='gray', alpha=0.8))
            
            # Set consistent axis limits
            ax.set_xlim(0, 1)
        
        # Remove empty subplots
        for idx in range(n_optimizers, len(axes)):
            fig.delaxes(axes[idx])
        
        plt.tight_layout(pad=2.0)
        pvalue_file = os.path.join(OUTPUT_DIRS['figures'], f'{global_timestamp}_p_value_histograms.pdf')
        plt.savefig(pvalue_file, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"P-value histograms saved: {pvalue_file}")
        
        # Create a summary comparison plot
        plt.figure(figsize=(12, 6))
        
        # Prepare data for comparison
        optimizer_names = []
        final_losses = []
        prop_above_05 = []
        
        for opt_name in successful_optimizers:
            opt_result = results[opt_name]
            pvalues = all_pvalues[opt_name]
            
            optimizer_names.append(opt_name)
            final_losses.append(opt_result['final_loss'])
            prop_above_05.append(np.sum(np.array(pvalues) > 0.05) / len(pvalues))
        
        # Create comparison bar plot
        x = np.arange(len(optimizer_names))
        width = 0.35
        
        bars1 = plt.bar(x - width/2, final_losses, width, label='Final Loss', 
                       color='#1f77b4', alpha=0.8, edgecolor='white', linewidth=1)
        bars2 = plt.bar(x + width/2, prop_above_05, width, label='Prop > 0.05', 
                       color='#ff7f0e', alpha=0.8, edgecolor='white', linewidth=1)
        
        plt.xlabel('Optimizer', fontsize=12, fontweight='bold')
        plt.ylabel('Value', fontsize=12, fontweight='bold')
        plt.title('Optimizer Performance Comparison', fontsize=14, fontweight='bold')
        plt.xticks(x, optimizer_names, rotation=45, ha='right')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        for bar in bars2:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        summary_file = os.path.join(OUTPUT_DIRS['figures'], f'{global_timestamp}_optimizer_performance_summary.pdf')
        plt.savefig(summary_file, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Optimizer performance summary saved: {summary_file}")
        
        # Print comparison statistics in a nice table format
        logger.info("\n" + "="*100)
        logger.info("P-VALUE ANALYSIS RESULTS")
        logger.info("="*100)
        logger.info(f"{'Optimizer':<15} {'Final Loss':<12} {'Mean P-value':<12} {'Std P-value':<12} {'Prop >0.05':<12}")
        logger.info("-"*100)
        
        for opt_name in successful_optimizers:
            opt_result = results[opt_name]
            pvalues = all_pvalues[opt_name]
            pvalues_array = np.array(pvalues)
            prop_above = np.sum(pvalues_array > 0.05) / len(pvalues_array)
            
            logger.info(f"{opt_name:<15} {opt_result['final_loss']:<12.6f} {np.mean(pvalues):<12.6f} {np.std(pvalues):<12.6f} {prop_above:<12.3f}")
        
        logger.info("="*100)
        
    else:
        logger.warning("No successful optimizers found to plot.")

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
        
        # Get user choice
        user_choice = get_user_choice()
        
        if user_choice == '1':
            # Load latest results
            results = load_latest_results()
            if results:
                # Create plots
                create_plots(results)
                logger.info("=" * 60)
                logger.info("Optimization completed successfully!")
                logger.info(f"Results loaded from: {find_latest_results()}")
                logger.info(f"Figures saved in: {OUTPUT_DIRS['figures']}")
                logger.info(f"Data saved in: {OUTPUT_DIRS['data']}")
                logger.info("=" * 60)
            else:
                logger.warning("No previous optimization results found. Running new optimization.")
                # Run optimization
                results = run_optimization()
                if results:
                    # Save results
                    save_results(results)
                    # Create plots
                    create_plots(results)
                    logger.info("=" * 60)
                    logger.info("Optimization completed successfully!")
                    logger.info(f"Results saved in: {OUTPUT_DIRS['results']}")
                    logger.info(f"Figures saved in: {OUTPUT_DIRS['figures']}")
                    logger.info(f"Data saved in: {OUTPUT_DIRS['data']}")
                    logger.info("=" * 60)
                else:
                    logger.error("Optimization failed")
        elif user_choice == '2':
            # Run new optimization
            results = run_optimization()
            if results:
                # Save results
                save_results(results)
                # Create plots
                create_plots(results)
                logger.info("=" * 60)
                logger.info("Optimization completed successfully!")
                logger.info(f"Results saved in: {OUTPUT_DIRS['results']}")
                logger.info(f"Figures saved in: {OUTPUT_DIRS['figures']}")
                logger.info(f"Data saved in: {OUTPUT_DIRS['data']}")
                logger.info("=" * 60)
            else:
                logger.error("Optimization failed")
        elif user_choice == '3':
            # Load latest results and run additional p-value analysis
            results = load_latest_results()
            if results:
                # Create plots
                create_plots(results)
                # Run additional p-value analysis
                create_p_values_analysis(results)
                logger.info("=" * 60)
                logger.info("Additional p-value analysis completed!")
                logger.info(f"Results loaded from: {find_latest_results()}")
                logger.info(f"Figures saved in: {OUTPUT_DIRS['figures']}")
                logger.info(f"Data saved in: {OUTPUT_DIRS['data']}")
                logger.info("=" * 60)
            else:
                logger.warning("No previous optimization results found. Cannot run additional p-value analysis.")
                logger.warning("Please run optimization first to get results.")
        elif user_choice == '4':
            # Run comprehensive analysis on latest results
            results = load_latest_results()
            if results:
                logger.info("=" * 60)
                logger.info("Running comprehensive analysis on latest results...")
                logger.info("=" * 60)
                
                # Run all additional analyses
                create_marginal_distribution_analysis(results)
                create_convergence_detailed_analysis(results)
                create_additional_statistical_tests(results)
                
                logger.info("=" * 60)
                logger.info("Comprehensive analysis completed!")
                logger.info(f"Results loaded from: {find_latest_results()}")
                logger.info(f"Figures saved in: {OUTPUT_DIRS['figures']}")
                logger.info("=" * 60)
            else:
                logger.warning("No previous optimization results found. Cannot run comprehensive analysis.")
                logger.warning("Please run optimization first to get results.")
        else:
            logger.error("Invalid choice. Exiting.")
            
    except Exception as e:
        logger.error(f"Script failed with error: {e}")
        logger.exception("Full traceback:")
        raise

if __name__ == "__main__":
    main()
