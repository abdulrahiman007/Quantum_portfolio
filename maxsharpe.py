import itertools
import numpy as np
from math import sqrt, pi
from qiskit import QuantumCircuit
from qiskit_aer.primitives import SamplerV2 as Sampler

def classical_best(mu, sigma, costs, B, tau, rf=0.0):
    """
    Finds the best portfolio using a classical brute-force search for validation.
    It checks every possible combination of assets.
    """
    n = len(mu)
    best_portfolio = None
    best_sharpe_ratio = -1e9  # Initialize with a very low number
    best_mask = None

    # Iterate through all possible portfolio sizes (from 1 to n assets)
    for r in range(1, n + 1):
        # Iterate through all combinations of that size
        for combo in itertools.combinations(range(n), r):
            total_cost = sum(costs[i] for i in combo)
            
            # Skip portfolios that are over budget
            if total_cost > B:
                continue

            # Calculate portfolio metrics for an equally weighted portfolio
            w = np.array([1 / len(combo) if i in combo else 0 for i in range(n)])
            cov_matrix = np.diag(np.array(sigma)**2)
            
            port_return = w.dot(mu)
            port_variance = w.dot(cov_matrix).dot(w)
            port_std_dev = sqrt(port_variance) if port_variance > 0 else 0.0
            
            sharpe_ratio = (port_return - rf) / port_std_dev if port_std_dev > 0 else 0.0

            # Check if this is the best portfolio found so far that meets the threshold
            if sharpe_ratio >= tau and sharpe_ratio > best_sharpe_ratio:
                best_sharpe_ratio = sharpe_ratio
                best_portfolio = (list(combo), total_cost, port_return, port_std_dev)
                best_mask = ''.join('1' if i in combo else '0' for i in range(n))
    
    if best_portfolio is None:
        return None

    return {
        'mask': best_mask,
        'indices': best_portfolio[0],
        'cost': best_portfolio[1],
        'return': round(best_portfolio[2], 6),
        'vol': round(best_portfolio[3], 6),
        'sharpe': round(best_sharpe_ratio, 6)
    }

def max_sharpe_circuit(mu, sigma, costs, B, tau):
    """
    Builds the quantum circuit for the portfolio optimization problem.
    """
    n = len(mu)
    # Create a circuit with n choice qubits and 1 flag qubit
    qc = QuantumCircuit(n + 1)
    
    # Define qubit registers for clarity
    asset_qubits = list(range(n))
    flag_qubit = [n]
    
    # 1. Create hypotheses: Put all asset qubits in superposition
    qc.h(asset_qubits)
    
    # 2. & 3. Apply biases and penalties
    for i in range(n):
        # Soft bias: Rotate the flag based on the asset's return (mu)
        # Higher return -> larger rotation -> higher chance of being measured as '1'
        theta = (mu[i] / max(mu)) * (pi / 3)  # Scale angle for better effect
        qc.cry(theta, asset_qubits[i], flag_qubit[0])
        
        # Hard penalty: Apply a phase flip for assets that are undesirable
        sharpe = mu[i] / sigma[i] if sigma[i] > 0 else 0
        if sharpe < tau or costs[i] > B:
            qc.cz(asset_qubits[i], flag_qubit[0])
            
    qc.barrier()
    # 4. Measure all qubits 
    qc.measure_all()
    return qc

def run_interactive():
    """
    Runs the full interactive quantum portfolio optimization and validation.
    """
    print("=== Max Sharpe (Toy) Quantum Portfolio Optimizer ===")
    print("Enter the financial data for the assets you want to consider.\n")
    
    try:
        # Get user inputs for financial parameters
        n = int(input("Enter the number of assets: "))
        if n <= 0:
            print("Error: Number of assets must be positive.")
            return

        mu = list(map(float, input(f"Enter {n} values for μ (expected returns), separated by space: ").split()))
        sigma = list(map(float, input(f"Enter {n} values for σ (risks/volatility), separated by space: ").split()))
        costs = list(map(float, input(f"Enter {n} values for asset costs, separated by space: ").split()))
        
        # Validate list lengths
        if not (len(mu) == n and len(sigma) == n and len(costs) == n):
            print(f"Error: Please enter exactly {n} values for each list.")
            return

        B = float(input("Enter the total budget B: "))
        tau = float(input("Enter the minimum Sharpe ratio threshold τ: "))
        
        print("\nBuilding quantum circuit and running simulation...\n")

        # Build and run the quantum circuit
        qc = max_sharpe_circuit(mu, sigma, costs, B, tau)
        sampler = Sampler() 
        shots = 2048 # Use more shots for better statistics
        job = sampler.run([qc], shots=shots)
        result = job.result()[0]
        counts = result.data.meas.get_counts()
        sorted_res = sorted(counts.items(), key=lambda item: -item[1])

        # --- Display Quantum Results ---
        print("--- Quantum Results ---")
        print("Top 5 Measured Portfolios (Portfolio Mask → Probability):")
        for bitstring, count in sorted_res[:5]:
            # The quantum bitstring includes the flag qubit at the start, so we slice it off
            # and reverse the rest to match our 'asset 0, asset 1, ...' order.
            asset_mask = bitstring[1:][::-1]
            probability = count / shots
            print(f"  {asset_mask}   →   {probability:.4f}")
        
        # --- Display Classical Validation ---
        print("\n--- Classical Validation ---")
        classical_result = classical_best(mu, sigma, costs, B, tau)
        if classical_result:
            print("Optimal Portfolio (found by brute-force):")
            print(classical_result)
        else:
            print("No portfolio found that meets the budget and Sharpe threshold.")

        # --- Display Final Conclusion ---
        print("\n--- Conclusion ---")
        if not classical_result:
            print("Classical search found no valid portfolio. The quantum results explore the nearest options.")
        else:
            quantum_best_mask = sorted_res[0][0][1:][::-1]
            if quantum_best_mask == classical_result['mask']:
                print(" Success! The most measured quantum result matches the optimal classical solution.")
            else:
                print(" The most measured quantum portfolio is a good candidate, but not the exact classical optimum.")
                print(f"   Quantum guess: {quantum_best_mask}")
                print(f"   Classical best: {classical_result['mask']}")

    except ValueError:
        print("\nError: Invalid input. Please make sure you enter numbers only.")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")

if __name__ == "__main__":
    run_interactive()
