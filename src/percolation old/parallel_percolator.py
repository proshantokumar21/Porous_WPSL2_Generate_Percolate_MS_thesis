from typing import List, Tuple
import os
import pickle
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import Config
from percolation.preprocessor import Preprocessor
from percolation.percolator import Percolator
from tqdm import tqdm


def first_span_percolation_worker(lattice_data, n: int = 1000):
    """Worker function to percolate a single time step."""
    percolator = Percolator(lattice_data=lattice_data)
    return percolator.multiple_bond_percolation_first_span(n=n)

def thermodynamic_percolation_worker(lattice_data, n: int = 1000):
    """Worker function to percolate a single time step."""
    percolator = Percolator(lattice_data=lattice_data)
    return percolator.multiple_bond_percolation_thermodynamic(n=n)

class ParallelPercolator:
    def __init__(self, times: List, discard_prob: float, 
                 data_dir: str = "data/lattice_data",
                 results_dir: str = "data/percolation_results",
                 num_workers: int = 4,
                 first_span_iterations: int = 1000,
                 thermodynamic_iterations: int = 1000):
        """Initialize ParallelPercolator with preprocessor and percolator."""
        self.times = times
        self.discard_prob = discard_prob
        self.data_dir = data_dir
        self.preprocessor = Preprocessor(times, discard_prob, data_dir)
        self.num_workers = num_workers
        self.results_dir = results_dir
        self.first_span_iterations = first_span_iterations
        self.thermodynamic_iterations = thermodynamic_iterations

        # Ensure results directory exists
        os.makedirs(self.results_dir, exist_ok=True)
        # Create subdirectories for each time and discard probability
        for time in self.times:
            time_dir = f"{self.results_dir}/time_{time}/discard_{self.discard_prob}"
            os.makedirs(time_dir, exist_ok=True)

    def process(self, batch_id: int, first_span: bool = True, thermodynamic: bool = True):
        """Process data in parallel using the preprocessor and percolator."""
        lattice_files = self.preprocessor.process(batch_id)
        
        for time in self.times:
            # Load previous results from file
            existing_results = self._load_existing_results(time, self.discard_prob)

            if first_span:
                # If the batch has already been processed, skip it
                if batch_id in existing_results['processed_batches_first_span']:
                    print(f"Batch {batch_id} for time {time} already processed for first span.")

                else:
                    # Use ProcessPoolExecutor to parallelize the percolation tasks
                    with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                        futures = []
                        for lattice_data in lattice_files[time]:
                            futures.append(executor.submit(first_span_percolation_worker, lattice_data, self.first_span_iterations))
                        
                        # Collect results from futures with progress tracking
                        for future in tqdm(as_completed(futures), total=len(futures), desc=f"Processing first span for batch {batch_id} time {time}"):
                            result = future.result()
                            existing_results['first_span_results'].extend(result)

                    # Mark the batch as processed
                    existing_results['processed_batches_first_span'].append(batch_id)

                    # Save the results to file
                    self._save_results(time, self.discard_prob, existing_results)

            if thermodynamic:
                # If the batch has already been processed, skip it
                if batch_id in existing_results['processed_batches_thermodynamic']:
                    print(f"Batch {batch_id} for time {time} already processed for thermodynamic.")
                else:
                    # Use ProcessPoolExecutor to parallelize the percolation tasks
                    with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                        futures = []
                        for lattice_data in lattice_files[time]:
                            futures.append(executor.submit(thermodynamic_percolation_worker, lattice_data, self.thermodynamic_iterations))
                        # Collect results from futures with progress tracking
                        for future in tqdm(as_completed(futures), total=len(futures), desc=f"Processing thermodynamic for batch {batch_id} time {time}"):
                            result = future.result()
                            existing_results['thermodynamic_results']['count'] += 1
                            existing_results['thermodynamic_results']['entropy_sum'] += result['entropy']
                            existing_results['thermodynamic_results']['order_parameter_sum'] += result['order_param']
                            existing_results['thermodynamic_results']['susceptibility_sum'] += result['susceptibility']
                            existing_results['thermodynamic_results']['specific_heat_sum'] += result['specific_heat']
                            existing_results['thermodynamic_results']['binder_cumulant_sum'] += result['binder_cumulant']
                            if len(existing_results['thermodynamic_results']['p_points']) == 0:
                                existing_results['thermodynamic_results']['p_points'] = result['p_points']

                    # Mark the batch as processed
                    existing_results['processed_batches_thermodynamic'].append(batch_id)

                    # Save the results to file
                    self._save_results(time, self.discard_prob, existing_results)
    
    def _load_existing_results(self, time: str, discard_prob: float):
        """Load existing results for a given time and discard probability."""
        results_file = f"{self.results_dir}/time_{time}/discard_{discard_prob}/percolation_{time}_discard_{discard_prob}.pkl"
        if os.path.exists(results_file):
            with open(results_file, 'rb') as f:
                return pickle.load(f)
        else:
            # Create the parent directory if it doesn't exist
            os.makedirs(os.path.dirname(results_file), exist_ok=True)
            return {
            'processed_batches_first_span': [],
            'first_span_results': [],
            'processed_batches_thermodynamic': [],
            'thermodynamic_results': {
                'count': 0,
                'entropy_sum': 0.0,
                'order_parameter_sum': 0.0,
                'susceptibility_sum': 0.0,
                'specific_heat_sum': 0.0,
                'binder_cumulant_sum': 0.0,
                'p_points': []
            }
        }

    def _save_results(self, time: str, discard_prob: float, results):
        """Save results to a file."""
        results_file = f"{self.results_dir}/time_{time}/discard_{discard_prob}/percolation_{time}_discard_{discard_prob}.pkl"
        with open(results_file, 'wb') as f:
            pickle.dump(results, f)
    
def create_parallel_percolator_from_config(config_path: str = "config/settings.yaml") -> ParallelPercolator:
    """Create a ParallelPercolator instance from configuration."""
    config = Config(config_path)
    percolation_config = config.percolation

    times = percolation_config.get('times', [])
    discard_prob = percolation_config.get('discard_prob', 0.0)
    data_dir = percolation_config.get('source_dir', 'data/lattice_data')
    results_dir = percolation_config.get('results_dir', 'data/percolation_results')
    num_workers = percolation_config.get('max_workers', 4)
    first_span_iterations = percolation_config.get('first_span_iterations', 1000)
    thermodynamic_iterations = percolation_config.get('thermodynamic_iterations', 1000)
    
    return ParallelPercolator(
        times, discard_prob, data_dir, 
        results_dir,num_workers,
        first_span_iterations,
        thermodynamic_iterations
    )  # type: ignore