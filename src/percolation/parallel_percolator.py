from typing import List, Tuple
import os
import pickle
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys

from joblib import Parallel, delayed, parallel_backend
from tqdm import tqdm
import traceback
import gc
import multiprocessing as mp

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import Config
from percolation.preprocessor import Preprocessor
from percolation.percolator import Percolator



def first_span_percolation_worker(lattice_data, n: int = 1000):
    """Worker function to percolate a single time step with memory management."""
    try:
        percolator = Percolator(lattice_data=lattice_data)
        result = percolator.multiple_bond_percolation_first_span(n=n)
        
        # Explicit cleanup to prevent memory leaks in multiprocessing
        del percolator
        gc.collect()
        
        return result
    except Exception as e:
        traceback.print_exc()
        gc.collect()
        return []

def thermodynamic_percolation_worker(lattice_data, n: int = 1000):
    """Worker function to percolate a single time step with memory management."""
    try:
        percolator = Percolator(lattice_data=lattice_data)
        result = percolator.multiple_bond_percolation_thermodynamic(n=n)
        
        # Explicit cleanup to prevent memory leaks in multiprocessing
        del percolator
        gc.collect()
        
        return result
    except Exception as e:
        traceback.print_exc()
        gc.collect()
        return None

class ParallelPercolator:
    def __init__(self, times: List, discard_prob: float, 
                 data_dir: str = "data/lattice_data",
                 results_dir: str = "data/percolation_results",
                 num_workers: int = 70,  # Default to 70 cores for your beast machine!
                 first_span_iterations: int = 1000,
                 thermodynamic_iterations: int = 1000):
        """Initialize ParallelPercolator with preprocessor and percolator."""
        self.times = times
        self.discard_prob = discard_prob
        self.data_dir = data_dir
        self.preprocessor = Preprocessor(discard_prob, data_dir)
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

    def process(self, batch_id: int, first_span: bool = True, thermodynamic: bool = True, save: bool = True):
        """
        Process data using TRUE multiprocessing for 100% CPU utilization on all 70 cores!
        This method uses the loky backend which bypasses the GIL completely.
        """
        # Set multiprocessing start method for better compatibility
        mp.set_start_method('spawn', force=True)
        
        try:
            for time in self.times:
                all_lattice_data = self.preprocessor.process(batch_id, time)
                print(f"Processing time {time} for batch {batch_id} using {self.num_workers} workers")
                
                # Load previous results from file
                existing_results = self._load_existing_results(time, self.discard_prob)

                if first_span:
                    if batch_id in existing_results['processed_batches_first_span']:
                        print(f"Batch {batch_id} for time {time} already processed for first span.")
                    else:
                        # Use loky backend for TRUE multiprocessing - ALL 70 CORES!
                        with parallel_backend('loky'):
                            results = Parallel(
                                n_jobs=self.num_workers,  # NUM OF CORES!
                                backend='loky', 
                                batch_size=10,  # NUM of TASKS (lattice) each core will handle at once
                                verbose=10  # See the cores working!
                            )(
                                delayed(first_span_percolation_worker)(
                                    lattice_data, self.first_span_iterations
                                ) for lattice_data in tqdm(
                                    all_lattice_data, 
                                    desc=f"First span batch {batch_id} time {time}: "
                                )
                            )

                        # Flatten results (each result is a list)
                        for res in results:
                            if res:
                                existing_results['first_span_results'].extend(res)

                        existing_results['processed_batches_first_span'].append(batch_id)
                        if save:
                            self._save_results(time, self.discard_prob, existing_results)
                        print(f"✅ First span completed!")

                if thermodynamic:
                    if batch_id in existing_results['processed_batches_thermodynamic']:
                        print(f"Batch {batch_id} for time {time} already processed for thermodynamic.")
                    else:
                        # Use loky backend for TRUE multiprocessing - ALL 70 CORES!
                        with parallel_backend('loky'):
                            results = Parallel(
                                n_jobs=self.num_workers,  # ALL YOUR CORES!
                                backend='loky', 
                                batch_size=10,  # NUM of TASKS (lattice) each core will handle at once
                                verbose=10  # See the cores working!
                            )(
                                delayed(thermodynamic_percolation_worker)(
                                    lattice_data, self.thermodynamic_iterations
                                ) for lattice_data in tqdm(
                                    all_lattice_data, 
                                    desc=f"Thermodynamic batch {batch_id} time {time} : "
                                )
                            )

                        # Process results
                        for result in results:
                            if result is not None:
                                existing_results['thermodynamic_results']['count'] += 1
                                existing_results['thermodynamic_results']['entropy_sum'] += result['entropy']
                                existing_results['thermodynamic_results']['order_parameter_sum'] += result['order_param']
                                existing_results['thermodynamic_results']['susceptibility_sum'] += result['susceptibility']
                                existing_results['thermodynamic_results']['specific_heat_sum'] += result['specific_heat']
                                existing_results['thermodynamic_results']['binder_cumulant_sum'] += result['binder_cumulant']
                                if len(existing_results['thermodynamic_results']['p_points']) == 0:
                                    existing_results['thermodynamic_results']['p_points'] = result['p_points']

                        existing_results['processed_batches_thermodynamic'].append(batch_id)
                        if save:
                            self._save_results(time, self.discard_prob, existing_results)
                        print(f"✅ Thermodynamic completed")
                
                # Force cleanup between time steps
                gc.collect()
                
        except Exception as e:
            print(f"❌ Error in process: {e}")
            traceback.print_exc()
            raise
    
def create_parallel_percolator_from_config(config_path: str = "config/settings.yaml") -> ParallelPercolator:
    """Create a ParallelPercolator instance from configuration."""
    config = Config(config_path)
    percolation_config = config.percolation

    times = percolation_config.get('times', [])
    discard_prob = percolation_config.get('discard_prob', 0.0)
    data_dir = percolation_config.get('source_dir', 'data/lattice_data')
    results_dir = percolation_config.get('results_dir', 'data/percolation_results')
    num_workers = percolation_config.get('max_workers', 4)  # Default to 4!
    first_span_iterations = percolation_config.get('first_span_iterations', 1000)
    thermodynamic_iterations = percolation_config.get('thermodynamic_iterations', 1000)
    
    return ParallelPercolator(
        times, discard_prob, data_dir, 
        results_dir,num_workers,
        first_span_iterations,
        thermodynamic_iterations
    )  # type: ignore