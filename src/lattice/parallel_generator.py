"""
Parallel lattice generator for WPSL2_Generate_Percolate.
Provides high-performance parallel generation of multiple lattices with batch organization.
"""

import time
import logging
from typing import List, Dict, Optional, Tuple, Callable, Any
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import secrets
import threading
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from lattice.generator import LatticeGenerator, NUM_LATTICE_PER_BATCH
from utils.config import Config

logger = logging.getLogger(__name__)


def generate_single_lattice_worker(lattice_id: int, times: List[int], discard_prob: float, 
                                 save_dir: str, seed: Optional[int] = None) -> Tuple[bool, str]:
    """
    Worker function for generating a single lattice (standalone for multiprocessing).
    
    Args:
        lattice_id: Unique lattice identifier
        times: List of time parameters
        discard_prob: Discard probability
        save_dir: Save directory
        seed: Random seed (auto-generated if None)
        
    Returns:
        (success, message) tuple
    """
    try:
        if seed is None:
            seed = secrets.randbits(64)
        
        # Create generator instance for this worker
        generator = LatticeGenerator(times, discard_prob, save_dir)
        
        # Generate lattice
        generator.generate_lattice(lattice_id, seed)
        
        return True, f"Successfully generated lattice {lattice_id}"
        
    except Exception as e:
        error_msg = f"Failed to generate lattice {lattice_id}: {str(e)}"
        return False, error_msg


class ParallelGenerator:
    """
    High-performance parallel lattice generator with batch organization and progress tracking.
    
    Features:
    - Multi-process lattice generation
    - Automatic batch organization (1000 files per batch)
    - Progress monitoring and reporting
    - Error handling and recovery
    - Memory-efficient processing
    - Configurable worker management
    """
    
    def __init__(self, times: List[int], discard_prob: float, save_dir: str, 
                 max_workers: Optional[int] = None):
        """
        Initialize parallel generator.
        
        Args:
            times: List of time parameters for lattice generation
            discard_prob: Probability of discarding top-right blocks
            save_dir: Base directory for saving lattice files
            max_workers: Maximum number of worker processes (None = auto-detect)
        """
        self.times = times
        self.discard_prob = discard_prob
        self.save_dir = Path(save_dir)
        self.max_workers = max_workers or max(1, mp.cpu_count() - 1)
        self.config = Config()
        
        # Progress tracking (simplified - no locks for multiprocessing compatibility)
        self._completed_count = 0
        self._total_count = 0
        self._start_time = None
        self._progress_callbacks = []
        
        # Statistics
        self.generation_stats = {
            'total_generated': 0,
            'total_time': 0.0,
            'average_time_per_lattice': 0.0,
            'batches_created': set(),
            'errors': []
        }
        
        logger.info(f"Initialized ParallelGenerator with {self.max_workers} workers, "
                   f" times={times}, discard_prob={discard_prob}")
    
    # def add_progress_callback(self, callback: Callable[[int, int, float], None]):
    #     """
    #     Add a progress callback function.

    #     Args:
    #         callback: Function that takes (completed, total, elapsed_time) as arguments
    #     """
    #     if not hasattr(self, '_progress_callbacks_lock'):
    #         self._progress_callbacks_lock = threading.Lock()
    #     with self._progress_callbacks_lock:
    #         self._progress_callbacks.append(callback)
    
    def _update_progress(self, increment: int = 1):
        """Update progress tracking and notify callbacks."""
        # Simplified progress tracking without locks (not thread-safe but works for single-threaded callback updates)
        self._completed_count += increment
        if self._start_time:
            elapsed = time.time() - self._start_time            
            for callback in self._progress_callbacks:
                try:
                    callback(self._completed_count, self._total_count, elapsed)
                except Exception as e:
                    logger.warning(f"Progress callback error: {e}")
    
    def generate_single_lattice(self, lattice_id: int, seed: Optional[int] = None) -> Tuple[bool, str]:
        """
        Generate a single lattice (wrapper for the worker function).
        
        Args:
            lattice_id: Unique lattice identifier
            seed: Random seed (auto-generated if None)
            
        Returns:
            (success, message) tuple
        """
        success, message = generate_single_lattice_worker(
            lattice_id, self.times, self.discard_prob, str(self.save_dir), seed
        )
        
        # Store errors in generation stats if failed
        if not success:
            self.generation_stats['errors'].append((lattice_id, message))
            
        return success, message
    
    def generate_lattice_range(self, start_id: int, end_id: int, 
                           progress_update_interval: int = 10) -> Dict[str, Any]:
        """
        Generate a range of lattices with progress tracking.
        
        Args:
            start_id: Starting lattice ID
            end_id: Ending lattice ID (exclusive)
            progress_update_interval: How often to update progress
            
        Returns:
            Dictionary with generation statistics
        """
        total_lattices = end_id - start_id
        self._total_count = total_lattices
        self._completed_count = 0
        self._start_time = time.time()
        
        logger.info(f"Starting batch generation: {start_id} to {end_id-1} "
                   f"({total_lattices} lattices) with {self.max_workers} workers")
        
        # Generate unique seeds for reproducibility
        seeds = [secrets.randbits(64) for _ in range(total_lattices)]
        
        # Create tasks
        tasks = [(start_id + i, seeds[i]) for i in range(total_lattices)]
        
        # Track results
        successful = 0
        failed = 0
        batch_dirs_created = set()
          # Process in parallel
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks using the standalone worker function
            future_to_task = {
                executor.submit(generate_single_lattice_worker, lattice_id, self.times, 
                              self.discard_prob, str(self.save_dir), seed): (lattice_id, seed)
                for lattice_id, seed in tasks
            }
              # Process completed tasks
            for i, future in enumerate(as_completed(future_to_task)):
                lattice_id, seed = future_to_task[future]
                
                try:
                    success, message = future.result()
                    if success:
                        successful += 1
                        # Track which batch directories were created
                        batch_num = lattice_id // NUM_LATTICE_PER_BATCH
                        batch_dirs_created.add(batch_num)
                    else:
                        failed += 1
                        # Store error in generation stats
                        self.generation_stats['errors'].append((lattice_id, message))
                        
                except Exception as e:
                    failed += 1
                    error_msg = f"Exception in worker for lattice {lattice_id}: {str(e)}"
                    logger.error(error_msg)
                    self.generation_stats['errors'].append((lattice_id, str(e)))
                
                # Update progress
                if (i + 1) % progress_update_interval == 0 or i == len(tasks) - 1:
                    self._update_progress(progress_update_interval if i < len(tasks) - 1 else (len(tasks) % progress_update_interval))
        
        # Calculate final statistics
        total_time = time.time() - self._start_time
        avg_time = total_time / total_lattices if total_lattices > 0 else 0
        
        # Update global statistics
        self.generation_stats.update({
            'total_generated': self.generation_stats['total_generated'] + successful,
            'total_time': self.generation_stats['total_time'] + total_time,
            'average_time_per_lattice': avg_time,
            'batches_created': self.generation_stats['batches_created'].union(batch_dirs_created)
        })
        
        results = {
            'total_requested': total_lattices,
            'successful': successful,
            'failed': failed,
            'total_time': total_time,
            'average_time_per_lattice': avg_time,
            'throughput_per_second': successful / total_time if total_time > 0 else 0,
            'batch_directories_created': len(batch_dirs_created),
            'start_id': start_id,
            'end_id': end_id
        }
        
        logger.info(f"Batch generation completed: {successful}/{total_lattices} successful, "
                   f"{failed} failed, {total_time:.2f}s total, "
                   f"{avg_time:.3f}s avg per lattice")
        
        return results
    def generate_multiple_lattices(self, total_lattices: int, 
                                starting_id: int = 0) -> Dict[str, Any]:
        """
        Generate multiple complete batches of lattices.
        
        Args:
            total_lattices: Total number of lattices to generate
            starting_id: Starting lattice ID
            
        Returns:
            Comprehensive generation statistics
        """
        logger.info(f"Starting generation of {total_lattices} lattices, "
                   f"starting from ID {starting_id}")
        
        # Calculate batch boundaries
        end_id = starting_id + total_lattices
        
        # Create directory structure
        self._ensure_directory_structure()
        
        # Generate all lattices
        results = self.generate_lattice_range(starting_id, end_id)
        
        # Add comprehensive statistics
        results.update({
            'configuration': {
                'times': self.times,
                'discard_prob': self.discard_prob,
                'max_workers': self.max_workers,
                'save_dir': str(self.save_dir)
            },
            'global_stats': self.generation_stats.copy()
        })
        
        return results
    
    def generate_parameter_sweep(self, time_params: List[int], 
                               discard_probs: List[float],
                               lattices_per_combination: int) -> Dict[str, Any]:
        """
        Generate lattices for multiple parameter combinations.
        
        Args:
            time_params: List of time parameters
            discard_probs: List of discard probabilities
            lattices_per_combination: Number of lattices per parameter combination
            
        Returns:
            Complete parameter sweep results
        """
        logger.info(f"Starting parameter sweep: {len(time_params)} time params, "
                   f"{len(discard_probs)} discard probs, "
                   f"{lattices_per_combination} lattices each")
        
        sweep_results = {}
        total_combinations = len(time_params) * len(discard_probs)
        current_lattice_id = 0
        
        for time_param in time_params:
            for discard_prob in discard_probs:
                combo_key = f"time_{time_param}_discard_{discard_prob}"
                logger.info(f"Processing parameter combination: {combo_key}")
                
                # Update generator parameters
                old_times = self.times
                old_discard = self.discard_prob
                
                self.times = [time_param]
                self.discard_prob = discard_prob
                
                # Generate lattices for this combination
                results = self.generate_lattice_range(
                    current_lattice_id, 
                    current_lattice_id + lattices_per_combination
                )
                
                sweep_results[combo_key] = results
                current_lattice_id += lattices_per_combination
                
                # Restore original parameters
                self.times = old_times
                self.discard_prob = old_discard
        
        # Summary statistics
        total_successful = sum(r['successful'] for r in sweep_results.values())
        total_failed = sum(r['failed'] for r in sweep_results.values())
        total_time = sum(r['total_time'] for r in sweep_results.values())
        
        summary = {
            'parameter_combinations': total_combinations,
            'total_lattices_requested': total_combinations * lattices_per_combination,
            'total_successful': total_successful,
            'total_failed': total_failed,
            'total_time': total_time,
            'average_time_per_combination': total_time / total_combinations if total_combinations > 0 else 0,
            'results_by_combination': sweep_results
        }
        
        logger.info(f"Parameter sweep completed: {total_successful} successful, "
                   f"{total_failed} failed, {total_time:.2f}s total")
        
        return summary
    
    def _ensure_directory_structure(self):
        """Ensure the base directory structure exists."""
        self.save_dir.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Ensured directory structure: {self.save_dir}")
    def get_progress_summary(self) -> Dict[str, Any]:
        """Get current progress summary."""
        elapsed = time.time() - self._start_time if self._start_time else 0
        remaining = self._total_count - self._completed_count
        
        return {
            'completed': self._completed_count,
            'total': self._total_count,
            'percentage': (self._completed_count / self._total_count * 100) if self._total_count > 0 else 0,
            'elapsed_time': elapsed,
            'estimated_remaining': (elapsed / self._completed_count * remaining) if self._completed_count > 0 else 0,
            'throughput': self._completed_count / elapsed if elapsed > 0 else 0
        }
    
    def cleanup(self):
        """Clean up resources and log final statistics."""
        logger.info("ParallelGenerator cleanup:")
        logger.info(f"  Total lattices generated: {self.generation_stats['total_generated']}")
        logger.info(f"  Total time: {self.generation_stats['total_time']:.2f}s")
        logger.info(f"  Average time per lattice: {self.generation_stats['average_time_per_lattice']:.3f}s")
        logger.info(f"  Batch directories created: {len(self.generation_stats['batches_created'])}")
        if self.generation_stats['errors']:
            logger.warning(f"  Errors encountered: {len(self.generation_stats['errors'])}")


def simple_progress_callback(completed: int, total: int, elapsed_time: float):
    """Simple progress callback that logs to console."""
    percentage = (completed / total * 100) if total > 0 else 0
    throughput = completed / elapsed_time if elapsed_time > 0 else 0
    print(f"Progress: {completed}/{total} ({percentage:.1f}%) - "
        f"{throughput:.1f} lattices/sec - {elapsed_time:.1f}s elapsed")


def create_parallel_generator_from_config(config_path: str = "config/settings.yaml") -> ParallelGenerator:
    """
    Create a ParallelGenerator instance from configuration file.
    
    Args:
        config_path: Path to configuration YAML file
        
    Returns:
        Configured ParallelGenerator instance
    """
    config = Config(config_path)
    
    lattice_config = config.lattice_generation
    processing_config = config.processing
    
    generator = ParallelGenerator(
        times=lattice_config.get('times', [1000, 2000, 5000]),
        discard_prob=lattice_config.get('discard_prob', 0.05),
        save_dir=lattice_config.get('save_dir', 'data/lattice_data'),
        max_workers=processing_config.get('max_workers'),
    )

    return generator
