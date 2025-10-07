"""
This module contains the Preprocessor class. It creates a list of lattice files available.
"""

from typing import List, Tuple
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import Config

class Preprocessor:
    def __init__(self, times: List, discard_prob: float, 
                data_dir: str = "data/lattice_data"): # type: ignore
        """Initialize preprocessor with configuration."""
        self.times = times
        self.discard_prob = discard_prob
        self.data_dir = data_dir

    def process(self, batch_id: int) -> dict:
        """Main method to process data."""
        self.batch_id = batch_id
        self.lattice_directory = {time: f"{self.data_dir}/time_{time}/discard_{self.discard_prob}/batch_{batch_id}" 
                          for time in self.times}

        # Get list of lattice files in the directory
        self.lattice_files = self._get_lattice_files()

        return self.lattice_files

    def _get_lattice_files(self):
        """Get list of lattice files in the directory."""
        lattice_files = {}
        for time, directory in self.lattice_directory.items():
            if not os.path.exists(directory):
                raise FileNotFoundError(f"Directory does not exist: {directory}")
            lattice_files[time] = [f"{directory}/{filename}" for filename in os.listdir(directory)]
            
        return lattice_files
    

def create_preprocessor_from_config(config_path: str = "config/settings.yaml") -> Preprocessor:
    """Create a Preprocessor instance from configuration."""
    config = Config(config_path)
    percolation_config = config.percolation

    times = percolation_config.get('times', [])
    discard_prob = percolation_config.get('discard_prob', 0.0)
    data_dir = percolation_config.get('source_dir', 'data/lattice_data')
    
    return Preprocessor(times, discard_prob, data_dir)  # type: ignore