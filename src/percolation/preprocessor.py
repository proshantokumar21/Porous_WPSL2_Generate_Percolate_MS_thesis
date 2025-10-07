"""
This module contains the Preprocessor class. It creates a list of lattice files available.
"""

from typing import List, Tuple
import os
import sys
from pathlib import Path
import gzip
import pickle

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import Config

class Preprocessor:
    def __init__(self, discard_prob: float, 
                data_dir: str = "data/lattice_data"): # type: ignore
        """Initialize preprocessor with configuration."""
        self.discard_prob = discard_prob
        self.data_dir = data_dir

    def process(self, batch_id: int, time: int) -> List[str]:
        """Main method to process data."""
        self.batch_id = batch_id
        self.lattice_directory = f"{self.data_dir}/time_{time}/discard_{self.discard_prob}/batch_{batch_id}"

        # Get list of lattice files in the directory
        self.lattice_files = self._get_lattice_files(time)

        # Load lattice data from files
        self.lattice_data = self._load_lattice()

        return self.lattice_data

    def _get_lattice_files(self, time):
        """Get list of lattice files in the directory."""
        lattice_files = []
        if not os.path.exists(self.lattice_directory): # type: ignore
            raise FileNotFoundError(f"Directory does not exist: {self.lattice_directory}")
        lattice_files = [f"{self.lattice_directory}/{filename}" for filename in os.listdir(self.lattice_directory)]
            
        return lattice_files
    
    def _load_lattice(self):
        """Load lattice data from a file.
        
        The lattice data is a pkl.gz file
        containing a dictionary with lattice information.
        The dictionary has following structure:
        {
            'id': lattice_id,
            'seed': seed for lattice generation,
            'lattice_size': number of sites (nodes) in the lattice,
            'bonds': list of bonds (excluding periodic) in the lattice,
            'periodic_bonds': list of periodic bonds in the lattice,
            'left_boundary': ids of nodes on the left boundary,
            'right_boundary': ids of nodes on the right boundary,
            'bottom_boundary': ids of nodes on the bottom boundary,
            'top_boundary': ids of nodes on the top boundary,
            'time': lattice generation time,
            'discard_prob': discard probability used in generation,
            'areas': list of areas for each node
        }
        """
        lattice_data = []
        for lattice_file in self.lattice_files:
            # Load the lattice data from a gzipped pickle file
            with gzip.open(lattice_file, 'rb') as f:
                lattice_data.append(pickle.load(f)) # type: ignore

        return lattice_data
    

def create_preprocessor_from_config(config_path: str = "config/settings.yaml") -> Preprocessor:
    """Create a Preprocessor instance from configuration."""
    config = Config(config_path)
    percolation_config = config.percolation

    times = percolation_config.get('times', [])
    discard_prob = percolation_config.get('discard_prob', 0.0)
    data_dir = percolation_config.get('source_dir', 'data/lattice_data')
    
    return Preprocessor(times, discard_prob, data_dir)  # type: ignore