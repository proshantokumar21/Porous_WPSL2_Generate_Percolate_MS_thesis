"""
Configuration management for WPSL2_Generate_Percolate.
"""

import yaml
import os
from typing import Dict, Any


class Config:
    """Configuration manager for WPSL2 project."""
    
    def __init__(self, config_path: str = "config/settings.yaml"):
        self.config_path = config_path
        self._config = self.load_config()
    
    def load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        return config
    
    def get(self, key: str, default=None):
        """Get configuration value."""
        keys = key.split('.')
        value = self._config
        for k in keys:
            value = value.get(k, default) if isinstance(value, dict) else default
        return value
    
    def __getitem__(self, key: str):
        """Dict-like access to config values."""
        return self.get(key)
    
    @property
    def lattice_generation(self):
        """Get lattice generation config."""
        return self._config.get('lattice_generation', {})
    
    @property
    def processing(self):
        """Get processing config."""
        return self._config.get('processing', {})
    
    @property
    def percolation(self):
        """Get percolation config."""
        return self._config.get('percolation', {})
    
    @property
    def statistics(self):
        """Get statistics config."""
        return self._config.get('statistics', {})


def load_config(config_path: str = "config/settings.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def get_config() -> Dict[str, Any]:
    """Get default configuration."""
    return load_config()
