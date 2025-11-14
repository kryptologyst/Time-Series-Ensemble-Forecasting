"""Configuration management utilities."""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional


class Config:
    """Configuration manager for the time series ensemble project."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file. If None, uses default config.yaml.
        """
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        
        self.config_path = Path(config_path)
        self._config: Dict[str, Any] = {}
        self.load_config()
    
    def load_config(self) -> None:
        """Load configuration from YAML file."""
        try:
            with open(self.config_path, 'r') as file:
                self._config = yaml.safe_load(file)
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing configuration file: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation.
        
        Args:
            key: Configuration key in dot notation (e.g., 'models.arima.order')
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        value = self._config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """Set configuration value using dot notation.
        
        Args:
            key: Configuration key in dot notation
            value: Value to set
        """
        keys = key.split('.')
        config = self._config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save_config(self) -> None:
        """Save current configuration to file."""
        with open(self.config_path, 'w') as file:
            yaml.dump(self._config, file, default_flow_style=False, indent=2)
    
    def get_data_config(self) -> Dict[str, Any]:
        """Get data configuration."""
        return self.get('data', {})
    
    def get_model_config(self, model_name: str) -> Dict[str, Any]:
        """Get configuration for specific model.
        
        Args:
            model_name: Name of the model (arima, prophet, lstm, transformer)
            
        Returns:
            Model configuration dictionary
        """
        return self.get(f'models.{model_name}', {})
    
    def get_ensemble_config(self) -> Dict[str, Any]:
        """Get ensemble configuration."""
        return self.get('ensemble', {})
    
    def get_forecasting_config(self) -> Dict[str, Any]:
        """Get forecasting configuration."""
        return self.get('forecasting', {})
    
    def get_evaluation_config(self) -> Dict[str, Any]:
        """Get evaluation configuration."""
        return self.get('evaluation', {})
    
    def get_visualization_config(self) -> Dict[str, Any]:
        """Get visualization configuration."""
        return self.get('visualization', {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration."""
        return self.get('logging', {})
    
    def get_paths_config(self) -> Dict[str, str]:
        """Get paths configuration."""
        return self.get('paths', {})
    
    def create_directories(self) -> None:
        """Create necessary directories based on configuration."""
        paths_config = self.get_paths_config()
        base_dir = Path(__file__).parent.parent.parent
        
        for path_name, path_value in paths_config.items():
            full_path = base_dir / path_value
            full_path.mkdir(parents=True, exist_ok=True)


# Global configuration instance
config = Config()
