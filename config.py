"""
Configuration Management for Data Analysis Toolkit
Centralized configuration with environment variable support
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
from enum import Enum

class Environment(Enum):
    DEVELOPMENT = "development"
    TESTING = "testing"
    PRODUCTION = "production"

@dataclass
class DatabaseConfig:
    """Database configuration"""
    host: str = "localhost"
    port: int = 5432
    database: str = "data_analyzer"
    username: str = "postgres"
    password: str = ""
    ssl_mode: str = "prefer"
    connection_pool_size: int = 10
    connection_timeout: int = 30

@dataclass
class RedisConfig:
    """Redis configuration"""
    host: str = "localhost"
    port: int = 6379
    password: str = ""
    db: int = 0
    max_connections: int = 20
    socket_timeout: int = 5
    socket_connect_timeout: int = 5

@dataclass
class MLConfig:
    """Machine Learning configuration"""
    default_algorithm: str = "random_forest"
    cv_folds: int = 5
    test_size: float = 0.2
    random_state: int = 42
    max_training_time: int = 3600  # seconds
    early_stopping_rounds: int = 10
    model_cache_size: int = 100
    feature_selection_threshold: float = 0.01

@dataclass
class VisualizationConfig:
    """Visualization configuration"""
    default_theme: str = "seaborn"
    figure_size: tuple = (12, 8)
    dpi: int = 300
    color_palette: str = "viridis"
    font_size: int = 12
    grid_style: bool = True
    save_format: str = "png"
    max_plots_per_row: int = 3

@dataclass
class LoggingConfig:
    """Logging configuration"""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_path: str = "logs/data_analyzer.log"
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5
    console_output: bool = True

@dataclass
class APIConfig:
    """API configuration"""
    host: str = "0.0.0.0"
    port: int = 5000
    debug: bool = False
    cors_origins: list = None
    rate_limit_requests: int = 100
    rate_limit_window: int = 60  # seconds
    jwt_secret: str = "your-secret-key"
    jwt_expiration: int = 3600  # seconds

    def __post_init__(self):
        if self.cors_origins is None:
            self.cors_origins = ["http://localhost:3000", "http://localhost:5000"]

@dataclass
class Config:
    """Main configuration class"""
    environment: Environment = Environment.DEVELOPMENT
    database: DatabaseConfig = None
    redis: RedisConfig = None
    ml: MLConfig = None
    visualization: VisualizationConfig = None
    logging: LoggingConfig = None
    api: APIConfig = None

    def __post_init__(self):
        if self.database is None:
            self.database = DatabaseConfig()
        if self.redis is None:
            self.redis = RedisConfig()
        if self.ml is None:
            self.ml = MLConfig()
        if self.visualization is None:
            self.visualization = VisualizationConfig()
        if self.logging is None:
            self.logging = LoggingConfig()
        if self.api is None:
            self.api = APIConfig()

class ConfigManager:
    """Configuration manager with environment variable support"""

    def __init__(self, config_file: Optional[str] = None):
        self.config_file = config_file or self._find_config_file()
        self._config = None

    def _find_config_file(self) -> str:
        """Find configuration file in standard locations"""
        search_paths = [
            Path.cwd() / "config.json",
            Path.cwd() / "config" / "config.json",
            Path.home() / ".data_analyzer" / "config.json",
            Path("/etc/data_analyzer/config.json")
        ]

        for path in search_paths:
            if path.exists():
                return str(path)

        return "config.json"

    def load_config(self) -> Config:
        """Load configuration from file and environment variables"""
        config_data = {}

        # Load from file if exists
        if Path(self.config_file).exists():
            with open(self.config_file, 'r') as f:
                config_data = json.load(f)

        # Override with environment variables
        config_data = self._override_from_env(config_data)

        # Create configuration object
        self._config = self._create_config_from_dict(config_data)
        return self._config

    def _override_from_env(self, config_data: Dict[str, Any]) -> Dict[str, Any]:
        """Override configuration with environment variables"""
        # Database
        config_data.setdefault('database', {})
        config_data['database']['host'] = os.getenv('DB_HOST', config_data['database'].get('host', 'localhost'))
        config_data['database']['port'] = int(os.getenv('DB_PORT', config_data['database'].get('port', 5432)))
        config_data['database']['database'] = os.getenv('DB_NAME', config_data['database'].get('database', 'data_analyzer'))
        config_data['database']['username'] = os.getenv('DB_USER', config_data['database'].get('username', 'postgres'))
        config_data['database']['password'] = os.getenv('DB_PASSWORD', config_data['database'].get('password', ''))

        # Redis
        config_data.setdefault('redis', {})
        config_data['redis']['host'] = os.getenv('REDIS_HOST', config_data['redis'].get('host', 'localhost'))
        config_data['redis']['port'] = int(os.getenv('REDIS_PORT', config_data['redis'].get('port', 6379)))
        config_data['redis']['password'] = os.getenv('REDIS_PASSWORD', config_data['redis'].get('password', ''))

        # API
        config_data.setdefault('api', {})
        config_data['api']['host'] = os.getenv('API_HOST', config_data['api'].get('host', '0.0.0.0'))
        config_data['api']['port'] = int(os.getenv('API_PORT', config_data['api'].get('port', 5000)))
        config_data['api']['debug'] = os.getenv('DEBUG', str(config_data['api'].get('debug', False))).lower() == 'true'
        config_data['api']['jwt_secret'] = os.getenv('JWT_SECRET', config_data['api'].get('jwt_secret', 'your-secret-key'))

        # Environment
        env_str = os.getenv('ENVIRONMENT', 'development').lower()
        config_data['environment'] = env_str

        return config_data

    def _create_config_from_dict(self, data: Dict[str, Any]) -> Config:
        """Create Config object from dictionary"""
        # Convert environment string to enum
        env_str = data.get('environment', 'development')
        environment = Environment(env_str.lower())

        # Create sub-configs
        database = DatabaseConfig(**data.get('database', {}))
        redis = RedisConfig(**data.get('redis', {}))
        ml = MLConfig(**data.get('ml', {}))
        visualization = VisualizationConfig(**data.get('visualization', {}))
        logging = LoggingConfig(**data.get('logging', {}))
        api = APIConfig(**data.get('api', {}))

        return Config(
            environment=environment,
            database=database,
            redis=redis,
            ml=ml,
            visualization=visualization,
            logging=logging,
            api=api
        )

    def save_config(self, config: Config, file_path: Optional[str] = None):
        """Save configuration to file"""
        save_path = file_path or self.config_file

        # Convert to dictionary
        config_dict = asdict(config)

        # Convert enum to string
        config_dict['environment'] = config.environment.value

        # Ensure directory exists
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)

        with open(save_path, 'w') as f:
            json.dump(config_dict, f, indent=2)

    def get_config(self) -> Optional[Config]:
        """Get current configuration"""
        return self._config

    def update_config(self, updates: Dict[str, Any]) -> Config:
        """Update configuration with new values"""
        if self._config is None:
            self._config = Config()

        # Apply updates recursively
        self._update_nested_dict(asdict(self._config), updates)

        # Recreate config object
        self._config = self._create_config_from_dict(asdict(self._config))
        return self._config

    def _update_nested_dict(self, target: Dict[str, Any], updates: Dict[str, Any]):
        """Recursively update nested dictionary"""
        for key, value in updates.items():
            if isinstance(value, dict) and key in target and isinstance(target[key], dict):
                self._update_nested_dict(target[key], value)
            else:
                target[key] = value

# Global configuration instance
config_manager = ConfigManager()

def get_config() -> Config:
    """Get current configuration"""
    return config_manager.get_config() or config_manager.load_config()

def load_config(config_file: Optional[str] = None) -> Config:
    """Load configuration"""
    global config_manager
    if config_file:
        config_manager = ConfigManager(config_file)
    return config_manager.load_config()

def save_config(config: Config, file_path: Optional[str] = None):
    """Save configuration"""
    config_manager.save_config(config, file_path)

# Default configuration for quick setup
DEFAULT_CONFIG = Config(
    environment=Environment.DEVELOPMENT,
    database=DatabaseConfig(),
    redis=RedisConfig(),
    ml=MLConfig(),
    visualization=VisualizationConfig(),
    logging=LoggingConfig(),
    api=APIConfig()
)