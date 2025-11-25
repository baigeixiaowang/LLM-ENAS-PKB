"""
Configuration settings for LLM-Enhanced EA.

Sensitive information (API keys, credentials) should be provided via
environment variables, not hardcoded in this file.
"""

import os
from pathlib import Path

# ============================================================================
# API Configuration
# ============================================================================

# API key should be set via environment variable
# In production, use: os.environ.get('LLM_API_KEY')
LLM_API_KEY = os.environ.get('LLM_API_KEY', None)

# LLM Model configuration
LLM_MODEL = "deepseek-r1-250528"
LLM_REQUEST_TIMEOUT = 300  # seconds

# ============================================================================
# Data Paths
# ============================================================================

# Base data directory
DATA_DIR = Path(__file__).parent / 'data'
NAS_BENCH_101_PATH = os.environ.get('NAS_DATA_PATH', None)

# Output directories
LOG_DIR = Path(__file__).parent / 'logs'
RESULTS_DIR = Path(__file__).parent / 'results'

# ============================================================================
# Evolutionary Algorithm Configuration
# ============================================================================

# Population settings
EA_POPULATION_SIZE = 20
EA_GENERATIONS = 30
EA_MUTATION_RATE = 0.1

# Offspring generation
EA_NUM_OFFSPRING = 100

# Selection strategy
EA_TOURNAMENT_SIZE = 3
EA_ELITE_SIZE = 3

# Sampling
EA_VALIDATION_SET_SIZE = 5000
EA_INITIAL_SAMPLE_SIZE = 20

# ============================================================================
# LLM Predictor Configuration
# ============================================================================

# Regression predictor
LLM_REG_OUTPUT_RANGE = (0.0, 1.0)  # (min, max)
LLM_REG_PRECISION = 6  # decimal places
LLM_REG_TARGET_ONES = 20  # for classification task

# Classification predictor
LLM_CLASSIFY_THRESHOLD = 0.5
LLM_CLASSIFY_TARGET_POSITIVES = 20

# ============================================================================
# Encoding Configuration
# ============================================================================

# Graph encoding
GCN_PROPAGATION_STEPS = 6
GRAPH_ENCODING_DIM = 35  # 7 nodes × 5 features per node

# One-hot encoding
ONE_HOT_DIMENSION = 5

# ============================================================================
# Random Seed
# ============================================================================

RANDOM_SEED = 42

# ============================================================================
# Logging Configuration
# ============================================================================

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# Enable detailed logging
VERBOSE = True

# ============================================================================
# Validation Configuration
# ============================================================================

# Validation set for evaluating predictions
USE_VALIDATION_SET = True
VALIDATION_SET_SIZE = 5000

# Rank correlation metrics
COMPUTE_RANK_CORRELATION = True


# ============================================================================
# Function to Validate Configuration
# ============================================================================

def validate_config():
    """
    Validate critical configuration settings.

    Raises:
        ValueError: If required settings are missing or invalid
    """
    errors = []

    if LLM_API_KEY is None:
        errors.append("LLM_API_KEY not set. Set via environment variable.")

    if NAS_BENCH_101_PATH is None:
        errors.append("NAS_DATA_PATH not set. Set via environment variable.")
    elif not os.path.exists(NAS_BENCH_101_PATH):
        errors.append(f"NAS_BENCH_101_PATH does not exist: {NAS_BENCH_101_PATH}")

    if EA_POPULATION_SIZE <= 0:
        errors.append("EA_POPULATION_SIZE must be positive")

    if EA_GENERATIONS <= 0:
        errors.append("EA_GENERATIONS must be positive")

    if not (0 <= EA_MUTATION_RATE <= 1):
        errors.append("EA_MUTATION_RATE must be in [0, 1]")

    if errors:
        raise ValueError("Configuration errors:\n" + "\n".join(errors))

    print("[INFO] Configuration validation passed")


if __name__ == '__main__':
    validate_config()