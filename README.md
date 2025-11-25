# LLM-Enhanced Evolutionary Algorithm for NAS-Bench-101

This project implements an evolutionary algorithm enhanced with LLM predictions for neural architecture search on NAS-Bench-101. **The complete code will be made public once the paper is accepted.**

## Overview

The system uses two main components:

1. **Regression Predictor** (`llm_test_api.py`): Predicts architecture performance metrics
2. **Classifier** (`llm_test_api_classify.py`): Performs binary classification of architectures
3. **Main Algorithm** (`llm_main_ea_101.py`): Orchestrates the evolutionary search

## Installation

```bash
pip install -r requirements.txt
```

### Dependencies

- Python 3.8+
- PyTorch
- NumPy
- Pandas
- Matplotlib
- SciPy
- scikit-learn
- volcenginesdkarkruntime

## Usage

### Basic Configuration

Create a configuration file or set environment variables:

```bash
export NAS_DATA_PATH="/path/to/all_metric_101.npy"
export LLM_API_KEY="your_api_key_here"
```

### Running the Algorithm

```bash
python llm_main_ea_101.py \
    --seed 42 \
    --api-key $LLM_API_KEY \
    --data-path $NAS_DATA_PATH
```

### Arguments

- `--seed`: Random seed for reproducibility (default: 42)
- `--api-key`: API key for LLM service (required)
- `--data-path`: Path to NAS-Bench-101 data (required)

## Module Documentation

### llm_test_api.py

Handles regression prediction for architecture performance metrics.

**Key Functions:**

- `predict(prompt, size, api_key)`: Call LLM for predictions
- `get_offspring_fit(data, input_data, api_key)`: Predict fitness values
- `make_prompt(data, input_data)`: Generate LLM prompt

### llm_test_api_classify.py

Performs binary classification of architectures.

**Key Functions:**

- `predict(prompt, api_key)`: Call LLM for classification
- `get_offspring_class(data, input_data, api_key)`: Classify offspring
- `balance_predictions(predictions, input_size)`: Ensure balanced labels

### llm_main_ea_101.py

Main evolutionary algorithm implementation.

**Key Classes:**

- `EAConfig`: Algorithm configuration
- `Logger`: Output logging utility

**Key Functions:**

- `main()`: Main evolutionary loop
- `tournament_selection()`: Parent selection mechanism
- `create_new_population()`: Population update with elitism

## Output

Results are saved in:

- `logs/seed_{seed}/`: Log files and plots
- `results/`: CSV statistics file

### CSV Format

- generation: Generation number
- best_fitness: Best validation accuracy in generation
- num_individuals: Number of generated offspring
- num_selected: Number of selected offspring

## Configuration Details

### EAConfig Parameters

```python
config = EAConfig(
    population_size=20,      # Population size
    generations=30,           # Number of generations
    mutation_rate=0.1,        # Mutation probability
    num_offspring=100,        # Offspring per generation
    tournament_size=3,        # Tournament selection size
    elite_size=3              # Elite individuals retained
)
```

## Security

**Important:** Do not commit API keys or sensitive credentials to version control.

Use environment variables for sensitive information:

```bash
export LLM_API_KEY="your_key"
python llm_main_ea_101.py --api-key $LLM_API_KEY
```

## Citation

If you use this work, please cite the corresponding paper.

## License

[Your License Here]

## Contact

[Your Contact Information]
