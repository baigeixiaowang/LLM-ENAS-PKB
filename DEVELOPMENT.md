# Development Guidelines

## Code Standards

### Style Guide

- Follow PEP 8
- Use type hints for all function parameters and returns
- Maximum line length: 88 characters
- Use meaningful variable and function names

### Example

```python
def calculate_fitness(individual: dict) -> float:
    """
    Calculate fitness as average validation accuracy.
    
    Args:
        individual: Architecture data dictionary
    
    Returns:
        Average validation accuracy score
    """
    return (individual[1][108][0]['final_validation_accuracy'] +
            individual[1][108][1]['final_validation_accuracy'] +
            individual[1][108][2]['final_validation_accuracy']) / 3
```

## Documentation

### Docstring Format

Use Google-style docstrings:

```python
def function_name(param1: Type1, param2: Type2) -> ReturnType:
    """
    Brief description of what the function does.
    
    Longer description if needed. Explain the algorithm or special
    considerations.
    
    Args:
        param1: Description of param1
        param2: Description of param2
    
    Returns:
        Description of return value
    
    Raises:
        ValueError: When this error occurs
    """
    pass
```

## Security Best Practices

### Handling Credentials

❌ **DO NOT**
```python
api_key = "abc123def456"  # Hardcoded key
client = Ark(api_key="abc123def456")
```

✅ **DO**
```python
import os

api_key = os.environ.get('LLM_API_KEY')
if not api_key:
    raise ValueError("LLM_API_KEY environment variable not set")
client = Ark(api_key=api_key)
```

### Git Security

```bash
# Add sensitive files to .gitignore
echo "*.key" >> .gitignore
echo "*.pem" >> .gitignore
echo ".env" >> .gitignore
echo "config_local.py" >> .gitignore
```

### Secrets Management

For production, use proper secrets management:

```bash
# Using environment files
export $(cat .env | xargs)
python llm_main_ea_101.py

# Or use cloud secret managers
# aws secretsmanager get-secret-value --secret-id llm-api-key
# gcloud secrets versions access latest --secret="llm-api-key"
```

## Testing

### Unit Tests

```python
import unittest
from llm_test_api import str_to_float_list

class TestPredictors(unittest.TestCase):
    def test_str_to_float_list_valid(self):
        text = '{"Value": 0.5}\n{"Value": 0.7}'
        result = str_to_float_list(text, 2)
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result[0], 0.5)
    
    def test_str_to_float_list_padding(self):
        text = '{"Value": 0.5}'
        result = str_to_float_list(text, 3)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[2], 0.0)
```

### Running Tests

```bash
python -m pytest tests/ -v
python -m unittest discover -s tests -p 'test_*.py'
```

## Performance Optimization

### Profiling

```python
import cProfile
import pstats

profiler = cProfile.Profile()
profiler.enable()

# Your code here
main()

profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(10)
```

### Memory Management

```python
import gc

# For large datasets
gc.collect()  # Force garbage collection

# Monitor memory usage
import tracemalloc
tracemalloc.start()
# ... your code ...
current, peak = tracemalloc.get_traced_memory()
print(f"Current: {current / 10**6}MB; Peak: {peak / 10**6}MB")
```

## Logging

### Setup

```python
import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

handler = logging.FileHandler('app.log')
formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
handler.setFormatter(formatter)
logger.addHandler(handler)

logger.info("Important milestone")
logger.debug("Detailed diagnostic info")
logger.warning("Something unexpected happened")
logger.error("Serious problem")
```

## Version Control

### Commit Messages

Use clear, descriptive commit messages:

```
# Good
feat: add LLM-based fitness prediction for offspring

# Better
feat: implement LLM regression predictor

- Use DeepSeek-R1 for performance value prediction
- Parse JSON output and handle edge cases
- Add constraint enforcement for value range [0, 1]
- Closes #42

# Avoid
- fixed stuff
- update code
- final version
```

### Branch Strategy

```bash
# Feature branch
git checkout -b feat/llm-classifier

# Bug fix branch
git checkout -b fix/regression-parsing-issue

# Release branch
git checkout -b release/v1.0.0

# Hotfix branch
git checkout -b hotfix/api-timeout-issue
```

## Common Issues

### Issue: API Timeout

**Problem**: LLM API requests time out frequently

**Solution**:
```python
# Increase timeout
response = client.chat.completions.create(
    model=model,
    messages=messages,
    stream=False,
    timeout=600  # 10 minutes
)

# Add retry logic
import time
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10)
)
def predict_with_retry(prompt, api_key):
    return predict(prompt, api_key)
```

### Issue: Memory Out of Bounds

**Problem**: Running out of memory with large populations

**Solution**:
```python
# Process in batches
def predict_batch(data_batch, api_key, batch_size=50):
    results = []
    for i in range(0, len(data_batch), batch_size):
        batch = data_batch[i:i+batch_size]
        result = predict(batch, api_key)
        results.extend(result)
        gc.collect()  # Force garbage collection
    return results
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes with proper documentation
4. Add tests for new functionality
5. Ensure code passes linting and tests
6. Submit a pull request with clear description

## Code Review Checklist

- [ ] Code follows PEP 8 style guide
- [ ] Functions have docstrings
- [ ] Type hints are used
- [ ] No hardcoded credentials
- [ ] Tests added/updated
- [ ] No debug print statements left
- [ ] Comments explain complex logic
- [ ] Error handling is appropriate

## Further Reading

- [PEP 8 Style Guide](https://www.python.org/dev/peps/pep-0008/)
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)
- [OWASP: Secrets Management](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html)