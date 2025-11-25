"""
LLM-based Regression Predictor for Architecture Performance.

This module provides functionality to predict performance metrics for neural
network architectures using LLM inference through the Ark API.
"""

import json
import os
from typing import List, Tuple
from volcenginesdkarkruntime import Ark


def str_to_float_list(text: str, size: int) -> List[float]:
    """
    Parse LLM output and convert to a list of floats.

    Expected format: {"Value": 0.92123}\n{"Value": 0.92321}

    Args:
        text: Raw LLM output text
        size: Target list size (pads with 0.0 or truncates as needed)

    Returns:
        List of float values with length equal to size
    """
    result = []

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue

        try:
            value = json.loads(line).get('Value', 0.0)
            if isinstance(value, (int, float)):
                value = float(value)
            else:
                value = 0.0
        except (json.JSONDecodeError, ValueError, TypeError):
            value = 0.0

        result.append(value)

    # Adjust list size
    if len(result) < size:
        result.extend([0.0] * (size - len(result)))
    elif len(result) > size:
        result = result[:size]

    return result


def predict(prompt: str, size: int, api_key: str, model: str = "deepseek-r1-250528") -> List[float]:
    """
    Call LLM API to generate predictions.

    Args:
        prompt: Input prompt for the LLM
        size: Expected number of predictions
        api_key: API key for authentication
        model: Model name to use

    Returns:
        List of predicted float values
    """
    client = Ark(api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=False
    )

    raw_content = response.choices[0].message.content
    predictions = str_to_float_list(raw_content, size)

    return predictions


def make_prompt(data: List[Tuple], input_data: List[Tuple]) -> str:
    """
    Construct prompt for architecture performance prediction.

    Args:
        data: Training set with format [(architecture_vector, performance_value), ...]
        input_data: Test set with format [(architecture_vector, None), ...]

    Returns:
        Formatted prompt string for LLM
    """
    # Format training data (Population Knowledge Base)
    pkb_lines = []
    for arch_info, value in data:
        pkb_lines.append(f"<Architecture Information>: {arch_info.tolist()};<Value>: {value};")
    pkb = "\n".join(pkb_lines)

    # Format input data
    input_lines = []
    for arch_info, _ in input_data:
        input_lines.append(f"<Architecture Information>: {arch_info.tolist()};<Value>: ")
    input_section = "\n".join(input_lines)

    prompt = """
    Task:  
    You need to predict the target value (Value) for a given input (Architecture Information) based on Population Knowledge Base. This task involves inferring the behavior of a black-box function and understanding the non-linear relationships between attributes and their corresponding values.  
    - Your goal is to learn the underlying patterns between each (Architecture Information, Value) pair in the Population Knowledge Base.  
    - This task goes beyond simple statistical analysis (e.g., averages, variances); it requires extracting complex interactions between attributes.  
    - Do not attempt to use programming-like methods (such as Python code) to fit functions. Instead, directly reason from the data and infer the approximate Value.

    Steps:  
    1. Analyze the historical data to uncover relationships between Architecture Information and Value.  
    2. Based on these insights, predict the approximate Value for the given Input (Architecture Information).  
    3. Ensure the prediction follows the specified range and format.

    Population Knowledge Base:  
    {PKB}

    Input:  
    {input_data}

    Constraints:  
    1. **Output must be in valid JSON format**, 
    e.g., 
    {{"Value": 0.926452}}
    {{"Value": 0.912342}}
    {{"Value": 0.875612}}
    ……
    {{"Value": 0.942545}}  
    2. **Value range**: 0.00 ≤ Value ≤ 1.00.  
    3. **Precision**: Value should have at most six decimal places.  
    4. Your predicted values for the "Value" field should not contain a large number of identical values, because I need to rely on the relative magnitudes of these values to evaluate the quality of the architectures.    
    5. Do not rely on external code or formulas. Focus solely on identifying and learning patterns from the historical data to generate the prediction.
    6. Do **not** output any explanations, reasoning, additional text, or extra fields — output only the JSON object.

    """.format(PKB=pkb, INPUT_DATA=input_section)


    return prompt


def get_offspring_fit(data: List[Tuple], input_data: List[Tuple], api_key: str) -> List[float]:
    """
    Predict fitness values for offspring architectures.

    Args:
        data: Population Knowledge Base with (architecture, value) pairs
        input_data: Offspring architectures to evaluate
        api_key: API key for LLM service

    Returns:
        List of predicted fitness values
    """
    prompt = make_prompt(data, input_data)
    predictions = predict(prompt, len(input_data), api_key)

    return predictions