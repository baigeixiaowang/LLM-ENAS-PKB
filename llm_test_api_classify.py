"""
LLM-based Binary Classifier for Architecture Performance.

This module provides functionality to classify neural network architectures
into high/low performance categories using LLM inference.
"""

import json
from typing import List, Tuple
from volcenginesdkarkruntime import Ark


def str_to_label_list(text: str) -> List[int]:
    """
    Parse LLM output and convert to a list of binary labels.

    Expected format: {"Label": 1}\n{"Label": 0}
    Invalid entries default to 0.

    Args:
        text: Raw LLM output text

    Returns:
        List of binary labels (0 or 1)
    """
    result = []

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue

        try:
            label = json.loads(line).get('Label', 0)
            label = int(label)
        except (json.JSONDecodeError, ValueError, TypeError):
            label = 0

        result.append(label)

    return result


def predict(prompt: str, api_key: str, model: str = "deepseek-r1-250528") -> List[int]:
    """
    Call LLM API to generate classification predictions.

    Args:
        prompt: Input prompt for the LLM
        api_key: API key for authentication
        model: Model name to use

    Returns:
        List of predicted binary labels
    """
    client = Ark(api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=False
    )

    raw_content = response.choices[0].message.content
    predictions = str_to_label_list(raw_content)

    return predictions


def make_prompt(data: List[Tuple], input_data: List[Tuple]) -> str:
    """
    Construct prompt for binary architecture classification.

    Args:
        data: Training set with format [(architecture_vector, binary_label), ...]
        input_data: Test set with format [(architecture_vector, None), ...]

    Returns:
        Formatted prompt string for LLM
    """
    # Format training data (Population Knowledge Base)
    pkb_lines = []
    for arch_info, label in data:
        pkb_lines.append(f"<Architecture Information>: {arch_info.tolist()};<Label>: {label};")
    pkb = "\n".join(pkb_lines)

    # Format input data
    input_lines = []
    for arch_info, _ in input_data:
        input_lines.append(f"<Architecture Information>: {arch_info.tolist()};<Label>: ")
    input_section = "\n".join(input_lines)

    prompt = """
    Task: You need to classify the performance level of a given architecture (Architecture Information) into one of two categories based on the Population Knowledge Base. This task involves inferring the behavior patterns of a black-box function and understanding the non-linear relationships between attributes and the binary performance label.

    - Your goal is to learn the underlying patterns between each (Architecture Information, Label) pair in the Population Knowledge Base.
    - This task goes beyond simple statistics (e.g., frequency counts); it requires identifying complex attribute interactions to determine whether an architecture belongs to the "High Performance" or "Low Performance" class.
    - Do not attempt to use programming-like methods (such as Python code) to train explicit classifiers. Instead, directly reason from the data to infer the most likely class.

    Steps:
    1. Analyze the Population Knowledge Base to uncover relationships between Architecture Information and the binary Label.
    2. Based on these insights, determine the most appropriate class for the given Input (Architecture Information).
    3. Ensure the output strictly follows the classification format and constraints.

    Population Knowledge Base:
    {PKB}

    Input:
    {input_data}

    Constraints:
    1. Output must be in valid JSON format.
       Example outputs:
       {{"Label": 1}}
       {{"Label": 0}}
       ...
       {{"Label": 1}}
    2. Label definition:
       - 1 → Architecture has high performance potential.
       - 0 → Architecture has low performance potential.
    3. Binary classification only: No other label values are allowed.
    4. **The number of labels equal to 1 in the entire prediction output must be exactly equal to 20.**
    5. Output a single JSON object for each input item, containing only the Label field — no additional text, reasoning, or explanations.
    6. Do not output probabilities or intermediate scores — output only the final predicted class.
    7. Do not rely on external code or models; base the classification purely on the patterns observed in the Population Knowledge Base.
    8. **The number of JSON objects in your output must be exactly equal to the number of items in the Input section. No more, no less.**
    9. **Each JSON object must be on its own line.**
    """.format(PKB=pkb, INPUT_DATA=input_section)

    return prompt


def balance_predictions(predictions: List[int], input_size: int, target_ones: int = 20) -> List[int]:
    """
    Adjust predictions to ensure exactly target_ones labels equal 1.

    Args:
        predictions: Initial predictions
        input_size: Size of input data
        target_ones: Desired number of 1s in output

    Returns:
        Balanced prediction list
    """
    # Adjust list size
    if len(predictions) > input_size:
        predictions = predictions[:input_size]
    elif len(predictions) < input_size:
        predictions += [0] * (input_size - len(predictions))

    # Balance 1s and 0s
    current_ones = sum(predictions)

    if current_ones > target_ones:
        count_to_change = current_ones - target_ones
        for i in range(len(predictions) - 1, -1, -1):
            if count_to_change == 0:
                break
            if predictions[i] == 1:
                predictions[i] = 0
                count_to_change -= 1

    elif current_ones < target_ones:
        count_to_change = target_ones - current_ones
        for i in range(len(predictions) - 1, -1, -1):
            if count_to_change == 0:
                break
            if predictions[i] == 0:
                predictions[i] = 1
                count_to_change -= 1

    return predictions


def get_offspring_class(data: List[Tuple], input_data: List[Tuple],
                        api_key: str, target_ones: int = 20) -> List[int]:
    """
    Classify offspring architectures and select high-performance ones.

    Args:
        data: Population Knowledge Base
        input_data: Offspring to classify
        api_key: API key for LLM service
        target_ones: Desired number of high-performance predictions

    Returns:
        List of balanced binary labels
    """
    prompt = make_prompt(data, input_data)
    predictions = predict(prompt, api_key)
    balanced_predictions = balance_predictions(predictions, len(input_data), target_ones)

    return balanced_predictions