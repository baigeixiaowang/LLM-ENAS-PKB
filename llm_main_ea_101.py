"""
LLM-Enhanced Evolutionary Algorithm for NAS-Bench-101.

This module implements an evolutionary algorithm that leverages LLM predictions
to guide the search for optimal neural network architectures on NAS-Bench-101.
"""

import argparse
import copy
import datetime
import os
import random
import sys
import time
from typing import List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kendalltau

from data_load import load_101, sampling_index, sampling_data_by_index
from encode.encoding import DiGraph_NASBench101, one_hot_NASBench101, setup_seed
from evoution.crossover import get_index_by_hash, generating_offspring
from LLM_test_api import get_offspring_fit
from LLM_test_api_classify import get_offspring_class


class Logger:
    """Redirect stdout to both console and log file."""

    def __init__(self, filename: str = "Default.log"):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message: str):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass

    def close(self):
        self.log.close()
        sys.stdout = self.terminal


class EAConfig:
    """Configuration for evolutionary algorithm."""

    def __init__(self, population_size: int = 20, generations: int = 30,
                 mutation_rate: float = 0.1, num_offspring: int = 100,
                 tournament_size: int = 3, elite_size: int = 3):
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.num_offspring = num_offspring
        self.tournament_size = tournament_size
        self.elite_size = elite_size
        self.validation_size = 5000
        self.initial_sample_size = population_size


def calculate_fitness(individual) -> float:
    """Calculate fitness as average validation accuracy."""
    return (individual[1][108][0]['final_validation_accuracy'] +
            individual[1][108][1]['final_validation_accuracy'] +
            individual[1][108][2]['final_validation_accuracy']) / 3


def get_current_best(data_sampled: List) -> Tuple[int, float]:
    """Get index and fitness of best architecture."""
    fitness_scores = [calculate_fitness(x) for x in data_sampled]
    best_idx = np.argmax(fitness_scores)
    return best_idx, fitness_scores[best_idx]


def get_top_candidates(data: List, count: int = 50) -> List:
    """Get top architectures by fitness score."""
    fitness_scores = [calculate_fitness(x) for x in data]
    sorted_indices = np.argsort(fitness_scores)[::-1]
    return [data[i] for i in sorted_indices[:count]]


def select_by_fitness(data: List, predictions: List[float]) -> List:
    """Select architectures sorted by predicted fitness (highest first)."""
    sorted_pairs = sorted(zip(data, predictions), key=lambda x: x[1], reverse=True)
    return [pair[0] for pair in sorted_pairs]


def select_by_class(data: List, predictions: List[int]) -> List:
    """Select architectures classified as high-performance (label=1)."""
    return [item for item, label in zip(data, predictions) if label == 1]


def tournament_selection(population: List, fitness_scores: List,
                         tournament_size: int, num_select: int) -> List:
    """Select individuals using tournament selection."""
    selected = []
    pop_with_fitness = list(zip(population, fitness_scores))

    for _ in range(num_select):
        tournament = random.sample(pop_with_fitness,
                                   min(tournament_size, len(pop_with_fitness)))
        winner = max(tournament, key=lambda x: x[1])
        selected.append(winner[0])

    return selected


def create_new_population(father_pop: List, offspring: List,
                          pop_size: int, elite_size: int = 3) -> List:
    """Create new population using elitism and tournament selection."""
    combined = father_pop + offspring
    fitness_scores = [calculate_fitness(x) for x in combined]

    # Sort by fitness
    sorted_pop = sorted(zip(combined, fitness_scores),
                        key=lambda x: x[1], reverse=True)

    # Keep elite
    new_pop = [sorted_pop[i][0] for i in range(min(elite_size, len(sorted_pop)))]

    # Fill remaining with tournament selection
    remaining_slots = pop_size - len(new_pop)
    if remaining_slots > 0:
        fitness_list = [x[1] for x in sorted_pop]
        selected = tournament_selection([x[0] for x in sorted_pop], fitness_list,
                                        min(3, len(sorted_pop)), remaining_slots)
        new_pop.extend(selected)

    return new_pop[:pop_size]


def plot_rank_correlation(y_true: np.ndarray, y_pred: np.ndarray,
                          generation: int, output_path: str):
    """Plot rank correlation between true and predicted values."""
    true_ranks = np.argsort(np.argsort(y_true))
    pred_ranks = np.argsort(np.argsort(y_pred))

    ktau, _ = kendalltau(pred_ranks, true_ranks)

    plt.figure(figsize=(6, 6))
    plt.plot([0, len(y_pred)], [0, len(y_pred)], 'b-', linewidth=1)
    plt.scatter(pred_ranks, true_ranks, c='#FF4400', s=2)
    plt.xlabel("Predicted Ranking")
    plt.ylabel("True Ranking")
    plt.title(f"Generation {generation} - Kendall Tau: {ktau:.4f}")
    plt.xlim(0, len(y_pred))
    plt.ylim(0, len(y_pred))

    timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    plt.savefig(f"{output_path}ranking_gen{generation}_{timestamp}.png", dpi=400)
    plt.close()


def save_generation_stats(output_path: str, generation: int, stats: dict):
    """Save generation statistics to CSV."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    df = pd.DataFrame([stats])
    mode = 'a' if os.path.exists(output_path) else 'w'
    header = mode == 'w'
    df.to_csv(output_path, mode=mode, header=header, index=False,
              encoding="utf-8-sig")


def mkdir(path: str):
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def main():
    """Main evolutionary algorithm loop."""
    parser = argparse.ArgumentParser(
        description='LLM-Enhanced EA for Neural Architecture Search'
    )
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--api-key', type=str, required=True,
                        help='API key for LLM service')
    parser.add_argument('--data-path', type=str, required=True,
                        help='Path to NAS-Bench-101 data')

    args = parser.parse_args()

    setup_seed(args.seed)

    # Setup paths and logging
    current_path = os.getcwd()
    log_dir = f'{current_path}/logs/seed_{args.seed}/'
    csv_path = f'{current_path}/results/all_generations_stats.csv'
    mkdir(log_dir)

    timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S_%f')
    log_file = f'{log_dir}ea_search_{timestamp}.log'
    sys.stdout = Logger(log_file)

    print(f"Random seed: {args.seed}")
    print(f"Log directory: {log_dir}")

    start_time = time.time()

    # Configuration
    config = EAConfig()

    # Load data
    all_data = load_101(args.data_path)
    all_hash = [x[2]['hash_key'] for x in all_data]

    # Initialize population
    index_unsampled = list(range(len(all_data)))
    index_val_set, index_unsampled = sampling_index(index_unsampled,
                                                    config.validation_size)
    index_sampled, index_unsampled = sampling_index(index_unsampled,
                                                    config.initial_sample_size)

    data_sampled = sampling_data_by_index(all_data, index_sampled)
    data_val = sampling_data_by_index(all_data, index_val_set)

    current_pop = copy.deepcopy(data_sampled)
    history_individuals = []
    history_offspring = []
    history_best = []

    # Evolutionary loop
    for generation in range(config.generations):
        print(f"\n{'=' * 50}")
        print(f"Generation {generation + 1}/{config.generations}")
        print(f"{'=' * 50}")

        # Track best
        best_idx, best_fitness = get_current_best(data_sampled)
        history_best.append(data_sampled[best_idx])
        print(f"Best validation accuracy: {best_fitness:.6f}")

        # Generate offspring
        parent_pool = (get_top_candidates(data_sampled, 50)
                       if len(data_sampled) >= 50 else data_sampled)

        offspring_arcs, offspring_hashes = generating_offspring(
            parent_pool, number=config.num_offspring
        )
        offspring_indices = get_index_by_hash(offspring_hashes, all_hash)
        data_individuals = sampling_data_by_index(all_data, offspring_indices)

        history_individuals.append(data_individuals)

        # Use LLM for evaluation
        # Note: Replace with actual encoding extraction for your use case
        # This is a placeholder for the actual encoding logic
        offsprings_encodings = []  # Should be populated with actual encodings

        predictions = get_offspring_fit(data_sampled, offsprings_encodings,
                                        args.api_key)

        selected_offspring = select_by_fitness(data_individuals, predictions)
        history_offspring.append(selected_offspring)

        # Update population
        data_sampled = copy.deepcopy(data_sampled + selected_offspring)
        current_pop = create_new_population(current_pop, selected_offspring,
                                            config.population_size,
                                            config.elite_size)

        # Log statistics
        gen_stats = {
            'generation': generation,
            'best_fitness': best_fitness,
            'num_individuals': len(data_individuals),
            'num_selected': len(selected_offspring),
        }
        save_generation_stats(csv_path, generation, gen_stats)

    # Save final data
    end_time = time.time()
    np.save(f'{log_dir}final_population_seed_{args.seed}.npy', data_sampled)

    print(f"\n{'=' * 50}")
    print(f"Total time: {end_time - start_time:.2f} seconds")
    print(f"Results saved to: {log_dir}")
    print(f"{'=' * 50}")

    sys.stdout.close()


if __name__ == '__main__':
    main()