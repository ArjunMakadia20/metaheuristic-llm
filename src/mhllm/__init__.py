"""mhllm — LLM-guided metaheuristics for combinatorial optimization."""

__version__ = "0.1.0"

from .problems import BinPacking, BinPackingInstance, random_instance
from .solvers import (
    GreedySolver,
    SimulatedAnnealing,
    GeneticAlgorithm,
    LLMMetaheuristic,
)
from .agents import MockBackend, AnthropicBackend, OllamaBackend

__all__ = [
    "BinPacking",
    "BinPackingInstance",
    "random_instance",
    "GreedySolver",
    "SimulatedAnnealing",
    "GeneticAlgorithm",
    "LLMMetaheuristic",
    "MockBackend",
    "AnthropicBackend",
    "OllamaBackend",
]
