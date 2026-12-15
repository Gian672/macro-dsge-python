"""Small linear rational-expectations toolkit and three business-cycle models."""
from .solver import solve_klein, impulse_response, LinearSolution

__all__ = ["solve_klein", "impulse_response", "LinearSolution"]
