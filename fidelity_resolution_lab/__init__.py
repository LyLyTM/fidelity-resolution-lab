"""Toy simulation of the Fidelity-Resolution Principle (arXiv:2612.24328)."""

from .core import (adaptive_lambda_mse, advantage_mse, chunk_mse,
                   crossover_rho, gradient_crossover_rho,
                   gradient_error_components, gradient_mse, optimal_lambda,
                   outcome_mse, overfit_critic, rho_from_sigma_e,
                   sigma_e_from_rho)

__all__ = [
    "adaptive_lambda_mse", "advantage_mse", "chunk_mse", "crossover_rho",
    "gradient_crossover_rho", "gradient_error_components", "gradient_mse",
    "optimal_lambda", "outcome_mse", "overfit_critic", "rho_from_sigma_e",
    "sigma_e_from_rho",
]
