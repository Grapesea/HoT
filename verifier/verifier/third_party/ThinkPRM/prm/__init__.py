"""
ThinkPRM: Process Reward Models That Think

This module provides implementations of various Process Reward Models (PRMs)
for evaluating step-by-step reasoning processes.

Available PRM types:
- ThinkPRM: Generative PRMs that can think longer and scale compute
- Generative PRM: Standard generative process reward models
- Discriminative PRM: Traditional discriminative process reward models
"""

# Only ThinkPRM is used by the enclosing verifier module.
from .thinkprm import ThinkPRM

# Make all classes available at package level
__all__ = ['ThinkPRM']
