# Models package for Plant Disease Classification

"""
Plant Disease Classification - Models Package

This package contains model-related modules including the main model architecture and loss functions.
"""

# Import commonly used classes for convenience
from .plant_disease_model import PlantDiseaseModel
from .focal_loss import FocalLoss

# Package metadata
__version__ = "1.0.0"
__author__ = "Plant Disease Classification Team"

# Define what gets imported with "from models import *"
__all__ = [
    'PlantDiseaseModel',
    'FocalLoss'
] 