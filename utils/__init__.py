# Utils package for Plant Disease Classification

"""
Plant Disease Classification - Utilities Package

This package contains utility modules for data loading, preprocessing, and evaluation.
"""

# Import commonly used functions for convenience
from .data_loader import (
    extract_dataset,
    filter_classes,
    get_class_distribution,
    create_data_loaders,
    calculate_class_weights,
    get_transforms
)

from .metrics import (
    train_one_epoch,
    evaluate_with_metrics,
    plot_confusion_matrix,
    test_single_sample,
    plot_training_history
)

# Package metadata
__version__ = "1.0.0"
__author__ = "Plant Disease Classification Team"

# Define what gets imported with "from utils import *"
__all__ = [
    # Data loader functions
    'extract_dataset',
    'filter_classes', 
    'get_class_distribution',
    'create_data_loaders',
    'calculate_class_weights',
    'get_transforms',
    
    # Metrics functions
    'train_one_epoch',
    'evaluate_with_metrics',
    'plot_confusion_matrix',
    'test_single_sample',
    'plot_training_history'
] 