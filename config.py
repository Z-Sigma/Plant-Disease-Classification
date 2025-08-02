"""
Configuration file for Plant Disease Classification Project
"""

import os
import torch

# Data Configuration
TARGET_CLASSES = [
    'Pepper__bell___Bacterial_spot',
    'Pepper__bell___healthy',
    'Potato___Early_blight',
    'Potato___healthy',
    'Potato___Late_blight',
    'Tomato_Bacterial_spot',
    'Tomato_healthy',
    'Tomato_Late_blight'
]

# Data paths
DATA_ROOT = "filtered_df_1"
ZIP_FILE_PATH = '/content/archive (2).zip'  # Update this path as needed

# Training Configuration
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 1e-4
TRAIN_SPLIT = 0.8
NUM_WORKERS = 2

# Model Configuration
IMAGE_SIZE = 224
RESIZE_SIZE = 256
NUM_CLASSES = len(TARGET_CLASSES)

# Data Augmentation
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Focal Loss Configuration
FOCAL_LOSS_GAMMA = 2.0

# Device Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model save path
MODEL_SAVE_PATH = "models"
os.makedirs(MODEL_SAVE_PATH, exist_ok=True) 