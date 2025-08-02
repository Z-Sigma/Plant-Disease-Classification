"""
Data loading and preprocessing utilities for Plant Disease Classification
"""

import os
import shutil
import zipfile
from collections import Counter
import matplotlib.pyplot as plt
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from config import *

def extract_dataset(zip_file_path, extract_folder=None):
    """
    Extract the dataset from zip file
    """
    if extract_folder is None:
        extract_folder = zip_file_path.replace('.zip', '')
    
    with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
        zip_ref.extractall(extract_folder)
    
    print(f"Extracted to: {extract_folder}")
    return extract_folder

def filter_classes(extract_folder, target_classes, filtered_root):
    """
    Filter and copy only the target classes to a new directory
    """
    os.makedirs(filtered_root, exist_ok=True)
    
    # Adjust the inner dataset root if needed
    search_root = os.path.join(extract_folder, "PlantVillage")
    
    for class_name in target_classes:
        src = os.path.join(search_root, class_name)
        dst = os.path.join(filtered_root, class_name)
        if os.path.exists(src):
            shutil.copytree(src, dst)
        else:
            print(f"Warning: {class_name} not found at {src}")

def get_class_distribution(data_root):
    """
    Get and visualize class distribution
    """
    dataset = datasets.ImageFolder(root=data_root)
    
    # Extract class labels
    class_counts = Counter([label for _, label in dataset])
    
    # Map indices to class names
    idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}
    class_names = [idx_to_class[i] for i in class_counts.keys()]
    counts = list(class_counts.values())
    
    # Print counts
    print("Class distribution:")
    for cls, count in zip(class_names, counts):
        print(f"{cls}: {count} images")
    
    # Plot as bar chart
    plt.figure(figsize=(10, 5))
    plt.bar(class_names, counts, color='skyblue')
    plt.xticks(rotation=45, ha='right')
    plt.title("Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of Images")
    plt.tight_layout()
    plt.show()
    
    return class_counts, class_names

def get_transforms():
    """
    Get training and validation transforms
    """
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(RESIZE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    
    return train_transform, val_transform

def create_data_loaders(data_root, batch_size=BATCH_SIZE, train_split=TRAIN_SPLIT, num_workers=NUM_WORKERS):
    """
    Create training and validation data loaders
    """
    train_transform, val_transform = get_transforms()
    
    # Load full dataset with training transform
    full_dataset = datasets.ImageFolder(data_root, transform=train_transform)
    
    # Split dataset
    train_size = int(train_split * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Override transform for validation dataset
    val_dataset.dataset.transform = val_transform
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers
    )
    
    return train_loader, val_loader, full_dataset

def calculate_class_weights(train_dataset):
    """
    Calculate class weights for handling class imbalance
    """
    train_labels = [label for _, label in train_dataset]
    class_counts = Counter(train_labels)
    
    total_train = sum(class_counts.values())
    class_weights = [total_train / class_counts[i] for i in range(len(class_counts))]
    class_weights = torch.FloatTensor(class_weights).to(DEVICE)
    
    return class_weights 