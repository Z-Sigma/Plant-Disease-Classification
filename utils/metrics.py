"""
Evaluation metrics and visualization utilities for Plant Disease Classification
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, recall_score
import torch
from tqdm import tqdm

def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    Train the model for one epoch
    
    Args:
        model: The model to train
        loader: Training data loader
        optimizer: Optimizer
        criterion: Loss function
        device: Device to run on
        
    Returns:
        Average loss, accuracy, and recall for the epoch
    """
    model.train()
    running_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []

    for images, labels in tqdm(loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)

        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    acc = correct / total
    recall = recall_score(all_labels, all_preds, average='macro')
    return running_loss / total, acc, recall

def evaluate_with_metrics(model, loader, class_names, device):
    """
    Evaluate the model and generate comprehensive metrics
    
    Args:
        model: The model to evaluate
        loader: Validation data loader
        class_names: List of class names
        device: Device to run on
        
    Returns:
        Accuracy and recall scores
    """
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    # Calculate metrics
    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    recall = recall_score(all_labels, all_preds, average='macro')
    
    # Print classification report
    print("📊 Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

    # Plot confusion matrix
    plot_confusion_matrix(all_labels, all_preds, class_names)

    return acc, recall

def plot_confusion_matrix(true_labels, pred_labels, class_names):
    """
    Plot confusion matrix
    
    Args:
        true_labels: Ground truth labels
        pred_labels: Predicted labels
        class_names: List of class names
    """
    cm = confusion_matrix(true_labels, pred_labels)
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=class_names, yticklabels=class_names)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

def test_single_sample(model, dataset, class_names, device):
    """
    Test the model on a single random sample
    
    Args:
        model: The trained model
        dataset: Dataset to sample from
        class_names: List of class names
        device: Device to run on
    """
    import random
    
    model.eval()

    # Get random sample
    idx = random.randint(0, len(dataset) - 1)
    image, label = dataset[idx]

    # Move image to device
    input_image = image.unsqueeze(0).to(device)

    # Make prediction
    with torch.no_grad():
        output = model(input_image)
        probs = torch.nn.functional.softmax(output, dim=1)
        pred_label = torch.argmax(probs, dim=1).item()

    # Display results
    plt.imshow(image.permute(1, 2, 0))  # Convert from CxHxW to HxWxC
    plt.axis('off')
    plt.title(f"Ground Truth: {class_names[label]}\n"
              f"Prediction: {class_names[pred_label]}\n"
              f"Confidence: {probs[0][pred_label]:.4f}")
    plt.show()

def plot_training_history(train_losses, train_accuracies, val_accuracies, val_recalls):
    """
    Plot training history
    
    Args:
        train_losses: List of training losses
        train_accuracies: List of training accuracies
        val_accuracies: List of validation accuracies
        val_recalls: List of validation recalls
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Training loss
    ax1.plot(train_losses, label='Training Loss')
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # Training accuracy
    ax2.plot(train_accuracies, label='Training Accuracy')
    ax2.set_title('Training Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    
    # Validation accuracy
    ax3.plot(val_accuracies, label='Validation Accuracy')
    ax3.set_title('Validation Accuracy')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Accuracy')
    ax3.legend()
    
    # Validation recall
    ax4.plot(val_recalls, label='Validation Recall')
    ax4.set_title('Validation Recall')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Recall')
    ax4.legend()
    
    plt.tight_layout()
    plt.show() 