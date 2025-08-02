"""
Main training script for Plant Disease Classification
"""

import os
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR

from config import *
from utils.data_loader import (
    extract_dataset, 
    filter_classes, 
    get_class_distribution, 
    create_data_loaders, 
    calculate_class_weights
)
from models.plant_disease_model import PlantDiseaseModel
from models.focal_loss import FocalLoss
from utils.metrics import (
    train_one_epoch, 
    evaluate_with_metrics, 
    test_single_sample,
    plot_training_history
)

def main():
    """
    Main training function
    """
    print("🚀 Starting Plant Disease Classification Training")
    
    # Step 1: Data Preparation
    print("\n📁 Step 1: Data Preparation")
    
    # Extract dataset (uncomment if you have the zip file)
    # extract_folder = extract_dataset(ZIP_FILE_PATH)
    # filter_classes(extract_folder, TARGET_CLASSES, DATA_ROOT)
    
    # Get class distribution
    class_counts, class_names = get_class_distribution(DATA_ROOT)
    
    # Create data loaders
    print("\n📊 Creating data loaders...")
    train_loader, val_loader, full_dataset = create_data_loaders(DATA_ROOT)
    
    # Calculate class weights for handling imbalance
    print("\n⚖️ Calculating class weights...")
    class_weights = calculate_class_weights(train_loader.dataset)
    
    # Step 2: Model Setup
    print("\n🤖 Step 2: Model Setup")
    
    # Initialize model
    model_wrapper = PlantDiseaseModel(num_classes=NUM_CLASSES, pretrained=True)
    model = model_wrapper.get_model()
    
    # Initialize loss function, optimizer, and scheduler
    criterion = FocalLoss(alpha=class_weights, gamma=FOCAL_LOSS_GAMMA)
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = StepLR(optimizer, step_size=3, gamma=0.1)
    
    print(f"✅ Model initialized on {DEVICE}")
    print(f"📈 Number of parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Step 3: Training Loop
    print(f"\n🎯 Step 3: Training for {NUM_EPOCHS} epochs")
    
    # Lists to store training history
    train_losses = []
    train_accuracies = []
    val_accuracies = []
    val_recalls = []
    
    for epoch in range(NUM_EPOCHS):
        print(f"\n🔁 Epoch {epoch + 1}/{NUM_EPOCHS}")
        
        # Training
        train_loss, train_acc, train_recall = train_one_epoch(
            model, train_loader, optimizer, criterion, torch.device(DEVICE)
        )
        print(f"✅ Train Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}, Recall: {train_recall:.4f}")
        
        # Validation
        val_acc, val_recall = evaluate_with_metrics(
            model, val_loader, class_names, torch.device(DEVICE)
        )
        print(f"🧪 Val Accuracy: {val_acc:.4f}, Recall: {val_recall:.4f}")
        
        # Store metrics
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)
        val_recalls.append(val_recall)
        
        # Step scheduler
        scheduler.step()
        
        # Save best model (you can implement early stopping here)
        if epoch == NUM_EPOCHS - 1:  # Save final model
            model_path = os.path.join(MODEL_SAVE_PATH, "plant_disease_model_final.pth")
            model_wrapper.save_model(model_path)
    
    # Step 4: Training Analysis
    print("\n📊 Step 4: Training Analysis")
    
    # Plot training history
    plot_training_history(train_losses, train_accuracies, val_accuracies, val_recalls)
    
    # Test on a single sample
    print("\n🧪 Testing on a random sample...")
    test_single_sample(model, val_loader.dataset, class_names, torch.device(DEVICE))
    
    print("\n🎉 Training completed successfully!")
    print(f"📁 Model saved to: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main() 