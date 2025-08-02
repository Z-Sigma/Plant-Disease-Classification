"""
Example usage script demonstrating the modular Plant Disease Classification system
"""

import os
from config import *
from utils.data_loader import get_class_distribution, create_data_loaders
from models.plant_disease_model import PlantDiseaseModel
from models.focal_loss import FocalLoss
from utils.metrics import test_single_sample

def example_data_analysis():
    """
    Example: Analyze dataset class distribution
    """
    print("📊 Example 1: Dataset Analysis")
    print("=" * 50)
    
    if os.path.exists(DATA_ROOT):
        class_counts, class_names = get_class_distribution(DATA_ROOT)
        print(f"Found {len(class_names)} classes in the dataset")
    else:
        print(f"Dataset not found at {DATA_ROOT}")
        print("Please ensure your dataset is properly set up")

def example_model_initialization():
    """
    Example: Initialize and examine the model
    """
    print("\n🤖 Example 2: Model Initialization")
    print("=" * 50)
    
    # Initialize model
    model_wrapper = PlantDiseaseModel(num_classes=NUM_CLASSES, pretrained=True)
    model = model_wrapper.get_model()
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model device: {next(model.parameters()).device}")
    print(f"Number of classes: {NUM_CLASSES}")

def example_loss_function():
    """
    Example: Initialize Focal Loss
    """
    print("\n⚖️ Example 3: Focal Loss Initialization")
    print("=" * 50)
    
    # Create dummy class weights (in practice, these would be calculated from dataset)
    dummy_weights = torch.ones(NUM_CLASSES).to(DEVICE)
    
    # Initialize Focal Loss
    focal_loss = FocalLoss(alpha=dummy_weights, gamma=FOCAL_LOSS_GAMMA)
    print(f"Focal Loss initialized with gamma={FOCAL_LOSS_GAMMA}")
    print(f"Class weights shape: {dummy_weights.shape}")

def example_data_loading():
    """
    Example: Load and examine data
    """
    print("\n📁 Example 4: Data Loading")
    print("=" * 50)
    
    if os.path.exists(DATA_ROOT):
        try:
            train_loader, val_loader, full_dataset = create_data_loaders(DATA_ROOT)
            
            print(f"Training samples: {len(train_loader.dataset)}")
            print(f"Validation samples: {len(val_loader.dataset)}")
            print(f"Total samples: {len(full_dataset)}")
            print(f"Batch size: {BATCH_SIZE}")
            print(f"Number of classes: {len(full_dataset.classes)}")
            
            # Get a sample batch
            sample_batch = next(iter(train_loader))
            images, labels = sample_batch
            print(f"Sample batch shape: {images.shape}")
            print(f"Sample labels shape: {labels.shape}")
            
        except Exception as e:
            print(f"Error loading data: {e}")
    else:
        print(f"Dataset not found at {DATA_ROOT}")

def example_prediction_pipeline():
    """
    Example: Complete prediction pipeline
    """
    print("\n🔍 Example 5: Prediction Pipeline")
    print("=" * 50)
    
    # Initialize model
    model_wrapper = PlantDiseaseModel(num_classes=NUM_CLASSES, pretrained=False)
    
    # Check if trained model exists
    model_path = os.path.join(MODEL_SAVE_PATH, "plant_disease_model_final.pth")
    if os.path.exists(model_path):
        model_wrapper.load_model(model_path)
        model = model_wrapper.get_model()
        print("✅ Loaded trained model")
        
        # Load some data for testing
        if os.path.exists(DATA_ROOT):
            train_loader, val_loader, full_dataset = create_data_loaders(DATA_ROOT)
            
            # Test on a single sample
            print("Testing on a random validation sample...")
            test_single_sample(model, val_loader.dataset, full_dataset.classes, torch.device(DEVICE))
        else:
            print("Dataset not available for testing")
    else:
        print("❌ No trained model found")
        print("Please run training first: python train.py")

def main():
    """
    Run all examples
    """
    print("🌱 Plant Disease Classification - Example Usage")
    print("=" * 60)
    
    # Run examples
    example_data_analysis()
    example_model_initialization()
    example_loss_function()
    example_data_loading()
    example_prediction_pipeline()
    
    print("\n" + "=" * 60)
    print("✅ All examples completed!")
    print("\nTo run the full training:")
    print("python train.py")
    print("\nTo make predictions:")
    print("python predict.py --image path/to/image.jpg")

if __name__ == "__main__":
    main() 