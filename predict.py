"""
Prediction script for Plant Disease Classification
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

from config import *
from models.plant_disease_model import PlantDiseaseModel

def load_and_preprocess_image(image_path):
    """
    Load and preprocess an image for prediction
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Preprocessed image tensor
    """
    # Load image
    image = Image.open(image_path).convert('RGB')
    
    # Define transform (same as validation transform)
    transform = transforms.Compose([
        transforms.Resize(RESIZE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    
    # Apply transform
    image_tensor = transform(image)
    
    return image_tensor, image

def predict_image(model, image_tensor, class_names):
    """
    Make prediction on a single image
    
    Args:
        model: Trained model
        image_tensor: Preprocessed image tensor
        class_names: List of class names
        
    Returns:
        Predicted class, confidence, and all probabilities
    """
    model.eval()
    
    with torch.no_grad():
        # Add batch dimension
        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)
        
        # Get predictions
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        
        # Get predicted class and confidence
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()
        
        # Get all probabilities
        all_probs = probabilities[0].cpu().numpy()
    
    return predicted_class, confidence, all_probs

def visualize_prediction(image, predicted_class, confidence, all_probs, class_names, true_class=None):
    """
    Visualize the prediction results
    
    Args:
        image: Original PIL image
        predicted_class: Predicted class index
        confidence: Prediction confidence
        all_probs: All class probabilities
        class_names: List of class names
        true_class: True class (if known)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Display image
    ax1.imshow(image)
    ax1.axis('off')
    
    title = f"Prediction: {class_names[predicted_class]}\nConfidence: {confidence:.4f}"
    if true_class is not None:
        title += f"\nTrue: {class_names[true_class]}"
    
    ax1.set_title(title, fontsize=12)
    
    # Display probability distribution
    y_pos = np.arange(len(class_names))
    ax2.barh(y_pos, all_probs, color='skyblue')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(class_names, fontsize=10)
    ax2.set_xlabel('Probability')
    ax2.set_title('Class Probabilities')
    
    # Highlight predicted class
    ax2.barh(predicted_class, all_probs[predicted_class], color='red', alpha=0.7)
    
    plt.tight_layout()
    plt.show()

def main():
    """
    Main prediction function
    """
    print("🔍 Plant Disease Classification - Prediction")
    
    # Load trained model
    print("📥 Loading trained model...")
    model_wrapper = PlantDiseaseModel(num_classes=NUM_CLASSES, pretrained=False)
    
    # Load model weights (update path as needed)
    model_path = os.path.join(MODEL_SAVE_PATH, "plant_disease_model_final.pth")
    if os.path.exists(model_path):
        model_wrapper.load_model(model_path)
        print("✅ Model loaded successfully!")
    else:
        print("❌ Model file not found. Please train the model first.")
        return
    
    model = model_wrapper.get_model()
    
    # Example usage
    print("\n📸 Example prediction:")
    print("To predict on a new image, use:")
    print("python predict.py --image path/to/your/image.jpg")
    
    # Interactive mode
    while True:
        image_path = input("\nEnter image path (or 'quit' to exit): ").strip()
        
        if image_path.lower() == 'quit':
            break
        
        if not os.path.exists(image_path):
            print("❌ Image file not found!")
            continue
        
        try:
            # Load and preprocess image
            image_tensor, original_image = load_and_preprocess_image(image_path)
            
            # Make prediction
            predicted_class, confidence, all_probs = predict_image(
                model, image_tensor, TARGET_CLASSES
            )
            
            # Display results
            print(f"\n🎯 Prediction: {TARGET_CLASSES[predicted_class]}")
            print(f"📊 Confidence: {confidence:.4f}")
            
            # Visualize
            visualize_prediction(
                original_image, predicted_class, confidence, all_probs, TARGET_CLASSES
            )
            
        except Exception as e:
            print(f"❌ Error processing image: {e}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Plant Disease Classification Prediction")
    parser.add_argument("--image", type=str, help="Path to image file")
    args = parser.parse_args()
    
    if args.image:
        # Command line mode
        print("🔍 Plant Disease Classification - Prediction")
        
        # Load trained model
        model_wrapper = PlantDiseaseModel(num_classes=NUM_CLASSES, pretrained=False)
        model_path = os.path.join(MODEL_SAVE_PATH, "plant_disease_model_final.pth")
        
        if os.path.exists(model_path):
            model_wrapper.load_model(model_path)
            model = model_wrapper.get_model()
            
            # Load and predict
            image_tensor, original_image = load_and_preprocess_image(args.image)
            predicted_class, confidence, all_probs = predict_image(
                model, image_tensor, TARGET_CLASSES
            )
            
            print(f"🎯 Prediction: {TARGET_CLASSES[predicted_class]}")
            print(f"📊 Confidence: {confidence:.4f}")
            
            visualize_prediction(
                original_image, predicted_class, confidence, all_probs, TARGET_CLASSES
            )
        else:
            print("❌ Model file not found. Please train the model first.")
    else:
        # Interactive mode
        main() 