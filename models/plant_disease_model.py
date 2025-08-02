"""
Plant Disease Classification Model using Transfer Learning
"""

import torch
import torch.nn as nn
from torchvision import models
from config import *

class PlantDiseaseModel:
    """
    Plant Disease Classification Model using ResNet50 with transfer learning
    """
    
    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        """
        Initialize the model
        
        Args:
            num_classes: Number of output classes
            pretrained: Whether to use pretrained weights
        """
        self.device = torch.device(DEVICE)
        self.model = self._build_model(num_classes, pretrained)
        self.model = self.model.to(self.device)
        
    def _build_model(self, num_classes, pretrained):
        """
        Build the ResNet50 model with custom classifier
        
        Args:
            num_classes: Number of output classes
            pretrained: Whether to use pretrained weights
            
        Returns:
            Configured ResNet50 model
        """
        # Load pretrained ResNet50
        if pretrained:
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        else:
            model = models.resnet50(weights=None)
        
        # Freeze early layers for transfer learning
        for param in model.parameters():
            param.requires_grad = False
            
        # Unfreeze the last few layers
        for param in model.layer4.parameters():
            param.requires_grad = True
            
        # Replace the final classifier
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
        
        return model
    
    def get_model(self):
        """
        Get the model
        
        Returns:
            The configured model
        """
        return self.model
    
    def save_model(self, filepath):
        """
        Save the model to disk
        
        Args:
            filepath: Path to save the model
        """
        torch.save(self.model.state_dict(), filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load the model from disk
        
        Args:
            filepath: Path to load the model from
        """
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))
        print(f"Model loaded from {filepath}")
    
    def predict(self, image_tensor):
        """
        Make prediction on a single image
        
        Args:
            image_tensor: Input image tensor
            
        Returns:
            Prediction probabilities and predicted class
        """
        self.model.eval()
        with torch.no_grad():
            image_tensor = image_tensor.unsqueeze(0).to(self.device)
            outputs = self.model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            
        return probabilities[0], predicted_class 