# Plant Disease Classification

A deep learning project for classifying plant diseases using transfer learning with ResNet50 and Focal Loss to handle class imbalance.

## 🌱 Overview

This project implements a plant disease classification system that can identify diseases in pepper, potato, and tomato plants. The system uses transfer learning with a pre-trained ResNet50 model and incorporates Focal Loss to address class imbalance issues in the dataset.

### Supported Classes

- **Pepper Bell**: Bacterial spot, Healthy
- **Potato**: Early blight, Late blight, Healthy  
- **Tomato**: Bacterial spot, Late blight, Healthy

### Dataset:  https://www.kaggle.com/datasets/arjuntejaswi/plant-village

## 🏗️ Project Structure

```
Plant_Disease/
├── config.py                 # Configuration and hyperparameters
├── train.py                  # Main training script
├── predict.py                # Prediction script
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── models/                   # Model-related modules
│   ├── __init__.py
│   ├── plant_disease_model.py    # ResNet50 model wrapper
│   └── focal_loss.py             # Focal Loss implementation
├── utils/                    # Utility modules
│   ├── __init__.py
│   ├── data_loader.py            # Data loading and preprocessing
│   └── metrics.py                # Evaluation metrics and visualization
└── models/                   # Saved model directory (created during training)
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd Plant_Disease

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation

1. Download the PlantVillage dataset or use your own dataset
2. Update the `ZIP_FILE_PATH` in `config.py` with your dataset path
3. Uncomment the data extraction lines in `train.py` if needed

### 3. Training

```bash
python train.py
```

The training script will:
- Load and preprocess the dataset
- Create training and validation splits
- Initialize the ResNet50 model with transfer learning
- Train using Focal Loss to handle class imbalance
- Save the trained model
- Generate training plots and evaluation metrics

### 4. Prediction

```bash
# Command line prediction
python predict.py --image path/to/your/image.jpg

# Interactive mode
python predict.py
```

## 📊 Model Architecture

### Transfer Learning with ResNet50
- **Base Model**: Pre-trained ResNet50 on ImageNet
- **Customization**: Replaced final classifier layer for 8-class classification
- **Fine-tuning**: Frozen early layers, fine-tuned later layers

### Focal Loss
- **Purpose**: Addresses class imbalance in the dataset
- **Parameters**: 
  - `gamma = 2.0` (focusing parameter)
  - `alpha = class_weights` (class-specific weights)

### Data Augmentation
- Random resized crop (224x224)
- Random horizontal and vertical flips
- Color jittering
- Random rotation (±15 degrees)
- Normalization with ImageNet statistics

## ⚙️ Configuration

Key parameters can be modified in `config.py`:

```python
# Training Configuration
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 1e-4
TRAIN_SPLIT = 0.8

# Model Configuration
IMAGE_SIZE = 224
NUM_CLASSES = 8

# Focal Loss Configuration
FOCAL_LOSS_GAMMA = 2.0
```

## 📈 Performance

The model achieves:
- **Accuracy**: ~98.5%
- **Macro Recall**: ~98.2%
- **Training Time**: ~10 epochs (adjustable)

## 🛠️ Usage Examples

### Training with Custom Parameters

```python
from config import *
from train import main

# Modify config parameters
NUM_EPOCHS = 20
LEARNING_RATE = 5e-5

# Run training
main()
```

### Making Predictions

```python
from predict import predict_image, load_and_preprocess_image
from models.plant_disease_model import PlantDiseaseModel

# Load model
model_wrapper = PlantDiseaseModel()
model_wrapper.load_model("models/plant_disease_model_final.pth")
model = model_wrapper.get_model()

# Load and predict
image_tensor, _ = load_and_preprocess_image("path/to/image.jpg")
pred_class, confidence, probs = predict_image(model, image_tensor, TARGET_CLASSES)
```

## 🔧 Customization

### Adding New Classes

1. Update `TARGET_CLASSES` in `config.py`
2. Update `NUM_CLASSES` in `config.py`
3. Ensure your dataset follows the same directory structure

### Using Different Models

Modify `models/plant_disease_model.py` to use different architectures:

```python
# Example: Using ResNet18
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
```

### Custom Loss Functions

Replace Focal Loss in `train.py`:

```python
# Example: Using Cross Entropy Loss
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

## 📝 Requirements

- Python 3.7+
- PyTorch 1.9+
- torchvision 0.10+
- scikit-learn 1.0+
- matplotlib 3.5+
- seaborn 0.11+
- numpy 1.21+
- tqdm 4.62+
- Pillow 8.3+

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**Note**: This project is for educational and research purposes. For production use, additional validation and testing is recommended. 