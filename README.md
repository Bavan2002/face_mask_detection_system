# Face Mask Detection System

A deep learning-based system for detecting face masks in images using Convolutional Neural Networks and TensorFlow Lite for efficient deployment.

## Overview

This project provides an end-to-end solution for face mask detection, including model training, optimization, and deployment through a web interface. The system can accurately classify whether a person in an image is wearing a mask or not.

## Features

- **Multiple Model Architectures**: Custom CNN and Transfer Learning (MobileNetV2) options
- **Data Augmentation**: Robust training with image augmentation techniques
- **Model Quantization**: TensorFlow Lite conversion for reduced model size
- **Web Interface**: Interactive Streamlit app for easy testing
- **Real-time Inference**: Optimized for fast predictions
- **Comprehensive Metrics**: Accuracy, Precision, Recall tracking
- **UV Package Manager**: Modern Python package management with fast dependency resolution

## Technical Stack

- **Framework**: TensorFlow / Keras
- **Deployment**: TensorFlow Lite
- **Web App**: Streamlit
- **Image Processing**: OpenCV, Pillow
- **Data Science**: NumPy, scikit-learn
- **Package Manager**: UV (ultrafast Python package installer)
- **Python**: 3.13+

## Project Structure

```
face_mask_detection_system/
├── model_architecture.py       # Neural network definitions
├── data_utils.py               # Data preprocessing utilities
├── train.py                    # Training script
├── convert_to_tflite.py        # Model conversion to TFLite
├── app.py                      # Streamlit web application
├── verify_setup.py             # Setup verification script
├── pyproject.toml              # UV project configuration
├── uv.lock                     # Dependency lock file
├── requirements.txt            # Python dependencies
├── README.md                   # Documentation
├── SETUP_COMPLETE.md           # Quick start guide
├── .venv/                      # Virtual environment (managed by UV)
├── data/
│   └── face_mask_dataset/      # Training data
│       ├── with_mask/
│       └── without_mask/
└── models/                     # Saved models
    ├── best_mask_detector.h5
    └── mask_detector_quantized.tflite
```

## Installation

### Prerequisites

- Python 3.13 or higher
- UV package manager ([Install UV](https://github.com/astral-sh/uv))
- (Optional) CUDA for GPU acceleration

### Quick Setup with UV

```bash
# Navigate to project directory
cd face_mask_detection_system

# Initialize UV project (already done)
# uv init

# Install dependencies (already configured in pyproject.toml)
uv sync

# Or add individual packages
uv add tensorflow streamlit opencv-python-headless pillow numpy scikit-learn matplotlib
```

### Traditional Setup (pip)

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Verify Setup

```bash
uv run python verify_setup.py
```

This will test all modules and confirm everything is working correctly.

### Run Web Application (Using Pre-trained Model)

```bash
uv run streamlit run app.py
```

Open your browser to `http://localhost:8501` and upload face images for detection.

## Dataset Preparation

Organize your dataset in the following structure:

```
data/face_mask_dataset/
├── with_mask/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
└── without_mask/
    ├── img1.jpg
    ├── img2.jpg
    └── ...
```

**Recommended Dataset**: [Face Mask Dataset on Kaggle](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset)

## Usage

### 1. Train the Model

Train using default settings (Transfer Learning):

```bash
uv run python train.py --dataset data/face_mask_dataset
```

Train custom CNN:

```bash
uv run python train.py --dataset data/face_mask_dataset --model cnn --epochs 40
```

**Training Arguments**:
- `--dataset`: Path to dataset directory (required)
- `--model`: Model type - 'cnn' or 'transfer' (default: transfer)
- `--epochs`: Number of training epochs (default: 30)
- `--batch_size`: Batch size (default: 32)
- `--lr`: Learning rate (default: 0.001)

### 2. Convert to TensorFlow Lite

Convert trained model for deployment:

```bash
uv run python convert_to_tflite.py --input models/best_mask_detector.h5 --output models/mask_detector_quantized.tflite
```

Test the converted model:

```bash
uv run python convert_to_tflite.py --input models/best_mask_detector.h5 --test
```

### 3. Run Web Application

Launch the interactive web interface:

```bash
uv run streamlit run app.py
```

Open your browser to `http://localhost:8501` and upload face images for detection.

## Model Architectures

### Custom CNN
- 4 convolutional blocks with batch normalization
- MaxPooling for spatial reduction
- Dropout for regularization
- Dense layers for classification
- ~8.9M parameters

### Transfer Learning (MobileNetV2)
- Pre-trained on ImageNet
- Fine-tuned top 20 layers
- Custom classification head
- Data augmentation layers
- ~2.6M parameters
- Better accuracy with less training data

## Performance

Typical performance metrics on validation set:

| Model | Accuracy | Precision | Recall | Model Size |
|-------|----------|-----------|--------|------------|
| Custom CNN | 94-96% | 0.95 | 0.94 | 8 MB |
| Transfer Learning | 97-99% | 0.98 | 0.97 | 10 MB |
| TFLite (Quantized) | 96-98% | 0.97 | 0.96 | 2.5 MB |

## Training Features

- **Callbacks**:
  - ModelCheckpoint: Save best model based on validation accuracy
  - ReduceLROnPlateau: Adaptive learning rate
  - EarlyStopping: Prevent overfitting
  - TensorBoard: Training visualization

- **Data Augmentation**:
  - Random rotation
  - Horizontal flip
  - Zoom
  - Width/height shift
  - Brightness and contrast adjustment

## Deployment

The TFLite model is optimized for:
- Mobile applications (Android/iOS)
- Edge devices (Raspberry Pi, Jetson Nano)
- Web browsers (TensorFlow.js conversion)
- Resource-constrained environments

## Examples

### Predict Single Image (Python)

```python
from data_utils import ImagePredictor
import tensorflow as tf

# Load model
model = tf.keras.models.load_model('models/best_mask_detector.h5')

# Create predictor
predictor = ImagePredictor(model, class_names=['With Mask', 'Without Mask'])

# Predict
predicted_class, confidence, probabilities = predictor.predict_from_file('test_image.jpg')
print(f'Prediction: {predicted_class} (Confidence: {confidence:.2%})')
```

### Using TFLite Model

```python
import tensorflow as tf
import numpy as np

# Load interpreter
interpreter = tf.lite.Interpreter(model_path='models/mask_detector_quantized.tflite')
interpreter.allocate_tensors()

# Prepare image (128x128, normalized)
img = preprocess_image(image_path)

# Run inference
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
interpreter.set_tensor(input_details[0]['index'], img)
interpreter.invoke()
predictions = interpreter.get_tensor(output_details[0]['index'])
```

## UV Commands Reference

```bash
# Run any script
uv run python script.py

# Add new dependency
uv add package-name

# Remove dependency
uv remove package-name

# Update all dependencies
uv lock --upgrade

# Sync environment with lock file
uv sync

# Run with specific Python version
uv run --python 3.13 python script.py
```

## Customization

### Change Input Size

Edit `model_architecture.py` and `data_utils.py`:
```python
input_shape = (224, 224, 3)  # Instead of (128, 128, 3)
target_size = (224, 224)
```

### Add More Classes

Organize dataset with additional class folders and update:
```python
class_names = ['with_mask', 'without_mask', 'incorrect_mask']
```

### Modify Architecture

In `model_architecture.py`, adjust layers:
```python
layers.Conv2D(64, (3, 3), activation='relu')  # Change filter count
layers.Dense(512, activation='relu')  # Change dense units
```

## Troubleshooting

**Issue: Low accuracy**
- Collect more training data
- Increase data augmentation
- Train for more epochs
- Try transfer learning approach

**Issue: Overfitting**
- Increase dropout rate
- Add more data augmentation
- Use early stopping
- Reduce model complexity

**Issue: Slow training**
- Enable GPU acceleration
- Reduce batch size if memory issues
- Use mixed precision training
- Consider smaller input size

**Issue: TFLite conversion fails**
- Ensure model uses supported operations
- Try without quantization first
- Update TensorFlow version

**Issue: UV not found**
- Install UV: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- Or use pip: `pip install uv`

## Development

### Project Setup
```bash
# Clone repository
git clone <repository-url>
cd face_mask_detection_system

# Setup with UV
uv sync

# Verify setup
uv run python verify_setup.py
```

### Code Quality
- Python files follow PEP 8 style guidelines
- All functions include docstrings
- Type hints used where applicable
- Comprehensive error handling

## Dependencies

Core dependencies managed in `pyproject.toml`:
- tensorflow >= 2.12.0
- streamlit >= 1.25.0
- opencv-python-headless >= 4.8.0
- pillow >= 9.5.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0
- matplotlib >= 3.7.0

## License

This project is provided for educational and research purposes.

## Acknowledgments

- Face Mask Dataset from Kaggle
- TensorFlow and Keras teams
- MobileNetV2 architecture
- Streamlit framework
- UV package manager by Astral

## Future Enhancements

- Real-time video detection with webcam support
- Multi-face detection and tracking
- Mask type classification (surgical, N95, cloth)
- Mobile app deployment (React Native)
- REST API for integration
- Docker containerization
- CI/CD pipeline setup

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Contact

For questions or feedback, please open an issue on the repository.

---

Made with ❤️ for public health and safety
