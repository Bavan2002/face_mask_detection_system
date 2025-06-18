"""
Data preprocessing and augmentation utilities for mask detection.
Handles image loading, augmentation, and dataset preparation.
"""

import os
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split


class DataPreprocessor:
    """Handle image preprocessing and dataset preparation."""

    def __init__(self, target_size=(128, 128)):
        self.target_size = target_size

    def load_and_preprocess_image(self, image_path, normalize=True):
        """
        Load and preprocess a single image.

        Args:
            image_path: Path to image file
            normalize: Whether to normalize pixel values to [0, 1]

        Returns:
            Preprocessed image array
        """
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.target_size)

        if normalize:
            img = img.astype(np.float32) / 255.0

        return img

    def load_dataset_from_directory(self, dataset_path, test_split=0.2, val_split=0.1):
        """
        Load dataset organized in directory structure:
        dataset_path/
            with_mask/
                img1.jpg
                img2.jpg
            without_mask/
                img1.jpg
                img2.jpg

        Args:
            dataset_path: Root directory containing class folders
            test_split: Fraction of data for testing
            val_split: Fraction of training data for validation

        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        images = []
        labels = []

        class_names = sorted(os.listdir(dataset_path))
        class_mapping = {name: idx for idx, name in enumerate(class_names)}

        print(f"Loading dataset from: {dataset_path}")
        print(f"Classes found: {class_names}")

        for class_name in class_names:
            class_path = os.path.join(dataset_path, class_name)

            if not os.path.isdir(class_path):
                continue

            label = class_mapping[class_name]

            for img_file in os.listdir(class_path):
                if not img_file.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue

                img_path = os.path.join(class_path, img_file)

                try:
                    img = self.load_and_preprocess_image(img_path)
                    images.append(img)
                    labels.append(label)
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
                    continue

        images = np.array(images)
        labels = np.array(labels)

        # Convert labels to categorical
        labels = tf.keras.utils.to_categorical(labels, num_classes=len(class_names))

        # Split into train and test
        X_train, X_test, y_train, y_test = train_test_split(
            images, labels, test_size=test_split, random_state=42, stratify=labels
        )

        # Split train into train and validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_split, random_state=42, stratify=y_train
        )

        print(f"\nDataset loaded successfully:")
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Test samples: {len(X_test)}")

        return X_train, X_val, X_test, y_train, y_val, y_test, class_names


def create_data_generators(augment_training=True):
    """
    Create ImageDataGenerator objects for training and validation.

    Args:
        augment_training: Whether to apply augmentation to training data

    Returns:
        Tuple of (train_generator, val_generator)
    """
    if augment_training:
        train_datagen = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            shear_range=0.15,
            fill_mode="nearest",
        )
    else:
        train_datagen = ImageDataGenerator()

    # No augmentation for validation
    val_datagen = ImageDataGenerator()

    return train_datagen, val_datagen


def prepare_tf_dataset(X, y, batch_size=32, shuffle=True, augment=False):
    """
    Create TensorFlow dataset with optional augmentation.

    Args:
        X: Input images
        y: Labels
        batch_size: Batch size
        shuffle: Whether to shuffle dataset
        augment: Whether to apply data augmentation

    Returns:
        tf.data.Dataset object
    """
    dataset = tf.data.Dataset.from_tensor_slices((X, y))

    if shuffle:
        dataset = dataset.shuffle(buffer_size=1000)

    if augment:
        augmentation = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.15),
                tf.keras.layers.RandomZoom(0.1),
                tf.keras.layers.RandomContrast(0.1),
            ]
        )

        dataset = dataset.map(
            lambda x, y: (augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


class ImagePredictor:
    """Handle single image prediction with preprocessing."""

    def __init__(self, model, target_size=(128, 128), class_names=None):
        self.model = model
        self.target_size = target_size
        self.class_names = class_names or ["with_mask", "without_mask"]

    def predict_from_file(self, image_path):
        """
        Predict class for image file.

        Args:
            image_path: Path to image file

        Returns:
            Tuple of (predicted_class, confidence, all_probabilities)
        """
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.predict_from_array(img)

    def predict_from_array(self, image_array):
        """
        Predict class for image array.

        Args:
            image_array: NumPy array of image

        Returns:
            Tuple of (predicted_class, confidence, all_probabilities)
        """
        # Preprocess
        img = cv2.resize(image_array, self.target_size)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)

        # Predict
        predictions = self.model.predict(img, verbose=0)[0]
        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx]

        predicted_class = self.class_names[predicted_idx]

        return predicted_class, confidence, predictions
