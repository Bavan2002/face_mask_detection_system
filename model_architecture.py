"""
Convolutional Neural Network architecture for face mask detection.
Implements efficient CNN with dropout and batch normalization.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2


class MaskDetectionCNN:
    """
    Custom CNN architecture for binary classification (mask vs no mask).
    Designed for 128x128 RGB input images.
    """

    def __init__(self, input_shape=(128, 128, 3), dropout_rate=0.5):
        self.input_shape = input_shape
        self.dropout_rate = dropout_rate

    def build_model(self):
        """Construct the CNN architecture."""
        model = models.Sequential(
            [
                # Input layer
                layers.Input(shape=self.input_shape),
                # First convolutional block
                layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                # Second convolutional block
                layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                # Third convolutional block
                layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.3),
                # Fourth convolutional block
                layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.3),
                # Fully connected layers
                layers.Flatten(),
                layers.Dense(512, activation="relu"),
                layers.BatchNormalization(),
                layers.Dropout(self.dropout_rate),
                layers.Dense(256, activation="relu"),
                layers.Dropout(self.dropout_rate),
                # Output layer for binary classification
                layers.Dense(2, activation="softmax"),
            ]
        )

        return model


class TransferLearningMaskDetector:
    """
    Transfer learning approach using MobileNetV2 as base model.
    More efficient and accurate for deployment scenarios.
    """

    def __init__(self, input_shape=(128, 128, 3), trainable_layers=20):
        self.input_shape = input_shape
        self.trainable_layers = trainable_layers

    def build_model(self):
        """Build transfer learning model with MobileNetV2."""
        # Load pretrained MobileNetV2
        base_model = MobileNetV2(
            input_shape=self.input_shape, include_top=False, weights="imagenet"
        )

        # Freeze early layers
        base_model.trainable = True
        for layer in base_model.layers[: -self.trainable_layers]:
            layer.trainable = False

        # Build complete model
        inputs = keras.Input(shape=self.input_shape)

        # Data augmentation layers
        x = layers.RandomFlip("horizontal")(inputs)
        x = layers.RandomRotation(0.1)(x)
        x = layers.RandomZoom(0.1)(x)

        # Preprocessing for MobileNetV2
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

        # Base model
        x = base_model(x, training=False)

        # Classification head
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(2, activation="softmax")(x)

        model = keras.Model(inputs, outputs)
        return model


def compile_model(model, learning_rate=0.001):
    """
    Compile model with optimizer, loss, and metrics.

    Args:
        model: Keras model instance
        learning_rate: Initial learning rate

    Returns:
        Compiled model
    """
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )

    return model


def get_callbacks(model_save_path="models/best_model.h5"):
    """
    Define training callbacks for better model training.

    Args:
        model_save_path: Path to save best model

    Returns:
        List of callbacks
    """
    callbacks = [
        # Save best model based on validation accuracy
        keras.callbacks.ModelCheckpoint(
            model_save_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        # Reduce learning rate when validation loss plateaus
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1
        ),
        # Early stopping to prevent overfitting
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True, verbose=1
        ),
        # TensorBoard logging
        keras.callbacks.TensorBoard(log_dir="logs", histogram_freq=1),
    ]

    return callbacks
