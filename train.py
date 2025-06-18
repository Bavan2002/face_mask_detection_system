"""
Training script for face mask detection model.
Supports both custom CNN and transfer learning approaches.
"""

import os
import argparse
from model_architecture import (
    MaskDetectionCNN,
    TransferLearningMaskDetector,
    compile_model,
    get_callbacks,
)
from data_utils import DataPreprocessor, prepare_tf_dataset


def train_model(
    dataset_path, model_type="transfer", epochs=30, batch_size=32, learning_rate=0.001
):
    """
    Train face mask detection model.

    Args:
        dataset_path: Path to dataset directory
        model_type: 'cnn' or 'transfer' for model architecture
        epochs: Number of training epochs
        batch_size: Training batch size
        learning_rate: Initial learning rate
    """
    # Create directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # Load and prepare data
    print("=" * 60)
    print("Loading and preprocessing dataset...")
    print("=" * 60)

    preprocessor = DataPreprocessor(target_size=(128, 128))
    X_train, X_val, X_test, y_train, y_val, y_test, class_names = (
        preprocessor.load_dataset_from_directory(dataset_path)
    )

    # Create TF datasets
    train_dataset = prepare_tf_dataset(
        X_train, y_train, batch_size=batch_size, shuffle=True, augment=True
    )
    val_dataset = prepare_tf_dataset(
        X_val, y_val, batch_size=batch_size, shuffle=False, augment=False
    )
    test_dataset = prepare_tf_dataset(
        X_test, y_test, batch_size=batch_size, shuffle=False, augment=False
    )

    # Build model
    print("\n" + "=" * 60)
    print(f"Building {model_type} model...")
    print("=" * 60)

    if model_type == "cnn":
        model_builder = MaskDetectionCNN(input_shape=(128, 128, 3))
    else:
        model_builder = TransferLearningMaskDetector(input_shape=(128, 128, 3))

    model = model_builder.build_model()
    model = compile_model(model, learning_rate=learning_rate)

    print(model.summary())

    # Train model
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60 + "\n")

    history = model.fit(
        train_dataset,
        epochs=epochs,
        validation_data=val_dataset,
        callbacks=get_callbacks("models/best_mask_detector.h5"),
        verbose=1,
    )

    # Evaluate on test set
    print("\n" + "=" * 60)
    print("Evaluating on test set...")
    print("=" * 60)

    test_results = model.evaluate(test_dataset, verbose=1)
    print(f"\nTest Results:")
    print(f"Loss: {test_results[0]:.4f}")
    print(f"Accuracy: {test_results[1]:.4f}")
    print(f"Precision: {test_results[2]:.4f}")
    print(f"Recall: {test_results[3]:.4f}")

    # Save final model
    model.save("models/final_mask_detector.h5")
    print(f"\nModel saved to models/final_mask_detector.h5")

    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train face mask detection model")
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/face_mask_dataset",
        help="Path to dataset directory",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="transfer",
        choices=["cnn", "transfer"],
        help="Model architecture type",
    )
    parser.add_argument(
        "--epochs", type=int, default=30, help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Training batch size"
    )
    parser.add_argument("--lr", type=float, default=0.001, help="Initial learning rate")

    args = parser.parse_args()

    train_model(
        dataset_path=args.dataset,
        model_type=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )
