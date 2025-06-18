#!/usr/bin/env python3
"""
Quick verification script to test all modules work correctly.
This script verifies all imports and basic functionality.
"""

import sys


def test_imports():
    """Test that all modules can be imported."""
    print("=" * 60)
    print("TESTING MODULE IMPORTS")
    print("=" * 60)

    tests = [
        ("Data Utils", "data_utils"),
        ("Model Architecture", "model_architecture"),
        ("Training Script", "train"),
        ("TFLite Converter", "convert_to_tflite"),
        ("Streamlit App", "app"),
    ]

    for name, module in tests:
        try:
            __import__(module)
            print(f"✓ {name:.<40} OK")
        except Exception as e:
            print(f"✗ {name:.<40} FAILED: {e}")
            return False

    return True


def test_model_building():
    """Test building a model."""
    print("\n" + "=" * 60)
    print("TESTING MODEL BUILDING")
    print("=" * 60)

    try:
        from model_architecture import (
            MaskDetectionCNN,
            TransferLearningMaskDetector,
            compile_model,
        )

        # Test custom CNN
        print("Building Custom CNN...")
        cnn_builder = MaskDetectionCNN(input_shape=(128, 128, 3))
        cnn_model = cnn_builder.build_model()
        cnn_model = compile_model(cnn_model)
        print(f"✓ Custom CNN built: {cnn_model.count_params():,} parameters")

        # Test transfer learning model
        print("Building Transfer Learning Model...")
        tl_builder = TransferLearningMaskDetector(input_shape=(128, 128, 3))
        tl_model = tl_builder.build_model()
        tl_model = compile_model(tl_model)
        print(
            f"✓ Transfer Learning Model built: {tl_model.count_params():,} parameters"
        )

        return True
    except Exception as e:
        print(f"✗ Model building failed: {e}")
        return False


def test_data_preprocessing():
    """Test data preprocessing utilities."""
    print("\n" + "=" * 60)
    print("TESTING DATA PREPROCESSING")
    print("=" * 60)

    try:
        from data_utils import DataPreprocessor
        import numpy as np

        preprocessor = DataPreprocessor(target_size=(128, 128))
        print(
            f"✓ DataPreprocessor created with target size: {preprocessor.target_size}"
        )

        return True
    except Exception as e:
        print(f"✗ Data preprocessing test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("\n" + "🧪 FACE MASK DETECTION SYSTEM - VERIFICATION TEST")
    print("=" * 60)

    all_passed = True

    # Test imports
    if not test_imports():
        all_passed = False

    # Test model building
    if not test_model_building():
        all_passed = False

    # Test data preprocessing
    if not test_data_preprocessing():
        all_passed = False

    # Final summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    if all_passed:
        print("✓ ALL TESTS PASSED!")
        print("\nYour environment is set up correctly.")
        print("\nNext steps:")
        print(
            "1. Download dataset from: https://www.kaggle.com/datasets/omkargurav/face-mask-dataset"
        )
        print("2. Extract to: data/face_mask_dataset/")
        print(
            "3. Run training: uv run python train.py --dataset data/face_mask_dataset"
        )
        print("4. Convert model: uv run python convert_to_tflite.py")
        print("5. Launch app: uv run streamlit run app.py")
        return 0
    else:
        print("✗ SOME TESTS FAILED")
        print("Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
