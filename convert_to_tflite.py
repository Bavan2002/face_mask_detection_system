"""
Convert trained Keras model to TensorFlow Lite for deployment.
Applies quantization for reduced model size and faster inference.
"""

import tensorflow as tf
import numpy as np
import argparse


def convert_to_tflite(model_path, output_path, quantize=True):
    """
    Convert Keras model to TensorFlow Lite format.

    Args:
        model_path: Path to saved Keras model (.h5)
        output_path: Output path for .tflite model
        quantize: Whether to apply quantization
    """
    print(f"Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)

    # Create TFLite converter
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if quantize:
        print("Applying post-training quantization...")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        # Optionally use float16 quantization for better accuracy
        converter.target_spec.supported_types = [tf.float16]

    # Convert model
    print("Converting to TensorFlow Lite...")
    tflite_model = converter.convert()

    # Save model
    with open(output_path, "wb") as f:
        f.write(tflite_model)

    # Get file sizes
    original_size = tf.io.gfile.stat(model_path).length / (1024 * 1024)
    tflite_size = len(tflite_model) / (1024 * 1024)

    print(f"\nConversion complete!")
    print(f"Original model size: {original_size:.2f} MB")
    print(f"TFLite model size: {tflite_size:.2f} MB")
    print(f"Compression ratio: {original_size / tflite_size:.2f}x")
    print(f"Saved to: {output_path}")


def test_tflite_model(tflite_path, test_image_shape=(1, 128, 128, 3)):
    """
    Test TFLite model with random input to verify it works.

    Args:
        tflite_path: Path to TFLite model
        test_image_shape: Shape of test input
    """
    print(f"\nTesting TFLite model: {tflite_path}")

    # Load TFLite model
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    # Get input/output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print(f"Input shape: {input_details[0]['shape']}")
    print(f"Input dtype: {input_details[0]['dtype']}")
    print(f"Output shape: {output_details[0]['shape']}")

    # Test with random input
    test_input = np.random.random(test_image_shape).astype(np.float32)
    interpreter.set_tensor(input_details[0]["index"], test_input)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]["index"])
    print(f"Test output: {output}")
    print("Model is working correctly!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert model to TensorFlow Lite")
    parser.add_argument(
        "--input",
        type=str,
        default="models/best_mask_detector.h5",
        help="Path to input Keras model",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/mask_detector_quantized.tflite",
        help="Path to output TFLite model",
    )
    parser.add_argument(
        "--no-quantize", action="store_true", help="Disable quantization"
    )
    parser.add_argument("--test", action="store_true", help="Test the converted model")

    args = parser.parse_args()

    convert_to_tflite(
        model_path=args.input, output_path=args.output, quantize=not args.no_quantize
    )

    if args.test:
        test_tflite_model(args.output)
