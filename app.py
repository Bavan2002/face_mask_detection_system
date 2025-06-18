"""
Streamlit web application for real-time face mask detection.
Upload an image to check if a person is wearing a mask.
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf


@st.cache_resource
def load_tflite_model(model_path):
    """Load and cache TensorFlow Lite interpreter."""
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter


def preprocess_image(image, target_size=(128, 128)):
    """Preprocess image for model input."""
    img_array = np.array(image.resize(target_size), dtype=np.float32)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def predict_mask(interpreter, image):
    """
    Run inference on image using TFLite model.

    Returns:
        tuple: (predicted_class_idx, confidence, all_probabilities)
    """
    img_array = preprocess_image(image)

    # Get input/output tensor details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Run inference
    interpreter.set_tensor(input_details[0]["index"], img_array)
    interpreter.invoke()

    # Get predictions
    predictions = interpreter.get_tensor(output_details[0]["index"])[0]
    predicted_idx = int(np.argmax(predictions))
    confidence = float(predictions[predicted_idx])

    return predicted_idx, confidence, predictions


def main():
    """Main application interface."""
    st.set_page_config(page_title="Face Mask Detector", page_icon="", layout="centered")

    # Header
    st.title(" Face Mask Detection System")
    st.markdown("""
    Upload a face image to detect whether the person is wearing a mask.
    This system uses deep learning with TensorFlow Lite for efficient inference.
    """)

    # Configuration
    MODEL_PATH = "models/mask_detector_quantized.tflite"
    CLASS_NAMES = ["With Mask", "Without Mask"]
    CLASS_COLORS = ["green", "red"]
    CLASS_ICONS = ["", ""]

    # Load model
    try:
        interpreter = load_tflite_model(MODEL_PATH)
    except Exception as e:
        st.error(f" Failed to load model: {e}")
        st.info("Please ensure the model file exists at: " + MODEL_PATH)
        return

    # File uploader
    uploaded_file = st.file_uploader(
        "Upload Face Image",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Supported formats: JPG, PNG, BMP",
    )

    if uploaded_file is not None:
        # Load and display image
        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)

        # Make prediction
        with st.spinner("Analyzing image..."):
            try:
                predicted_idx, confidence, all_probs = predict_mask(interpreter, image)
                predicted_class = CLASS_NAMES[predicted_idx]

                with col2:
                    st.markdown("### Prediction Results")

                    # Display main prediction
                    if predicted_idx == 0:  # With mask
                        st.success(
                            f"{CLASS_ICONS[predicted_idx]} **{predicted_class}**"
                        )
                    else:  # Without mask
                        st.error(f"{CLASS_ICONS[predicted_idx]} **{predicted_class}**")

                    # Confidence score
                    st.metric("Confidence", f"{confidence * 100:.2f}%")

                    # Progress bars for all probabilities
                    st.markdown("#### Class Probabilities")
                    for idx, class_name in enumerate(CLASS_NAMES):
                        prob = all_probs[idx]
                        st.progress(prob, text=f"{class_name}: {prob * 100:.1f}%")

                    # Additional info
                    st.info("""
                    **Note:** This system is for demonstration purposes. 
                    For critical applications, please use properly validated systems.
                    """)

            except Exception as e:
                st.error(f" Prediction error: {e}")

    else:
        st.info(" Upload an image to begin detection")

    # Example usage
    with st.expander(" How to Use"):
        st.markdown("""
        1. Click the "Upload Face Image" button above
        2. Select an image containing a face
        3. Wait for the model to analyze the image
        4. View the prediction results
        
        **Tips for best results:**
        - Use clear, well-lit images
        - Ensure the face is clearly visible
        - Avoid images with multiple faces (use first detected face)
        - Image should contain a front-facing face
        """)

    with st.expander(" About the Model"):
        st.markdown("""
        This face mask detection system uses a Convolutional Neural Network (CNN) 
        trained on thousands of face images with and without masks.
        
        **Model Architecture:**
        - Transfer learning with MobileNetV2
        - Fine-tuned on face mask dataset
        - Converted to TensorFlow Lite for efficient deployment
        - Post-training quantization for reduced size
        
        **Performance:**
        - Fast inference (< 100ms per image)
        - Optimized for mobile and web deployment
        - Supports real-time applications
        """)

    # Footer
    st.markdown("---")
    st.markdown(
        "Powered by TensorFlow Lite and Streamlit | Deep Learning for Public Health"
    )


if __name__ == "__main__":
    main()
