import gradio as gr
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import io
import base64
import os

# Load the model
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'pneumonia_model_best.h5'))
model = load_model(MODEL_PATH)

# Set image parameters
IMG_WIDTH, IMG_HEIGHT = 224, 224

def predict_xray(image):
    # Preprocess the image
    img = Image.fromarray(image).convert('RGB')
    img = img.resize((IMG_WIDTH, IMG_HEIGHT))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    
    # Make prediction
    prediction = model.predict(img_array)
    prob_pneumonia = float(prediction[0][0])
    
    result = {
        "Normal": 1 - prob_pneumonia,
        "Pneumonia": prob_pneumonia
    }
    
    # Generate heatmap
    heatmap = make_gradcam_heatmap(img_array, model)
    
    # Convert original image to bytes
    original_img_bytes = io.BytesIO()
    img.save(original_img_bytes, format='PNG')
    original_img_pil = Image.open(original_img_bytes)
    
    # Convert heatmap to image if available
    if heatmap is not None:
        plt.figure(figsize=(10, 10))
        plt.imshow(heatmap, cmap='jet')
        plt.axis('off')
        heatmap_img_bytes = io.BytesIO()
        plt.savefig(heatmap_img_bytes, format='PNG', bbox_inches='tight', pad_inches=0)
        plt.close()
        heatmap_img_pil = Image.open(heatmap_img_bytes)
    else:
        # Create a placeholder image if heatmap is not available
        heatmap_img_pil = Image.new('RGB', (400, 400), color='gray')
    
    return result, original_img_pil, heatmap_img_pil

def make_gradcam_heatmap(img_array, model, pred_index=None):
    # Find the last convolutional layer
    last_conv_layer = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer.name
            break
    
    if last_conv_layer is None:
        # For models like VGG or ResNet with a base model
        for i, layer in enumerate(model.layers):
            if hasattr(layer, 'layers'):
                for inner_layer in reversed(layer.layers):
                    if isinstance(inner_layer, tf.keras.layers.Conv2D):
                        last_conv_layer = inner_layer.name
                        break
                if last_conv_layer:
                    break
    
    if last_conv_layer is None:
        return None
        
    # Create a model that maps the input image to the activations of the last conv layer
    grad_model = tf.keras.models.Model(
        [model.inputs], 
        [model.get_layer(last_conv_layer).output, model.output]
    )
    
    # Then gradient of the output w.r.t. the output feature map
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    
    # Gradient of the output neuron w.r.t. the output feature map
    grads = tape.gradient(class_channel, last_conv_layer_output)
    
    # Vector where each entry is the mean intensity of the gradient over a channel
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Weight output feature map with gradient importance
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Normalize for visualization
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# Create Gradio interface
demo = gr.Interface(
    fn=predict_xray,
    inputs=gr.Image(),
    outputs=[
        gr.Label(num_top_classes=2),
        gr.Image(type="pil"),
        gr.Image(type="pil")
    ],
    title="Pneumonia Detection from Chest X-Rays",
    description="Upload a chest X-ray image to check for signs of pneumonia. Note: This is a demonstration tool and should not be used for actual medical diagnosis.",
    article="<p>This model was trained on the Chest X-Ray Images (Pneumonia) dataset from Kaggle.</p><p>How to use: Upload an X-ray image and the model will classify it as either Normal or showing signs of Pneumonia.</p>",
    examples=None  # Remove non-existent example paths
)

if __name__ == "__main__":
    demo.launch() 