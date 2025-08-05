from flask import Flask, render_template, request
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import io
import base64
from PIL import Image

app = Flask(__name__)

# Load the model
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'pneumonia_model_best.h5'))
model = load_model(MODEL_PATH)

# Set image parameters
IMG_WIDTH, IMG_HEIGHT = 224, 224

def preprocess_image(image):
    # If image is a file
    if isinstance(image, str):
        img = load_img(image, target_size=(IMG_WIDTH, IMG_HEIGHT))
    else:
        # If image is uploaded file
        img = Image.open(image)
        img = img.resize((IMG_WIDTH, IMG_HEIGHT))
    
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    return img_array, img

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

def get_prediction_and_explanation(img_file):
    # Preprocess the image
    img_array, original_img = preprocess_image(img_file)
    
    # Make prediction
    prediction = model.predict(img_array)
    prediction_class = "Pneumonia" if prediction[0][0] > 0.5 else "Normal"
    confidence = float(prediction[0][0] if prediction[0][0] > 0.5 else 1 - prediction[0][0])
    confidence = round(confidence * 100, 2)
    
    # Generate heatmap
    heatmap = make_gradcam_heatmap(img_array, model)
    
    # Convert images to base64 for HTML display
    original_img_bytes = io.BytesIO()
    original_img.save(original_img_bytes, format='PNG')
    original_img_b64 = base64.b64encode(original_img_bytes.getvalue()).decode('utf-8')
    
    # Generate and encode heatmap if available
    if heatmap is not None:
        # Convert heatmap to image and overlay on original
        plt.figure(figsize=(10, 10))
        plt.imshow(heatmap, cmap='jet')
        plt.axis('off')
        heatmap_img_bytes = io.BytesIO()
        plt.savefig(heatmap_img_bytes, format='PNG', bbox_inches='tight', pad_inches=0)
        plt.close()
        overlay_img_b64 = base64.b64encode(heatmap_img_bytes.getvalue()).decode('utf-8')
    else:
        overlay_img_b64 = None
    
    return {
        'class': prediction_class,
        'confidence': confidence,
        'original_image': original_img_b64,
        'heatmap_image': overlay_img_b64
    }

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    
    if request.method == 'POST':
        if 'file' in request.files:
            file = request.files['file']
            if file.filename != '':
                result = get_prediction_and_explanation(file)
    
    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True) 