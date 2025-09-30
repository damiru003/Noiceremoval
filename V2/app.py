import os
import numpy as np
import tensorflow as tf
import cv2
import matplotlib
matplotlib.use('Agg')  # Set non-interactive backend
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, redirect, url_for, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['OUTPUT_FOLDER'] = 'static/output'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Define custom metrics for loading the model
def psnr(y_true, y_pred):
    return tf.image.psnr(y_true, y_pred, max_val=1.0)

def ssim(y_true, y_pred):
    return tf.image.ssim(y_true, y_pred, max_val=1.0)

# Global variable to store the model
model = None

def load_denoising_model():
    global model
    MODEL_PATH = "final_model.keras"  # Update with the actual path
    try:
        model = load_model(
            MODEL_PATH,
            custom_objects={'psnr': psnr, 'ssim': ssim}
        )
        print("Model loaded successfully.")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def preprocess_image(image_path, img_size=(256, 256)):
    # Load and preprocess the image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image at {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, img_size)
    img_normalized = img_resized.astype(np.float32) / 255.0
    return img_resized, img_normalized

def add_noise(img_normalized, noise_factor=0.2):
    noise = np.random.normal(loc=0.0, scale=noise_factor, size=img_normalized.shape)
    noisy_img = np.clip(img_normalized + noise, 0.0, 1.0)
    return noisy_img

def denoise_image(model, img_normalized):
    # Predict denoised image
    denoised_img = model.predict(np.expand_dims(img_normalized, axis=0))[0]
    # Clip to ensure valid range
    denoised_img = np.clip(denoised_img, 0.0, 1.0)
    # Convert back to uint8
    denoised_img_uint8 = (denoised_img * 255).astype(np.uint8)
    return denoised_img, denoised_img_uint8

def save_image(img, path, is_rgb=True):
    if is_rgb:
        img_to_save = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img_to_save = img
    # Use high-quality JPEG compression
    cv2.imwrite(path, img_to_save, [cv2.IMWRITE_JPEG_QUALITY, 95])
    
def create_comparison(original_img, noisy_img, denoised_img, output_path):
    # Calculate PSNR
    current_psnr = tf.image.psnr(
        tf.convert_to_tensor(original_img.astype(np.float32) / 255.0, dtype=tf.float32),
        tf.convert_to_tensor(denoised_img, dtype=tf.float32),
        max_val=1.0
    ).numpy()
    
    # Create a larger figure for better visibility
    plt.figure(figsize=(18, 6), dpi=150)
    
    plt.subplot(1, 3, 1)
    plt.imshow(noisy_img)
    plt.title('Noisy Image', fontsize=14, fontweight='bold')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(denoised_img)
    plt.title(f'Denoised Image (PSNR: {current_psnr:.2f} dB)', fontsize=14, fontweight='bold')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(original_img)
    plt.title('Original Image', fontsize=14, fontweight='bold')
    plt.axis('off')
    
    # Adjust layout to make sure titles are visible
    plt.tight_layout(pad=3.0)
    
    # Save with high quality
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return current_psnr

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_image():
    global model
    
    if model is None:
        if not load_denoising_model():
            return jsonify({'success': False, 'message': 'Failed to load model'})
    
    if 'image' not in request.files:
        return jsonify({'success': False, 'message': 'No file part'})
    
    file = request.files['image']
    noise_factor = float(request.form.get('noise_factor', 0.2))
    
    if file.filename == '':
        return jsonify({'success': False, 'message': 'No selected file'})
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        try:
            # Process the image
            original_img, img_normalized = preprocess_image(file_path)
            noisy_img = add_noise(img_normalized, noise_factor)
            denoised_img, denoised_img_uint8 = denoise_image(model, noisy_img)
            
            # Save results
            base_filename = os.path.splitext(filename)[0]
            
            # Save noisy image
            noisy_img_uint8 = (noisy_img * 255).astype(np.uint8)
            noisy_path = os.path.join(app.config['OUTPUT_FOLDER'], f'noisy_{base_filename}.jpg')
            save_image(noisy_img_uint8, noisy_path)
            
            # Save denoised image
            denoised_path = os.path.join(app.config['OUTPUT_FOLDER'], f'denoised_{base_filename}.jpg')
            save_image(denoised_img_uint8, denoised_path)
            
            # Create and save comparison
            comparison_path = os.path.join(app.config['OUTPUT_FOLDER'], f'comparison_{base_filename}.jpg')
            psnr_value = create_comparison(original_img, noisy_img, denoised_img, comparison_path)
            
            return jsonify({
                'success': True,
                'original': url_for('uploaded_file', filename=filename),
                'noisy': url_for('output_file', filename=f'noisy_{base_filename}.jpg'),
                'denoised': url_for('output_file', filename=f'denoised_{base_filename}.jpg'),
                'comparison': url_for('output_file', filename=f'comparison_{base_filename}.jpg'),
                'psnr': float(psnr_value)
            })
            
        except Exception as e:
            print(f"Error processing image: {e}")
            return jsonify({'success': False, 'message': f'Error processing image: {str(e)}'})
    
    return jsonify({'success': False, 'message': 'Invalid file type'})

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/output/<filename>')
def output_file(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

if __name__ == '__main__':
    # Load model at startup
    load_denoising_model()
    app.run(debug=True)