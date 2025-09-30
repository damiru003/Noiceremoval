import os
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog
from tensorflow.keras.models import load_model

# Define custom metrics for loading the model
def psnr(y_true, y_pred):
    return tf.image.psnr(y_true, y_pred, max_val=1.0)

def ssim(y_true, y_pred):
    return tf.image.ssim(y_true, y_pred, max_val=1.0)

# Function to preprocess the input image
def preprocess_image(image_path, img_size=(256, 256)):
    # Load and preprocess the image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image at {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, img_size)
    img_normalized = img_resized.astype(np.float32) / 255.0
    return img_resized, img_normalized

# Function to denoise the image using the model
def denoise_image(model, img_normalized):
    # Predict denoised image
    denoised_img = model.predict(np.expand_dims(img_normalized, axis=0))[0]
    # Clip to ensure valid range
    denoised_img = np.clip(denoised_img, 0.0, 1.0)
    # Convert back to uint8
    denoised_img_uint8 = (denoised_img * 255).astype(np.uint8)
    return denoised_img, denoised_img_uint8

# Function to visualize and save results
def visualize_and_save(original_img, noisy_img, denoised_img, output_dir, filename):
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate PSNR between original and denoised (optional, for reference)
    current_psnr = tf.image.psnr(
        tf.convert_to_tensor(original_img.astype(np.float32) / 255.0, dtype=tf.float32),
        tf.convert_to_tensor(denoised_img, dtype=tf.float32),
        max_val=1.0
    ).numpy()
    
    # Plot comparison
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(noisy_img)
    plt.title('Noisy Image')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(denoised_img)
    plt.title(f'Denoised Image (PSNR: {current_psnr:.2f})')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(original_img)
    plt.title('Original Image')
    plt.axis('off')
    
    # Save the comparison plot
    output_path = os.path.join(output_dir, f'comparison_{filename}')
    plt.savefig(output_path)
    plt.close()
    print(f"Comparison plot saved to {output_path}")
    
    # Save the denoised image
    denoised_img_uint8 = (denoised_img * 255).astype(np.uint8)
    denoised_output_path = os.path.join(output_dir, f'denoised_{filename}')
    cv2.imwrite(denoised_output_path, cv2.cvtColor(denoised_img_uint8, cv2.COLOR_RGB2BGR))
    print(f"Denoised image saved to {denoised_output_path}")

# Main function
def main():
    # Define paths
    MODEL_PATH = "final_model.keras"  # Update with the actual path to best_model.keras
    OUTPUT_DIR = "output"  # Directory to save results
    IMG_SIZE = (256, 256)  # Same as training
    NOISE_FACTOR = 0.2  # Noise level for testing
    
    # Load the model
    try:
        model = load_model(
            MODEL_PATH,
            custom_objects={'psnr': psnr, 'ssim': ssim}
        )
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Open file dialog to select an image
    root = Tk()
    root.withdraw()  # Hide the main window
    image_path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[("Image files", "*.png *.jpg *.jpeg")]
    )
    root.destroy()
    
    if not image_path:
        print("No image selected. Exiting.")
        return
    
    print(f"Selected image: {image_path}")
    
    # Preprocess the image
    try:
        original_img, img_normalized = preprocess_image(image_path, IMG_SIZE)
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return
    
    # Add synthetic noise for testing
    noise = np.random.normal(loc=0.0, scale=NOISE_FACTOR, size=img_normalized.shape)
    noisy_img = np.clip(img_normalized + noise, 0.0, 1.0)
    
    # Denoise the image
    denoised_img, denoised_img_uint8 = denoise_image(model, noisy_img)
    
    # Visualize and save results
    filename = os.path.basename(image_path)
    visualize_and_save(original_img, noisy_img, denoised_img, OUTPUT_DIR, filename)

if __name__ == "__main__":
    main()