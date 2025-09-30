# 🖼️ AI-Powered Image Denoising Application

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-2.x-green.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An intelligent image denoising system that uses deep learning to automatically remove noise from images and restore them to high quality. Built with TensorFlow/Keras for the AI model and Flask for the web interface.

## 🌟 Features

- **🤖 AI-Powered Denoising**: Custom CNN model trained for noise removal
- **🖥️ Web Interface**: User-friendly Flask web application
- **📊 Quality Metrics**: Real-time PSNR and SSIM calculations
- **🎛️ Adjustable Parameters**: Customizable noise levels for testing
- **📸 Visual Comparison**: Side-by-side before/after image displays
- **⚡ Real-time Processing**: Fast image processing pipeline
- **🔒 Secure Upload**: File validation and secure handling

## 🚀 Demo

### Before & After Results
The application takes noisy images and restores them using trained neural networks:

```
Original Image → Add Noise → AI Denoising → Restored Image
     📸             🌊           🧠            ✨
```

### Sample Results
- **PSNR Improvement**: Typically 25-35 dB
- **Processing Time**: ~2-5 seconds per image
- **Supported Formats**: PNG, JPG, JPEG

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────┐    ┌─────────────────┐
│   Web Interface │───▶│ Flask Server │───▶│ TensorFlow Model│
│   (HTML/CSS/JS) │    │   (Python)   │    │   (CNN/Keras)   │
└─────────────────┘    └──────────────┘    └─────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │ Image Processing │
                    │   & Validation   │
                    └──────────────────┘
```

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- 4GB+ RAM (recommended for model loading)
- Modern web browser

## 🛠️ Installation

### 1. Clone the Repository
```bash
git clone https://github.com/damiru003/Noiceremoval.git
cd Noiceremoval
```

### 2. Create Virtual Environment
```bash
# Windows
python -m venv denoise_env
denoise_env\Scripts\activate

# macOS/Linux
python3 -m venv denoise_env
source denoise_env/bin/activate
```

### 3. Install Dependencies
```bash
pip install tensorflow opencv-python flask matplotlib numpy pillow werkzeug
```

### 4. Download Pre-trained Model
Ensure `final_model.keras` is in the `V2/` directory. If not available, you'll need to train the model first.

## 🚀 Usage

### Web Application
1. Navigate to the V2 directory:
   ```bash
   cd V2
   ```

2. Run the Flask application:
   ```bash
   python app.py
   ```

3. Open your browser and go to: `http://localhost:5000`

4. Upload an image and adjust noise parameters

5. Click "Process Image" to see the denoising results

### Command Line Testing
```bash
cd V2
python test_denoising.py
```
This will open a file dialog to select an image for processing.

## 📁 Project Structure

```
Noiceremoval/
├── README.md                 # Project documentation
├── denoise_env/             # Virtual environment
├── V2/                      # Latest version
│   ├── app.py              # Flask web application
│   ├── test_denoising.py   # Command-line testing script
│   ├── final_model.keras   # Trained denoising model
│   ├── templates/          
│   │   └── index.html      # Web interface template
│   ├── static/
│   │   ├── uploads/        # User uploaded images
│   │   └── output/         # Processed results
│   └── output/             # Processing results
└── OLD/                     # Previous version (archived)
    ├── app.py              # Legacy Flask app
    ├── best_model.keras    # Previous model version
    └── ...
```

## 🔧 Configuration

### Model Parameters
- **Input Size**: 256x256 pixels
- **Noise Factor**: 0.0 - 1.0 (adjustable in web interface)
- **Output Format**: JPEG with 95% quality
- **Metrics**: PSNR (Peak Signal-to-Noise Ratio), SSIM (Structural Similarity)

### Flask Settings
```python
UPLOAD_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'static/output'
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
```

## 🧠 Model Details

### Architecture
- **Type**: Convolutional Neural Network (CNN)
- **Framework**: TensorFlow/Keras
- **Custom Metrics**: PSNR and SSIM for quality assessment
- **Input**: 256x256x3 RGB images (normalized to 0-1)
- **Output**: Denoised 256x256x3 RGB images

### Training Data
- High-quality image datasets
- Synthetic noise addition for training pairs
- Gaussian noise with various intensities

## 📊 Performance Metrics

| Metric | Value |
|--------|--------|
| Average PSNR | 28-35 dB |
| Processing Time | 2-5 seconds |
| Model Size | ~50MB |
| Supported Resolution | Up to 4K (resized to 256x256) |

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **TensorFlow Team** for the deep learning framework
- **OpenCV Community** for image processing tools
- **Flask Development Team** for the web framework
- **Academic Supervisors** for guidance and support

## 📧 Contact

**Developer**: Damiru Gamage  
**Email**: [your-email@domain.com]  
**LinkedIn**: [Your LinkedIn Profile]  
**GitHub**: [@damiru003](https://github.com/damiru003)

## 🔮 Future Enhancements

- [ ] Support for batch processing multiple images
- [ ] Real-time video denoising
- [ ] Multiple denoising algorithms comparison
- [ ] Mobile app development
- [ ] Cloud deployment with Docker
- [ ] API endpoint for integration
- [ ] Advanced noise types (salt & pepper, Poisson, etc.)

---

⭐ **Star this repository if you found it helpful!** ⭐

Made with ❤️ for Computer Vision and Deep Learning