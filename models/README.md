# Handwritten Digit Recognition using CNN

A Machine Learning project that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN), TensorFlow, and Streamlit.

## Project Overview

This application allows users to upload an image of a handwritten digit and receive a prediction with confidence scores and probability values for all ten digits.

## Features

- Handwritten digit recognition (0–9)
- CNN-based deep learning model
- Image upload (PNG, JPG, JPEG)
- Prediction confidence percentage
- Probability distribution for all ten digits
- Prediction history
- Interactive Streamlit web interface

## Technologies Used

- Python
- TensorFlow and Keras
- NumPy
- Pillow
- Streamlit
- MNIST Dataset

## Model Performance

| Metric | Result |
|---|---:|
| Dataset | MNIST |
| Model | CNN |
| Training Epochs | 5 |
| Test Accuracy | 99.23% |
| Test Loss | 0.0242 |

## Project Structure

```text
CodeAlpha-Handwritten-Recognition/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   └── handwritten_digit_model.keras
└── screenshots/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd CodeAlpha-Handwritten-Recognition
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## How It Works

1. The user uploads an image containing a handwritten digit.
2. The image is converted to grayscale and resized to 28 × 28 pixels.
3. Pixel values are normalized.
4. The trained CNN model predicts the digit.
5. The application displays the predicted digit, confidence, and probability distribution.

## Dataset

The project uses the MNIST handwritten digit dataset, containing images of handwritten digits from 0 to 9.

## Internship

Developed as part of the CodeAlpha Machine Learning Internship.

## Author

**Bajrang Labhade**

CSE – Artificial Intelligence and Machine Learning Student

GitHub: https://github.com/labhadebajrang-45

LinkedIn: https://www.linkedin.com/in/bajrang-labhade-250446395/
