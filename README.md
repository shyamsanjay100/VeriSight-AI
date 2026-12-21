# VeriSight AI - Deepfake Detection System

VeriSight AI is an AI-powered deepfake video detection web application built using Python, Flask, TensorFlow and EfficientNet-B0.
It analyzes video frames and predicts whether a video is REAL or FAKE.

## Key Features
- Video upload and deepfake detection
- REAL / FAKE classification
- Prediction confidence display
- Face detection using OpenCV YuNet

- User authentication and login
- Prediction history using SQLite
- YouTube and Instagram URL support
- CSRF protection and request rate limiting

## Model Information

- Classification: EfficientNet-B0
- Face detection: OpenCV YuNet
- Input size: 224 x 224
- Face margin: 20%
- Face detection threshold: 0.6
- Prediction threshold: 0.5

The application analyzes the middle video frame and uses full-frame fallback when face detection fails.

## Independent Test Results

| Metric | Result |
|---|---:|
| Test videos | 1,306 |
| Real videos | 653 |
| Fake videos | 653 |
| Accuracy | 85.22% |
| Precision | 85.60% |
| Recall | 84.69% |
| F1 Score | 85.14% |
| ROC-AUC | 92.42% |
| Inference failures | 0 |

These results represent performance on the evaluated dataset and do not guarantee identical performance on all real-world videos.

## Technology Stack

- Python 3.11
- Flask
- TensorFlow / Keras
- EfficientNet-B0
- OpenCV and YuNet
- NumPy, Pandas and Scikit-learn
- SQLite
- HTML, CSS and JavaScript

## Installation

1. Clone the repository using git clone YOUR_GITHUB_REPOSITORY_URL
2. Open the project folder: cd DeepFakeDetection
3. Create environment: python -m venv .venv
4. Activate: .\\.venv\\Scripts\\Activate.ps1
5. Install packages: pip install -r requirements.txt

## Model Setup

The trained models are not included in this repository. Place these files inside the models folder:
- verisight_efficientnetb0_candidate.keras
- face_detection_yunet_2023mar.onnx

Obtain both files from the project's authorized model storage.

## Environment Configuration

Set a secure Flask secret key in PowerShell: `$env:FLASK_SECRET_KEY = "your_secure_random_secret_key"`

Never publish your actual secret key or commit your .env file.

## Run Application

Run: python app.py
Open: http://127.0.0.1:5000

## Limitations

- Prediction currently uses the middle video frame, not every frame.
- Results may vary depending on video quality, compression, lighting and face visibility.
- Confidence is not a guarantee of authenticity.

## Responsible Use

VeriSight AI is an academic project. Predictions should be treated as an analysis aid, not definitive proof that a video is authentic or manipulated.

## Project Status

EfficientNet-B0 completed independent test evaluation and local Flask application verification.
## Model Setup

The EfficientNet-B0 model is provided separately through GitHub Releases.

1. Open the [Releases](../../releases) page.
2. Download `verisight_efficientnetb0_candidate.keras`.
3. Place the downloaded file inside the `models/` folder.

Required model files:

- `models/verisight_efficientnetb0_candidate.keras`
- `models/face_detection_yunet_2023mar.onnx`

## Installation

```bash
pip install -r requirements.txt

Set your Flask secret key in PowerShell:

```powershell
$env:FLASK_SECRET_KEY = "your_secure_random_secret"

