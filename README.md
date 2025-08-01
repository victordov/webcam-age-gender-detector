# Face Attributes Recognition Application

This application uses computer vision and deep learning to detect faces in a webcam feed and predict age, gender, and emotion for each detected face in real time.

## Features

- Real-time face detection using OpenCV's Haar Cascade classifier
- Age, gender, and emotion prediction using pre-trained models
- Display of age, gender, emotion, and confidence percentage for each detected face

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Usage

Run the application:

```bash
python face-attributes-recognition.py
```

The webcam feed will open, showing detected faces with predicted age, gender, and emotion. Press 'q' to quit.

## Models

- Age: Vision Transformer (ViT) model (e.g., nateraw/vit-age-classifier)
- Gender: Pre-trained gender classification model
- Emotion: Pre-trained emotion recognition model

## Notes

- Tested only on macOS ARM CPU.
- Ensure `haarcascade_frontalface_default.xml` is present for face detection.
- Models are loaded automatically if available.

## License

MIT License
