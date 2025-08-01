# Age Recognition Application

This application uses computer vision and machine learning to detect faces in a webcam feed and predict the age category of each detected face.

## Features

- Real-time face detection using OpenCV's Haar Cascade classifier
- Age prediction using a pre-trained Vision Transformer (ViT) model from Hugging Face
- Display of age category and confidence percentage for each detected face

## Requirements

The application requires the following dependencies:
- opencv-python
- numpy
- requests
- torch
- pillow
- transformers

You can install all dependencies using pip:

```bash
pip install -r requirements.txt
```

## Usage

To run the application, simply execute the age-recognition.py script:

```bash
python age-recognition.py
```

The application will open your webcam feed and start detecting faces and predicting ages. A green rectangle will be drawn around each detected face, with the predicted age category and confidence percentage displayed above it.

Press 'q' to quit the application.

## Model Information

The age recognition model used in this application is "nateraw/vit-age-classifier", a Vision Transformer (ViT) model fine-tuned for age classification. The model classifies faces into the following age categories:

- 0-2
- 3-9
- 10-19
- 20-29
- 30-39
- 40-49
- 50-59
- 60-69
- 70+

## Notes

- The application requires a webcam to function.
- Face detection accuracy may vary depending on lighting conditions and face orientation.
- The age prediction is based on visual appearance and may not always accurately reflect a person's actual age.