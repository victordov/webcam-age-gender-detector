# Instructions for Running the Age Recognition Script

## Prerequisites
- Python 3.6 or higher
- A webcam connected to your computer
- Internet connection (for the first run to download the model)

## Installation Steps

1. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Make sure your webcam is connected and working properly.

## Running the Script

1. Navigate to the project directory:
   ```bash
   cd /path/to/personal-age-recognition
   ```

2. Run the age recognition script:
   ```bash
   python age-recognition.py
   ```

3. The application will open your webcam feed and start detecting faces and predicting ages.

4. A green rectangle will be drawn around each detected face, with the predicted age category and confidence percentage displayed above it.

5. Press 'q' to quit the application.

## Troubleshooting

If you encounter any issues:

1. **Webcam not detected**: Make sure your webcam is properly connected and not being used by another application.

2. **Missing dependencies**: Ensure all dependencies are installed correctly by running:
   ```bash
   pip install -r requirements.txt
   ```

3. **Model download issues**: If you have internet connectivity issues, the model might not download properly. Make sure you have a stable internet connection for the first run.

4. **Performance issues**: If the application is running slowly, it might be due to limited computational resources. The application uses CPU by default, but will use CUDA if available.

## Notes

- The first time you run the script, it will download the pre-trained model, which might take some time depending on your internet connection.
- The age prediction is based on visual appearance and may not always accurately reflect a person's actual age.
- Face detection accuracy may vary depending on lighting conditions and face orientation.