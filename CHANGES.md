# Changes Made to Implement Age Recognition

## 1. Updated Dependencies
Added the following dependencies to `requirements.txt`:
- torch
- pillow
- transformers

These dependencies are required for the Hugging Face model to function properly.

## 2. Changed the Model
Updated the model from a gender recognition model to an age recognition model:
- Changed the model ID from "dima806/fairface_gender_image_detection" to "nateraw/vit-age-classifier"
- Updated the comments to reflect that the model is now for age classification

## 3. Renamed and Updated Functions
- Renamed `predict_gender()` to `predict_age()`
- Updated the function docstring to reflect that it now predicts age categories
- Modified the variable names in the function to be more descriptive (e.g., `age_category` instead of `label`)

## 4. Updated the Main Function
- Changed the function call from `predict_gender()` to `predict_age()`
- Updated the text displayed on the frame to show "Age: {age_category}" instead of just the gender label
- Changed the window title to "HuggingFace Age Recognition (ViT)" to reflect that the application is now doing age recognition

## 5. Added Documentation
Created a comprehensive README.md file that includes:
- An overview of the application
- Features of the application
- Requirements and installation instructions
- Usage instructions
- Information about the age recognition model used
- Notes about the application's limitations

## Expected Behavior
When running the script, the user should expect:
1. The webcam to open
2. Faces to be detected in the webcam feed
3. Each detected face to have a green rectangle drawn around it
4. The predicted age category and confidence percentage to be displayed above each face
5. The application to close when the user presses 'q'

The age categories predicted by the model are:
- 0-2
- 3-9
- 10-19
- 20-29
- 30-39
- 40-49
- 50-59
- 60-69
- 70+