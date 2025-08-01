import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

def load_models():
    """
    Loads the OpenCV face detector and a Hugging Face image classification model for age recognition.
    """
    # Use OpenCV's built-in Haar cascade (no download needed)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if face_cascade.empty():
        raise RuntimeError("Failed to load OpenCV Haar cascade.")

    # Hugging Face age classifier (ViT fine-tuned for age classification)
    MODEL_ID = "nateraw/vit-age-classifier"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    model.to(device).eval()

    return face_cascade, processor, model, device

def predict_age(face_bgr, processor, model, device):
    """
    Runs the Hugging Face age classification model on a BGR face ROI and returns (age_category, prob).
    """
    # Convert BGR (OpenCV) -> RGB (PIL/Transformers)
    pil_img = Image.fromarray(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB))
    inputs = processor(images=pil_img, return_tensors="pt").to(device)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1)[0]
        idx = int(torch.argmax(probs).item())
        age_category = model.config.id2label.get(idx, str(idx))
        conf = float(probs[idx].item())
    return age_category, conf

def main():
    face_cascade, processor, model, device = load_models()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    padding = 20
    print("Starting webcam feed. Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Error: Failed to capture frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        for (x, y, w, h) in faces:
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(frame.shape[1] - 1, x + w + padding)
            y2 = min(frame.shape[0] - 1, y + h + padding)

            face_roi = frame[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue

            age_category, conf = predict_age(face_roi, processor, model, device)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text = f"Age: {age_category} ({conf*100:.1f}%)"
            cv2.putText(frame, text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("HuggingFace Age Recognition (ViT)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Application closed.")

if __name__ == "__main__":
    main()
