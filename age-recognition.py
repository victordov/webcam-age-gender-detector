import cv2
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


def load_models():
    """
    Loads the OpenCV face detector and Hugging Face classifiers
    for gender, age, and emotion detection.
    """
    # OpenCV Haar cascade for face detection
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if face_cascade.empty():
        raise RuntimeError("Failed to load OpenCV Haar cascade.")

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Gender model
    GENDER_MODEL_ID = "dima806/fairface_gender_image_detection"
    gender_proc = AutoImageProcessor.from_pretrained(GENDER_MODEL_ID)
    gender_model = AutoModelForImageClassification.from_pretrained(GENDER_MODEL_ID)
    gender_model.to(device).eval()

    # Age model
    AGE_MODEL_ID = "nateraw/vit-age-classifier"
    age_proc = AutoImageProcessor.from_pretrained(AGE_MODEL_ID)
    age_model = AutoModelForImageClassification.from_pretrained(AGE_MODEL_ID)
    age_model.to(device).eval()

    # Emotion model
    EMO_MODEL_ID = "dima806/facial_emotions_image_detection"
    emo_proc = AutoImageProcessor.from_pretrained(EMO_MODEL_ID)
    emo_model = AutoModelForImageClassification.from_pretrained(EMO_MODEL_ID)
    emo_model.to(device).eval()

    return face_cascade, device, \
           (gender_proc, gender_model), \
           (age_proc, age_model), \
           (emo_proc, emo_model)


def predict_label(face_bgr, processor, model, device):
    """
    Generic helper: runs an image-classification model on a BGR face crop.
    Returns (label, confidence).
    """
    pil = Image.fromarray(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB))
    inputs = processor(images=pil, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1)[0]
        idx = int(torch.argmax(probs).item())
        label = model.config.id2label.get(idx, str(idx))
        conf = float(probs[idx].item())
    return label, conf


def main():
    # Load models
    face_cascade, device, gender_head, age_head, emo_head = load_models()
    gender_proc, gender_model = gender_head
    age_proc, age_model = age_head
    emo_proc, emo_model = emo_head

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    padding = 20
    print("Starting webcam feed. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1,
                                              minNeighbors=5, minSize=(30,30))

        for (x, y, w, h) in faces:
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(frame.shape[1]-1, x + w + padding)
            y2 = min(frame.shape[0]-1, y + h + padding)

            face_roi = frame[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue

            # Predictions
            gender_label, gender_conf = predict_label(face_roi, gender_proc, gender_model, device)
            age_label, age_conf = predict_label(face_roi, age_proc, age_model, device)
            emo_label, emo_conf = predict_label(face_roi, emo_proc, emo_model, device)

            # Draw box and labels
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame,
                        f"{gender_label} ({gender_conf*100:.0f}%)",
                        (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            cv2.putText(frame,
                        f"Age: {age_label} ({age_conf*100:.0f}%)",
                        (x1, y2+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            cv2.putText(frame,
                        f"Emotion: {emo_label} ({emo_conf*100:.0f}%)",
                        (x1, y2+40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.imshow("Face Attributes (Gender/Age/Emotion)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Application closed.")


if __name__ == "__main__":
    main()
