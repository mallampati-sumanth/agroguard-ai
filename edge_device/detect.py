import cv2
import numpy as np
import tensorflow as tf
import requests
import time
import json

# Configuration
SERVER_URL = "http://YOUR_DJANGO_IP:8000/api/upload/" # You need to build a proper API endpoint or simulate form submission
MODEL_PATH = "model.tflite"

# Load TFLite Model
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def preprocess_image(frame):
    img = cv2.resize(frame, (224, 224))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def run_inference(image):
    interpreter.set_tensor(input_details[0]['index'], image)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])
    return output_data

def main():
    cap = cv2.VideoCapture(0) # Camera 0
    
    print("Starting Camera...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        cv2.imshow('Leaf Detection', frame)
        
        # Press 'q' to capture and predict
        if cv2.waitKey(1) & 0xFF == ord('q'):
            processed_img = preprocess_image(frame)
            prediction = run_inference(processed_img)
            confidence = np.max(prediction)
            class_idx = np.argmax(prediction)
            
            print(f"Prediction Class: {class_idx}, Confidence: {confidence:.2f}")
            
            # Send to Django (Optional: sending image + result)
            # You would need to implement an API view in Django to accept JSON or Multipart
            # payload = {'disease_id': int(class_idx), 'confidence': float(confidence)}
            # requests.post(SERVER_URL, json=payload)
            
        if cv2.waitKey(1) & 0xFF == ord('x'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
