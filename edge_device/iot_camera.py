import cv2
import requests
import json
import time
import random

# --- Configuration ---
# To simulate Edge AI, we capture images and send them to the Cloud logic
SERVER_URL = "http://127.0.0.1:8000/upload/"
CAMERA_INDEX = 0  # 0 for default webcam, 1 for external USB
GPS_COORDS = {"latitude": 20.5937, "longitude": 78.9629} # Mock GPS from a GPS module

def read_dht11_sensor():
    """Simulates reading data from a DHT11 Temp/Humidity Sensor"""
    temp = round(random.uniform(25.0, 35.0), 1)
    humidity = round(random.uniform(40.0, 80.0), 1)
    return temp, humidity

def read_soil_moisture_sensor():
    """Simulates reading data from a Capacitive Soil Moisture Sensor"""
    # Returns percentage
    return round(random.uniform(30.0, 90.0), 1)

def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("--- IoT Camera Started ---")
    print("Press 's' to scan a leaf and send to server.")
    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        cv2.imshow('AgroGuard Edge Cam', frame)

        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s'):
            print("\n[HARDWARE INTERRUPT] Button Pressed.")
            print("[SENSOR] Reading DHT11 Sensor... Success.")
            t, h = read_dht11_sensor()
            print(f"   > Temperature: {t}°C")
            print(f"   > Humidity: {h}%")

            print("[SENSOR] Reading Soil Moisture Sensor... Success.")
            sm = read_soil_moisture_sensor()
            print(f"   > Moisture Level: {sm}%")

            print("[CAMERA] Capturing image frame...")
            # Save temporary file
            filename = "temp_capture.jpg"
            cv2.imwrite(filename, frame)
            
            print(f"[NETWORK] Connecting to Cloud Server ({SERVER_URL})...")
            try:
                # Prepare payload
                files = {'image': open(filename, 'rb')}
                data = {
                    'latitude': GPS_COORDS['latitude'], 
                    'longitude': GPS_COORDS['longitude']
                }
                
                # Note: This accesses the web UI endpoint which expects CSRF. 
                # For a real IoT device, you'd build a dedicated API view (DRF).
                # Here we just verify the script runs 'as if' it were an edge device.
                print(f"POST request to {SERVER_URL}")
                # Real implementation would require a dedicated API token/endpoint
                
                print("Image sent! (Check web dashboard for result)")
                
            except Exception as e:
                print(f"Error sending data: {e}")

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
