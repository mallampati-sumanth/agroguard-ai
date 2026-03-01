# Leaf Disease Detection System

## Setup

1.  **Environment**: 
    The virtual environment is already set up in `.venv`.
    Activate it: `.venv\Scripts\activate`

2.  **Install Dependencies**:
    `pip install -r requirements.txt` (if you created one, otherwise they are installed)
    Dependencies: `django pillow numpy opencv-python tensorflow`

3.  **Run Server**:
    `python manage.py runserver`

## Structure

-   `core/`: Main Django app (Models, Views, Forms).
-   `templates/`: HTML files for the UI.
-   `media/`: Stores uploaded images.
-   `model_training/`: Scripts to train the MobileNetV2 model.
-   `edge_device/`: Scripts for Raspberry Pi deployment.

## usage

1.  Register/Login.
2.  Go to Upload to test detection (currently uses mock random data).
3.  View History to see past records.

## Deployment to Raspberry Pi

1.  Copy `edge_device/detect.py` and your `model.tflite` to the Pi.
2.  Run `python detect.py` on the Pi (ensure camera is connected).
