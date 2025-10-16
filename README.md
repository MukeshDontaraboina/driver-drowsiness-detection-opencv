# Drowsiness Detection (Computer Vision)

Real-time drowsiness detection using OpenCV, dlib, and facial landmarks. The app monitors eye aspect ratio (EAR) from a webcam and raises an audible alert when drowsiness is detected.

## Features

- Real-time detection from your webcam
- Facial landmark tracking (eyes) via dlib’s 68-point model
- Audible alert when eyes remain closed for a configured duration
- Configurable thresholds for EAR and frame duration

## Requirements

- Python 3.10+ (tested on macOS with pyenv/venv)
- Packages: `numpy`, `scipy`, `imutils`, `opencv-python`, `dlib`, `playsound`  
  (see `requirements.txt`)

## Quickstart

1. Clone the repo

2. Install deps
   pip install --upgrade pip wheel
   pip install -r requirements.txt

3. Download landmark model
   curl -L -o shape_predictor_68_face_landmarks.dat.bz2 https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
   bunzip2 shape_predictor_68_face_landmarks.dat.bz2

4. Run

python drowsiness.py \
 --shape-predictor shape_predictor_68_face_landmarks.dat \
 --alarm alarm.wav
