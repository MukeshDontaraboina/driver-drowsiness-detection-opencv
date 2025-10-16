# necessary packages
from scipy.spatial import distance as dist
from imutils.video import VideoStream
from imutils import face_utils
from threading import Thread
import numpy as np
import playsound
import argparse
import imutils
import time
import dlib
import cv2
import os
import sys

def calculate_eye_aspect_ratio(eye):
    """Compute the eye aspect ratio (EAR)."""
    # vertical distances
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    # horizontal distance
    C = dist.euclidean(eye[0], eye[3])
    # EAR
    return (A + B) / (2.0 * C)

def play_alarm_sound(path):
    """Play alarm when drowsiness is detected (non-blocking)."""
    try:
        if path and os.path.isfile(path):
            playsound.playsound(path)
    except Exception as e:
        # Don't crash the main loop if sound fails
        print(f"[WARN] Failed to play alarm: {e}")

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "-p", "--shape-predictor", required=True,
        help="path to facial landmark predictor .dat file (shape_predictor_68_face_landmarks.dat)"
    )
    ap.add_argument(
        "-a", "--alarm", type=str, default="",
        help="path to alarm .wav file (optional)"
    )
    ap.add_argument(
        "-w", "--webcam", type=int, default=0,
        help="index of webcam on system (default: 0)"
    )
    return vars(ap.parse_args())

def main():
    args = parse_args()

    # Validate shape predictor path early
    sp_path = os.path.expanduser(args["shape_predictor"])
    if not os.path.isfile(sp_path):
        print(f"[ERROR] Shape predictor not found: {sp_path}")
        print("        Make sure the file exists and the path is correct.")
        sys.exit(1)

    # Parameters
    EYE_AR_THRESH = 0.30            # blink/drowsiness threshold
    EYE_AR_CONSEC_FRAMES = 47       # consecutive frames below threshold -> alarm

    COUNT = 0
    ALARM_ON = False

    # Initialize dlib face detector & landmark predictor
    print("[INFO] loading facial landmark predictor...")
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(sp_path)

    # Get left/right eye landmark indices
    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

    # Start the video stream
    print("[INFO] starting video stream...")
    vs = VideoStream(src=args["webcam"]).start()
    time.sleep(1.0)  # warmup

    try:
        while True:
            frame = vs.read()
            if frame is None:
                # Can happen if camera permission is needed or camera is busy
                # Show a black frame with a hint to avoid crashing
                black = np.zeros((300, 450, 3), dtype=np.uint8)
                cv2.putText(black, "No frame from camera. Check permissions.",
                            (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                cv2.imshow("Frame", black)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
                continue

            frame = imutils.resize(frame, width=450)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Detect faces
            rects = detector(gray, 0)

            for rect in rects:
                # Facial landmarks
                shape = predictor(gray, rect)
                shape = face_utils.shape_to_np(shape)

                # Eye EAR
                leftEye = shape[lStart:lEnd]
                rightEye = shape[rStart:rEnd]
                left_EAR = calculate_eye_aspect_ratio(leftEye)
                right_EAR = calculate_eye_aspect_ratio(rightEye)
                ear = (left_EAR + right_EAR) / 2.0

                # Visualize eyes
                leftEyeHull = cv2.convexHull(leftEye)
                rightEyeHull = cv2.convexHull(rightEye)
                cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
                cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

                # Drowsiness check
                if ear < EYE_AR_THRESH:
                    COUNT += 1
                    if COUNT >= EYE_AR_CONSEC_FRAMES:
                        if not ALARM_ON:
                            ALARM_ON = True
                            if args["alarm"]:
                                t = Thread(target=play_alarm_sound, args=(args["alarm"],))
                                t.daemon = True  # <-- FIXED typo (daemon)
                                t.start()
                        cv2.putText(frame, "DROWSY ALERT!", (10, 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    COUNT = 0
                    ALARM_ON = False

                # Draw EAR on frame
                cv2.putText(frame, f"EAR: {ear:.2f}", (300, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Show frame
            cv2.imshow("Frame", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        # Cleanup
        cv2.destroyAllWindows()
        try:
            vs.stop()
        except Exception:
            pass

if __name__ == "__main__":
    main()
