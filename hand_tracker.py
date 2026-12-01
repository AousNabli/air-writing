import time

import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

INDEX_TIP = 8


class HandTracker:
    def __init__(self, model_path="models/hand_landmarker.task"):
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self.start = time.time()

    def detect(self, frame_bgr):
        """Renvoie les 21 points de la main, ou None si aucune main."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.time() - self.start) * 1000)
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        return result.hand_landmarks[0] if result.hand_landmarks else None

    def close(self):
        self.landmarker.close()


def is_writing(hand):
    """Vrai si l'index est levé et les 3 autres doigts sont repliés."""
    index_up = hand[8].y < hand[6].y  # bout de l'index au-dessus de son articulation
    others_down = all(
        hand[tip].y > hand[pip].y
        for tip, pip in ((12, 10), (16, 14), (20, 18))  # majeur, annulaire, auriculaire
    )
    return index_up and others_down