import cv2
import mediapipe as mp
import numpy as np
from . import feats as F


class HolisticExtractor:

    def __init__(self):

        self.holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=2,
            enable_segmentation=False,
            refine_face_landmarks=True,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )

    @staticmethod
    def points(component, n):

        if component is None:
            return np.zeros((n, 2)), np.zeros(n)

        points = np.array([
            [p.x, p.y]
            for p in component.landmark
        ])[:n]

        return points, np.ones(n)

    def extract(self, image):

        image = cv2.resize(
            image,
            (1024, 1024),
            interpolation=cv2.INTER_CUBIC
        )

        result = self.holistic.process(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        )

        parts = [
            self.points(result.pose_landmarks, 33),
            self.points(result.face_landmarks, 468),
            self.points(result.left_hand_landmarks, 21),
            self.points(result.right_hand_landmarks, 21)
        ]

        xyz = np.concatenate([p[0] for p in parts])
        conf = np.concatenate([p[1] for p in parts])

        assert xyz.shape == (543, 2)

        return F.from_holistic(xyz, conf, 1.0, 1.0)

    def close(self):
        self.holistic.close()
