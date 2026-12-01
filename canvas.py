import cv2
import numpy as np


class Canvas:
    def __init__(self, width, height, smoothing=0.5):
        self.width = width
        self.height = height
        self.smoothing = smoothing  # 1.0 = aucun lissage, plus petit = plus lisse
        self.clear()

    def clear(self):
        self.image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.strokes = []   # liste de traits, chaque trait = liste de points (x, y)
        self.current = None
        self._smooth = None

    def add_point(self, x, y):
        if self.current is None:  # début d'un nouveau trait
            self.current = []
            self.strokes.append(self.current)
            self._smooth = (x, y)
        else:  # lissage exponentiel pour réduire le tremblement
            a = self.smoothing
            self._smooth = (
                a * x + (1 - a) * self._smooth[0],
                a * y + (1 - a) * self._smooth[1],
            )

        point = (int(self._smooth[0]), int(self._smooth[1]))
        if self.current:
            cv2.line(self.image, self.current[-1], point, (0, 255, 255), 6)
        self.current.append(point)

    def end_stroke(self):
        self.current = None

    def overlay(self, frame):
        mask = self.image.any(axis=2)
        frame[mask] = self.image[mask]