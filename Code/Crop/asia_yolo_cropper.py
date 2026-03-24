'''
아세아 덤프 프로젝트용
'''
from ultralytics import YOLO
import cv2
import numpy as np

class ObjectCropper:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        print("✅ Cargo YOLO 모델 로딩 완료")

    def crop_largest_object(self, img, conf=0.3):
        """
        가장 큰 cargo bbox를 찾아 crop
        """

        results = self.model.predict(img, conf=conf, save=False, verbose=False)

        if len(results) == 0 or results[0].boxes is None:
            print("⚠️ 객체 없음")
            return None

        boxes = results[0].boxes.xyxy.cpu().numpy()
        scores = results[0].boxes.conf.cpu().numpy()

        if len(boxes) == 0:
            return None

        # 🔥 가장 큰 bbox 선택
        areas = (boxes[:,2] - boxes[:,0]) * (boxes[:,3] - boxes[:,1])
        idx = np.argmax(areas)

        x1, y1, x2, y2 = boxes[idx].astype(int)

        cropped = img[y1:y2, x1:x2]

        return cropped
