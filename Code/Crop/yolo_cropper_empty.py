'''
emtpy 테스트 용도로 사용할 cropper 코드
roi 영역도 같이 반환됨
→ 이미지 전체가 roi임
'''


from ultralytics import YOLO
import cv2
import numpy as np

class ObjectCropper:
    def __init__(self, model_path='yolov8n.pt'):
        self.model = YOLO(model_path)
        self._warmup()

    def _warmup(self):
        try:
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self.model.predict(dummy, save=False, verbose=False)
            print("YOLO 모델 로딩 완료")
        except Exception as e:
            print(f"YOLO 모델 로딩 중 오류: {e}")

    def crop_objects(self, img):
        try:
            results = self.model.predict(img, max_det=1, save=False, verbose=False)
            result = results[0]

            if result.boxes is None or len(result.boxes) == 0:
                return None, None

            x1, y1, x2, y2 = map(int, result.boxes.xyxy[0].tolist())
            ori_img = result.orig_img
            cropped = ori_img[y1:y2, x1:x2]

            # 적재함 내부 마스크 생성 (same size as cropped image)
            roi_mask = np.ones((y2 - y1, x2 - x1), dtype=np.uint8)

            return cropped, roi_mask
        except Exception as e:
            print(f"Yolo Crop Error: {e}")
            return None, None