'''
seg 모델 활용하여 crop 진행
적재함만의 roi(mask) 추출하여 반환
'''
from ultralytics import YOLO
import cv2
import numpy as np

class SegmentationCropper:
    def __init__(self, model_path='yolov8n-seg.pt'):
        self.model = YOLO(model_path)
        self._warmup()

    def _warmup(self):
        try:
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self.model.predict(dummy, save=False, verbose=False)
            print("✅ YOLOv8 Seg 모델 로딩 완료")
        except Exception as e:
            print(f"❌ 모델 로딩 실패: {e}")

    def _create_mask_from_polygon(self, img_shape, polygons):
        """
        polygon 좌표 -> 마스크 변환
        """
        mask = np.zeros(img_shape[:2], dtype=np.uint8)
        for poly in polygons:
            pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
            cv2.fillPoly(mask, [pts], 1)
        return mask

    def process(self, img, do_crop=True):
        """
        :param img: 경로 또는 numpy 이미지
        :param do_crop: True면 크롭된 이미지 반환, False면 원본 유지
        :return: (이미지, roi_mask)
        """
        try:
            results = self.model.predict(img, save=False, verbose=False)
            result = results[0]

            if result.masks is None or len(result.masks.data) == 0:
                print("❌ 적재함 검출 실패")
                return None, None

            ori_img = result.orig_img
            roi_mask = self._create_mask_from_polygon(ori_img.shape, result.masks.xyn)

            if do_crop:
                x1, y1, x2, y2 = map(int, result.boxes.xyxy[0].tolist())
                cropped_img = ori_img[y1:y2, x1:x2]
                cropped_mask = roi_mask[y1:y2, x1:x2]
                return cropped_img, cropped_mask
            else:
                return ori_img, roi_mask

        except Exception as e:
            print(f"❌ 처리 오류: {e}")
            return None, None