from ultralytics import YOLO
import cv2

class ObjectCropper:
    def __init__(self, model_path='yolov8n.pt'):
        # YOLOv8 모델 로드
        self.model = YOLO(model_path)
        self.yaml_path = r"D:\HS\Project\2025\Asia_dump\Code\data\cargo\251031_cargo(asia_nyj_hl)\data.yaml"
        self.init_pred()

    def init_pred(self):
        try:
            self.model.predict(r"D:\HS\Project\2025\Asia_dump\Code\models\init_image.jpg", max_det=1, save=False, verbose=False)
            print(f"YOLO 모델 로딩 완료")
        except Exception as e:
            print(f"YOLO 모델 로딩 중 오류: {e}")

    def crop_objects(self, img):
        # 이미지 로드
        # img = cv2.imread(image_path)
        # img = PILImage.open(BytesIO(image_path))
        results = self.model.predict(img, save=False, verbose=False)  # predict 메서드 사용

        # 결과에서 객체 정보 가져오기
        try:
            for result in results:  # results는 리스트
                ori_img = result.orig_img
                # print(result.boxes)
                box = result.boxes.xyxy  # 각 결과에서 box 정보 추출
                x1, y1, x2, y2 = map(int, box.tolist()[0])

                # w = x2 - x1
                # h = y2 - y1

                # print("Crop Box (x1, y1, x2, y2):", x1, y1, x2, y2)
                # print("Crop Box (x, y, w, h):", x1, y1, w, h)

                # 객체 크롭
                cropped_img = ori_img[y1:y2, x1:x2]
                return cv2.resize(cropped_img, (224, 224))
        except Exception as e:
            print(f"Yolo Crop Error: {e}")
            return None
            # return cv2.resize(img, (224, 224))

# 사용 예
if __name__ == "__main__":
    image_path = r"D:\HS\Project\2025\Asia_dump\Code\models\init_image.jpg" # 사용할 이미지 경로
    cropper = ObjectCropper(model_path=r'D:\HS\Project\2025\Asia_dump\Code\train_outputs\cargo\251031(asia+nyj+hl)\weights\251031_crop_best(asia+nyj+hl).pt')  # YOLOv8 모델 경로
    cropped_objects = cropper.crop_objects(image_path)

    # 크롭된 객체의 수 출력
    print(f'Cropped {len(cropped_objects)} objects.')
