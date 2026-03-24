import cv2
from ultralytics import YOLO
from keras.preprocessing import image
from PIL import Image as PILImage
from io import BytesIO

'''
적재함 yolo 모델 test
'''
class ObjectCropper:
    def __init__(self, model_path='yolov8n.pt'): #  클래스의 인스턴스를 생성할 때 자동으로 호출, 초기화 작업을 수행
        # YOLOv8 모델 로드
        self.model = YOLO(model_path)
        self.yaml_path = r"D:\HS\Project\2025\Asia_dump\Code\models\250429_cargo_crop.yaml"

    def init_pred(self):
        try:
            self.model.predict("D:/HS/Project/2025/Asia_dump/Code/models/init_image.jpg", max_det=1, save=False)
            print(f"YOLO 모델 로딩 완료")
        except Exception as e:
            print(f"YOLO 모델 로딩 중 오류: {e}")

    def crop_objects(self, image_path):
        # 이미지 로드
        img = cv2.imread(image_path)
        results = self.model.predict(img, save=False)  # predict 메서드 사용

        # 결과에서 객체 정보 가져오기
        try:
            for result in results:  # results는 리스트
                ori_img = result.orig_img
                box = result.boxes.xyxy  # 각 결과에서 box 정보 추출
                x1, y1, x2, y2 = map(int, box.tolist()[0]) # 첫 번째 박스 좌표 정보(NumPy 배열)를 리스트로 변환 후 좌표값 정수로 변환

                # 객체 크롭
                cropped_img = ori_img[y1:y2, x1:x2] # ori_img(원본 이미지)에서 바운딩 박스 영역에 해당하는 부분만 crop
                cv2.imshow("img", cropped_img)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
                return cv2.resize(cropped_img, (224, 224))
        except:
            return cv2.resize(img, (224, 224))

# 사용 예
if __name__ == "__main__":
    image_path = r"D:\HS\Project\2025\Asia_dump\Code\train_data\test\25mm\20250508151542_006가5262_CAM_2.jpg"  # 사용할 이미지 경로
    cropper = ObjectCropper(model_path=r'D:\HS\Project\2025\Asia_dump\Code\models\250429_cargo_crop.pt')  # YOLOv8 모델 경로
    cropped_objects = cropper.crop_objects(image_path)

    # 크롭된 객체의 수 출력
    print(f'Cropped {len(cropped_objects)} objects.')
