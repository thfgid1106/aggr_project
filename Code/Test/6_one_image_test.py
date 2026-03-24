'''
작성일: 241106
작성자: 탁성대
    [Info]
    1. 1개의 이미지 테스트 용도
    2. 입출차 검출 및 Yolo Crop 후 골재 종류 Classification Prediction 진행
    골재 테스트(1장) 코드 
'''
import copy
import os
import tensorflow as tf
import numpy as np
import cv2
import sys
sys.path.append(r"D:\HS\Project\2025\Asia_dump\Code")
from Crop.yolo_cropper import ObjectCropper
from keras.utils import load_img
from keras.utils import img_to_array

img_path = r"D:\HS\Project\2025\Asia_dump\20250423071458_경기06초6657_CAM_2.jpg"
print(f"{os.path.basename(img_path)} 이미지 준비 시작")
in_out_labels = ["in", "out"]
in_out_model = tf.keras.models.load_model(r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\in_out\250422\best_250423_car_in_out_clsf.h5") # 차량 입출차 모델

cropper = ObjectCropper(model_path=r"D:\HS\Project\2025\Asia_dump\Code\models\250421_cargo_crop.pt")  # YOLOv8 적재함 Crop 모델

aggr_labels = ['25mm', 'cover', 'empty', 'sand']
aggr_model = tf.keras.models.load_model(r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\aggr\250214\best_20250214_aggr.h5") # 골재 분류 모델 전처리

# 골재 분류 후 적재량 체크 모델 추가 예정
value_model = None

init_image = r"D:\HS\Project\2025\Asia_dump\Code\models\init_image.jpg"
print("-Model Init Start-")

img = load_img(init_image, target_size=(224, 224))
img_array = img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array /= 255.0

try:
    cropper.crop_objects(init_image)  # yolo
    in_out_model.predict(img_array, verbose=0)
    aggr_model.predict(img_array, verbose=0)
    print("-Model loading Done-")
except Exception as e:
    print(f"{'*'*25}\n**Model Init Error**\n{e}\n{'*'*25}")

pred_time_list = []

def img_process(img_path):
        # YOLO에 사용할 이미지를 BGR 형식으로 변환
        temp_img = cv2.imread(img_path)

        # 이미지가 제대로 로드되었는지 확인
        if temp_img is None:
            print(f"Image at path '{img_path}' could not be loaded.")
            return None, None

        yolo_img = copy.copy(temp_img)
        temp_img = cv2.resize(temp_img, (224, 224))
        temp_img = temp_img.astype(np.float32)
        temp_img = np.expand_dims(temp_img, axis=0)
        temp_img /= 255.0

        return temp_img, yolo_img

def aggr_img_process(image):
    # 이미지가 NumPy 배열인지 확인
    if isinstance(image, str):
        image = cv2.imread(image)

    # 1. 노이즈 제거
    img = cv2.GaussianBlur(image, (3, 3), 0)

    # 2. 이미지 채널 수 확인 및 처리
    if len(img.shape) == 2:  # 1채널 (그레이스케일)
        img = img
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # # 3. 히스토그램 평활화
    # if img.dtype != np.uint8:
    #     img = img.astype(np.uint8)  # 8비트로 변환

    # img = cv2.equalizeHist(img)

    # 3. CLAHE (이미지를 작은 영역으로 나누어 각 영역에서 히스토그램 평활화를 적용)
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)  # 8비트로 변환
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8))
    img = clahe.apply(img)

    # 차원 추가 및 정규화
    img = np.expand_dims(img, axis=0)  # (1, 224, 224)
    img = np.expand_dims(img, axis=-1)  # (1, 224, 224, 1)
    img = np.concatenate([img] * 3, axis=-1)  # (1, 224, 224, 3)
    img = img.astype(np.float32)
    img /= 255.0  # 정규화

    return img

# 모든 이미지 파일을 가져 오기
def get_image_files(directory):
    return [os.path.join(root, f) for root, dirs, files in os.walk(directory) for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

# def preprocessing_image(image):
#     try:
#         gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#     except Exception as e:
#         print(f"image shape: {image.shape}, {e}")
#         return image

#     # 2. 히스토그램 평활화 (대비 조정)
#     equalized_image = cv2.equalizeHist(gray_image)
#     return equalized_image

processed_img, yolo_img = img_process(img_path)

# 입출차 확인
inout_pred = in_out_model.predict(processed_img, verbose=False)
inout_pred_class = np.argmax(inout_pred, axis=1)
in_out_result = in_out_labels[inout_pred_class[0]]
in_out_label = os.path.basename(os.path.dirname(os.path.dirname(img_path))) # 입출차
car_type_label = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(img_path)))) # 덤프 O

# crop
cropped_objects = cropper.crop_objects(yolo_img)  # yolo
cropped_objects = aggr_img_process(cropped_objects)

# aggr 검출
predictions2 = aggr_model.predict(cropped_objects, verbose=False)
predicted_class2 = np.argmax(predictions2, axis=1)
aggr_result = aggr_labels[predicted_class2[0]]

print(f"입출차: {in_out_result}, 적재: {aggr_result}")