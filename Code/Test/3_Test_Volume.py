# import copy
# import os
# import tensorflow as tf
# import tqdm
# import numpy as np
# import cv2
# from keras.utils import load_img
# from keras.utils import img_to_array
# # 한글 경로도 지원되도록 설정
# import locale
# import sys
# sys.path.append(r"D:\HS\Project\2025\Asia_dump\Code")
# from Crop.yolo_cropper import ObjectCropper

# if sys.platform == "win32":
#     locale.setlocale(locale.LC_CTYPE, "ko_KR.UTF-8")

# img_dir = r"D:\HS\Project\2025\Asia_dump\Code\volume_data\data\250305\test"
# wrong_path = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\wrong_images\wrong_data_volume.txt"

# # 이미지 crop 시 주석 해제하여 사용
# # cropper = ObjectCropper(model_path=r"Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\models\cargo_crop.pt")  # YOLOv8 적재함 Crop 모델

# aggr_labels = ['0', '10', '20', '30', '40', '50', '60', '70', '80', '90', '100']
# aggr_model = tf.keras.models.load_model(r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\volume\250310\best_20250310_volume.h5") # 적재함 부피 예측 모델

# init_image = r"D:\HS\Project\2025\Asia_dump\Code\models\init_image.jpg" 
# print("-Model Init Start-")

# img = load_img(init_image, target_size=(224, 224))
# img_array = img_to_array(img)
# img_array = np.expand_dims(img_array, axis=0)
# img_array /= 255.0

# try:
#     # cropper.crop_objects(init_image)  # 이미지 crop 시 주석 해제하여 사용
#     aggr_model.predict(img_array, verbose=0)
#     print("-Model loading Done-")
# except Exception as e:
#     print(f"{'*'*25}\n**Model Init Error**\n{e}\n{'*'*25}")

# pred_time_list = []

# # 한글 파일명 처리를 위한 이미지 로딩 함수
# def load_image(img_path):
#     """한글 경로에서도 이미지를 정상적으로 로드하는 함수"""
#     try:
#         with open(img_path, "rb") as f:
#             file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
#             img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
#             return img
#     except Exception as e:
#         print(f"이미지 로드 오류: {img_path}, 오류 메시지: {e}")
#         return None

# def img_process(img_path):
#         """이미지를 YOLO 형식(BGR)으로 변환하고 전처리"""
#         temp_img = load_image(img_path)  # 한글 경로 지원

#         # 이미지가 제대로 로드되었는지 확인
#         if temp_img is None:
#             print(f"Image at path '{img_path}' could not be loaded.")
#             return None, None

#         yolo_img = copy.copy(temp_img)
#         temp_img = cv2.resize(temp_img, (224, 224))
#         temp_img = temp_img.astype(np.float32)
#         temp_img = np.expand_dims(temp_img, axis=0)
#         temp_img /= 255.0

#         return temp_img, yolo_img

# def aggr_img_process(image):
#     # 이미지가 NumPy 배열인지 확인
#     if isinstance(image, str):
#         image = load_image(image)  # 한글 파일 지원

#     if image is None:
#         return None
    
#     image = cv2.resize(image, (224, 224))

#     # 1. 노이즈 제거
#     img = cv2.GaussianBlur(image, (3, 3), 0)

#     # 2. 이미지 채널 수 확인 및 처리
#     if len(img.shape) == 2:  # 1채널 (그레이스케일), ex)img.shape : (height, width)
#         img = img
#     elif len(img.shape) == 3 and img.shape[2] == 3:  # 3채널 (BGR), ex) img.shape : (height, width, 3)
#         img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     else:
#         raise ValueError("Invalid image format")

#     # 3. CLAHE (이미지를 작은 영역으로 나누어 각 영역에서 히스토그램 평활화를 적용)
#     if img.dtype != np.uint8:
#         img = img.astype(np.uint8)  # 8비트로 변환
#     clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8))
#     img = clahe.apply(img)

#     # 5. 차원 추가 및 정규화
#     img = np.expand_dims(img, axis=0)  # (1, 224, 224)
#     img = np.expand_dims(img, axis=-1)  # (1, 224, 224, 1)
#     img = np.concatenate([img] * 3, axis=-1)  # (1, 224, 224, 3)
#     img = img.astype(np.float32)
#     img /= 255.0  # 정규화

#     return img

# # 모든 이미지 파일 가져오기
# def get_image_files(directory):
#     # on.walk(directory) : directory 내부의 모든 하위 폴더를 포함하여 순회하는 함수
#     # os.walk 반환 값 : (폴더 경로, 하위 폴더 목록, 파일 목록) 형태의 튜플
#     return [os.path.join(root, f) for root, dirs, files in os.walk(directory) for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))] 

# img_list = get_image_files(img_dir)
# count = 0
# right = 0
# wrong = 0

# for img_path in tqdm.tqdm(img_list):
#     processed_img, yolo_img = img_process(img_path)
#     label = os.path.basename(os.path.dirname(img_path)) # 덤프 O

#     # cropped_objects = cropper.crop_objects(yolo_img)  # crop 사용 시 주석 해제
#     cropped_objects = aggr_img_process(yolo_img) # crop 사용 시 인자 yolo_img → cropped_objects로 변경

#     if cropped_objects is None:
#         with open(f"{wrong_path}", "a", encoding="cp949") as f:
#             f.write(f"{img_path}\tCrop None\n")
#         continue

#     # aggr 검출
#     predictions2 = aggr_model.predict(cropped_objects, verbose=False) # 확률값 출력
#     predicted_class2 = np.argmax(predictions2, axis=1) # 가장 높은 확률을 가진 클래스 인덱스 반환
#     aggr_result = aggr_labels[predicted_class2[0]] # 예측 클래스 라벨
#     confidence_list = {aggr_labels[i] : f"{predictions2[0][i]*100:.2f}%" for i in range(len(aggr_labels))}

#     confidence = predictions2[0][predicted_class2[0]] # 예측 클래스 확률값

#     if label == aggr_result:
#         answer = True
#         right += 1
#     else:
#         answer = False
#         wrong += 1
#         try:
#             with open(f"{wrong_path}", "a", encoding="cp949") as f:
#                 f.write(f"{img_path}\tlabel: {label}\tPred: {aggr_result} ({confidence*100:.2f}%)\tAll: {confidence_list}\n")
#         except Exception as e:
#             pass
#         original_path = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\wrong_images\original_volume"
#         os.makedirs(original_path, exist_ok=True)
#         cv2.imwrite(f"{original_path}/{os.path.basename(img_path)}", yolo_img)

#         # processed_path = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\wrong_images\processed_images"
#         # os.makedirs(processed_path, exist_ok=True)
#         # cv2.imwrite(f"{processed_path}/{os.path.basename(img_path)}", cropped_objects)

#     count += 1
#     print(f"라벨: {label}, 적재: {aggr_result} ({confidence*100:.2f}%) => {answer} ({right}/{count} {right/count*100:0.2f}%)")
#     print(f"전체 클래스 확률: {confidence_list}")

# results = f'''Total: {count}
# Right: {right}
# Wrong: {wrong}
# Acc: {right/count*100:0.2f}%\n'''
# try:
#     with open(f"{wrong_path}", "a", encoding="cp949") as f:
#         f.write(results)
# except Exception as e:
#     pass
# print(results)

'''
기존 코드
Grad_CAM 기능 추가
'''
import traceback

import copy
import os
import tensorflow as tf
import tqdm
import numpy as np
import cv2
import locale # 한글 경로도 지원되도록 설정
from keras.utils import load_img
from keras.utils import img_to_array
import keras.backend as K
import sys
sys.path.append(r"D:\HS\Project\2025\Asia_dump\Code")
from Crop.yolo_cropper import ObjectCropper

if sys.platform == "win32":
    locale.setlocale(locale.LC_CTYPE, "ko_KR.UTF-8")

img_dir = r"D:\HS\Project\2025\Asia_dump\Code\data\HL\volume\251112\split\test"
wrong_path = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\empty\HL\wrong_data_volume.txt"

# 이미지 crop 시 주석 해제하여 사용
# cropper = ObjectCropper(model_path=r"D:\HS\Project\2025\Asia_dump\Code\models\250512_cargo_crop.pt")  # YOLOv8 적재함 Crop 모델

volume_labels = ['70p', '80p', '90p']
volume_model = tf.keras.models.load_model(r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\volume_HL\251112\best_251112_volume_HL.h5") # 적재함 부피 예측 모델

# # Grad-CAM에서 사용할 레이어 확인용
# vgg_layer = aggr_model.get_layer('vgg16')
# for layer in vgg_layer.layers:
#     print(layer.name)

# 골재 분류 후 적재량 체크 모델 추가 예정
value_model = None

init_image = r"D:\HS\Project\2025\Asia_dump\Code\models\init_image.jpg" 
print("-Model Init Start-")

img = load_img(init_image, target_size=(224, 224))
img_array = img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array /= 255.0

try:
    # cropper.crop_objects(init_image)  # crop 시 주석 해제
    volume_model.predict(img_array, verbose=0)
    print("-Model loading Done-")
except Exception as e:
    print(f"{'*'*25}\n**Model Init Error**\n{e}\n{'*'*25}")

pred_time_list = []

# 한글 파일명 처리를 위한 이미지 로딩 함수
def load_image(img_path):
    """한글 경로에서도 이미지를 정상적으로 로드하는 함수"""
    try:
        with open(img_path, "rb") as f:
            file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            return img
    except Exception as e:
        print(f"이미지 로드 오류: {img_path}, 오류 메시지: {e}")
        return None

def img_process(img_path):
        """이미지를 YOLO 형식(BGR)으로 변환하고 전처리"""
        temp_img = load_image(img_path)  # 한글 경로 지원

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
        image = load_image(image)  # 한글 파일 지원

    if image is None:
        return None
    
    image = cv2.resize(image, (224, 224))

    # 1. 노이즈 제거
    img = cv2.GaussianBlur(image, (3, 3), 0)

    # # 2. 이미지 채널 수 확인 및 처리
    # if len(img.shape) == 2:  # 1채널 (그레이스케일), ex)img.shape : (height, width)
    #     img = img
    # elif len(img.shape) == 3 and img.shape[2] == 3:  # 3채널 (BGR), ex) img.shape : (height, width, 3)
    #     img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # else:
    #     raise ValueError("Invalid image format")

    # 2. gray scale
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. CLAHE (이미지를 작은 영역으로 나누어 각 영역에서 히스토그램 평활화를 적용)
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)  # 8비트로 변환
    clahe = cv2.createCLAHE(clipLimit=1, tileGridSize=(8, 8))
    img = clahe.apply(img)

    # 5. 차원 추가 및 정규화
    img = np.expand_dims(img, axis=0)  # (1, 224, 224)
    img = np.expand_dims(img, axis=-1)  # (1, 224, 224, 1)
    img = np.concatenate([img] * 3, axis=-1)  # (1, 224, 224, 3)
    img = img.astype(np.float32)
    img /= 255.0  # 정규화

    return img

def get_gradcam_heatmap(model, img_array, class_index, layer_name='block5_conv3'):
    """Grad-CAM 히트맵 생성 함수"""    
    # VGG16 서브 모델 가져오기
    vgg16_model = model.get_layer("vgg16")  # VGG16 부분 모델만 추출
    target_layer = vgg16_model.get_layer(layer_name)  # Grad-CAM 대상 레이어
    
    # 새로운 모델 생성
    grad_model = tf.keras.models.Model(
        inputs=vgg16_model.input, 
        outputs=[target_layer.output, vgg16_model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_outputs), axis=-1)

    # OpenCV 처리를 위해 NumPy 변환
    heatmap = heatmap.numpy()
    heatmap = np.maximum(heatmap, 0)  # 음수 제거
    heatmap /= np.max(heatmap) if np.max(heatmap) != 0 else 1  # 정규화 (0~1)

    # OpenCV에서 사용할 수 있도록 uint8 변환
    heatmap = (heatmap * 255).astype(np.uint8)

    # 3D 형태 (1, H, W)인 경우 2D로 변환
    if len(heatmap.shape) == 3:
        heatmap = np.squeeze(heatmap, axis=0)  # (1, H, W) → (H, W)

    return heatmap

def save_gradcam_image(img_path, heatmap, output_path):
    """Grad-CAM 결과를 이미지에 적용하여 저장"""

    # heatmap이 None인지 먼저 체크
    if heatmap is None or heatmap.size == 0:
        raise ValueError("heatmap이 None이거나 비어 있습니다. Grad-CAM 생성 과정 확인 필요!")

    # heatmap이 3D (H, W, 1) 형태라면 2D로 변환
    if len(heatmap.shape) == 3 and heatmap.shape[-1] == 1:
        heatmap = heatmap[..., 0]  # (H, W, 1) → (H, W)

    # heatmap이 uint8인지 확인 후 변환
    if heatmap.dtype != np.uint8:
        heatmap = heatmap.astype(np.uint8)

    # 컬러맵 적용
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # 이미지 로드 및 예외 처리
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"이미지를 불러올 수 없습니다: {img_path}")

    # heatmap 크기를 이미지 크기로 조정
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

    # 이미지와 합성
    superimposed_img = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    # 저장
    cv2.imwrite(output_path, superimposed_img)

def process_misclassified_image(img_path, model, cropped_objects, label, predicted_label, predictions, aggr_labels):
    """잘못된 예측이 발생했을 때 Grad-CAM을 생성하고 저장"""

    for i, obj in enumerate(cropped_objects):
        class_index = np.argmax(predictions[i])

        # obj가 VGG16 입력 크기(224x224x3)인지 확인 후 변환
        if obj.shape[:2] != (224, 224):
            obj = cv2.resize(obj, (224, 224))

        # obj 데이터 타입을 uint8로 변환 (이미지 저장을 위해)
        obj_uint8 = (obj * 255).astype(np.uint8)

        # Grad-CAM 히트맵 생성
        heatmap = get_gradcam_heatmap(model, np.expand_dims(obj, axis=0), class_index)

        # 이미지 저장 (Grad-CAM 적용 전)
        cropped_dir = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\empty\HL\image_processed_volume"
        os.makedirs(cropped_dir, exist_ok=True)
        cropped_img_path = f"{cropped_dir}/{os.path.basename(img_path)}.jpg"
        cv2.imwrite(cropped_img_path, obj_uint8)

        # Grad-CAM 저장
        output_dir = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\empty\HL\gradcam_volume"
        os.makedirs(output_dir, exist_ok=True)
        output_path = f"{output_dir}/{os.path.basename(img_path)}.jpg"
        save_gradcam_image(cropped_img_path, heatmap, output_path)

        print(f"Grad-CAM 저장 완료: {output_path}")

# 모든 이미지 파일 가져오기
def get_image_files(directory):
    # on.walk(directory) : directory 내부의 모든 하위 폴더를 포함하여 순회하는 함수
    # os.walk 반환 값 : (폴더 경로, 하위 폴더 목록, 파일 목록) 형태의 튜플
    return [os.path.join(root, f) for root, dirs, files in os.walk(directory) for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))] 

img_list = get_image_files(img_dir)
count = 0
right = 0
wrong = 0

for img_path in tqdm.tqdm(img_list):
    processed_img, yolo_img = img_process(img_path)
    label = os.path.basename(os.path.dirname(img_path)) # 덤프 O

    # crop
    # cropped_objects = cropper.crop_objects(yolo_img)  # crop 사용 시 주석 해제
    cropped_objects = aggr_img_process(yolo_img) # crop 사용 시 인자 cropped_objects로 변경

    if cropped_objects is None:
        with open(f"{wrong_path}", "a", encoding="cp949") as f:
            f.write(f"{img_path}\tCrop None\n")
        continue

    # 검출
    predictions2 = volume_model.predict(cropped_objects, verbose=False) # 확률값 출력
    predicted_class2 = np.argmax(predictions2, axis=1) # 가장 높은 확률을 가진 클래스 인덱스 반환
    aggr_result = volume_labels[predicted_class2[0]] # 예측 클래스 라벨
    confidence_list = {volume_labels[i] : f"{predictions2[0][i]*100:.2f}%" for i in range(len(volume_labels))}

    confidence = predictions2[0][predicted_class2[0]] # 예측 클래스 확률값

    if label == aggr_result:
        answer = True
        right += 1
        # process_misclassified_image(img_path, volume_model, cropped_objects, label, aggr_result, predictions2, volume_labels) # 올바른 예측도 확인하고 싶을 떄 해제
    else:
        answer = False
        wrong += 1
        try:
            with open(f"{wrong_path}", "a", encoding="cp949") as f:
                f.write(f"{img_path}\tlabel: {label}\tPred: {aggr_result} ({confidence*100:.2f}%)\tAll: {confidence_list}\n")
        except Exception as e:
            pass
        original_path = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\empty\HL\original_volume"
        os.makedirs(original_path, exist_ok=True)
        cv2.imwrite(f"{original_path}/{os.path.basename(img_path)}", yolo_img)

        # processed_path = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\wrong_images\processed_images"
        # os.makedirs(processed_path, exist_ok=True)
        # cv2.imwrite(f"{processed_path}/{os.path.basename(img_path)}", cropped_objects)

        process_misclassified_image(img_path, volume_model, cropped_objects, label, aggr_result, predictions2, volume_labels)

    count += 1
    print(f"라벨: {label}, 적재: {aggr_result} ({confidence*100:.2f}%) => {answer} ({right}/{count} {right/count*100:0.2f}%)")
    print(f"전체 클래스 확률: {confidence_list}")

results = f'''Total: {count}
Right: {right}
Wrong: {wrong}
Acc: {right/count*100:0.2f}%\n'''
try:
    with open(f"{wrong_path}", "a", encoding="cp949") as f:
        f.write(results)
except Exception as e:
    pass
print(results)


'''
train 코드에 맞게 변경한 버전
'''

# -*- coding: utf-8 -*-
"""
HL Volume - Test + Grad-CAM (Full Features, aligned with training)
- 기존 기능 유지: 한글 경로 로딩, img_process(), 오답 로깅, 원본/전처리/Grad-CAM 저장, YOLO crop 옵션, 처리시간 측정
- 학습 코드와 일치:
  * 전처리 파이프라인: Blur → Gray → CLAHE(clip=1, 8x8) → 3ch → /255.0
  * 라벨 매핑: class_indices.json 사용 (하드코딩 제거)
  * Grad-CAM: inputs=model.input, outputs=[VGG target layer, model.output]
"""

# import os, sys, json, traceback, locale, copy, time
# import numpy as np
# import cv2
# import tensorflow as tf
# import tqdm
# from keras.utils import load_img, img_to_array

# # ====== 경로/설정 ======
# IMG_DIR      = r"D:\HS\Project\2025\Asia_dump\Code\data\HL\volume\251112\split\test"
# MODEL_PATH   = r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\volume_HL\251112\best_251112_volume_HL.h5"
# CLASS_JSON   = r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\volume_HL\251112\class_indices.json"
# WRONG_LOG    = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\empty\HL\wrong_data_volume.txt"

# OUT_ORIGINAL = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\empty\HL\original_volume"
# OUT_PROC     = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\empty\HL\image_processed_volume"
# OUT_GRADCAM  = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\empty\HL\gradcam_volume"

# os.makedirs(OUT_ORIGINAL, exist_ok=True)
# os.makedirs(OUT_PROC,     exist_ok=True)
# os.makedirs(OUT_GRADCAM,  exist_ok=True)

# # === YOLO crop 옵션 ===
# USE_YOLO_CROP = False
# YOLO_CROP_MODEL = r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\cargo\251031(asia+nyj+hl)\weights\251031_crop_best(asia+nyj+hl).pt"  # 필요 시 교체
# if USE_YOLO_CROP:
#     sys.path.append(r"D:\HS\Project\2025\Asia_dump\Code")
#     from Crop.yolo_cropper import ObjectCropper
#     cropper = ObjectCropper(model_path=YOLO_CROP_MODEL)
# else:
#     cropper = None

# # 한글 경로 (Windows)
# if sys.platform == "win32":
#     locale.setlocale(locale.LC_CTYPE, "ko_KR.UTF-8")

# # 처리시간 기록
# pred_time_list = []

# # ====== 유틸 ======
# def list_images(d):
#     return [os.path.join(r, f) for r, _, fs in os.walk(d)
#             for f in fs if f.lower().endswith((".png",".jpg",".jpeg"))]

# def load_image_unicode(p):
#     """한글 경로에서도 이미지를 로드 (BGR)"""
#     try:
#         with open(p, "rb") as f:
#             b = np.asarray(bytearray(f.read()), dtype=np.uint8)
#         img = cv2.imdecode(b, cv2.IMREAD_COLOR)  # BGR
#         return img
#     except Exception as e:
#         print(f"[load_image_unicode] fail: {p} -> {e}")
#         return None

# # ====== (기존 기능 유지) YOLO 형식 맞춘 보조 전처리 ======
# def img_process(img_path):
#     """
#     기존 코드 유지: 파일을 로드하여 (224,224) 리사이즈/정규화된 텐서와
#     YOLO 원본(BGR) 복사본을 반환. (학습 전처리와는 무관한 보조 유틸)
#     """
#     temp_img = load_image_unicode(img_path)
#     if temp_img is None:
#         print(f"Image at path '{img_path}' could not be loaded.")
#         return None, None

#     yolo_img = copy.copy(temp_img)
#     t = cv2.resize(temp_img, (224, 224)).astype(np.float32)
#     t = np.expand_dims(t, axis=0) / 255.0
#     return t, yolo_img

# # ====== 학습과 일치하는 전처리 ======
# def preprocess_like_train_from_bgr(bgr, size=(224,224)):
#     """
#     테스트 입력(BGR)을 학습 전처리와 동일하게:
#     Blur → Gray → CLAHE(clip=1, 8x8) → 3채널 복제 → /255
#     (학습은 RGB→Gray, 테스트는 BGR→Gray이지만 결과는 동일한 Gray 베이스 특징)
#     """
#     if bgr is None:
#         return None
#     bgr = cv2.resize(bgr, size)
#     img = cv2.GaussianBlur(bgr, (3,3), 0)
#     img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     if img.dtype != np.uint8:
#         img = img.astype(np.uint8)

#     clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8,8))
#     img = clahe.apply(img)

#     img = img[..., None]            # (H,W,1)
#     img = np.repeat(img, 3, axis=2) # (H,W,3)
#     img = img.astype(np.float32) / 255.0
#     return img

# # ====== (기존 기능 유지) 단일 이미지용 전처리 래퍼 ======
# def aggr_img_process(image_bgr_or_path):
#     """
#     기존 인터페이스 유지: 입력이 경로이든 BGR이든 받아서
#     학습과 동일 전처리를 수행하고 (1,224,224,3) 배치를 반환.
#     """
#     if isinstance(image_bgr_or_path, str):
#         image = load_image_unicode(image_bgr_or_path)
#     else:
#         image = image_bgr_or_path
#     if image is None:
#         return None
#     img = preprocess_like_train_from_bgr(image)
#     if img is None:
#         return None
#     return np.expand_dims(img, axis=0)  # (1,224,224,3)

# # ====== Grad-CAM ======
# def get_gradcam_heatmap(model, img_batch, class_index, layer_name='block5_conv3'):
#     """
#     model: 전체 분류 모델 (VGG16 백본 포함)
#     img_batch: (N,224,224,3) float32 [0,1]
#     class_index: 관심 클래스 인덱스
#     """
#     vgg = model.get_layer("vgg16")
#     target_layer = vgg.get_layer(layer_name)

#     # 전체 모델 입력 + (타깃 레이어, 최종 출력)
#     grad_model = tf.keras.models.Model(
#         inputs=model.input,
#         outputs=[target_layer.output, model.output]
#     )

#     with tf.GradientTape() as tape:
#         conv_out, preds = grad_model(img_batch)  # conv_out: (N,H,W,C)
#         loss = preds[:, class_index]

#     grads = tape.gradient(loss, conv_out)              # (N,H,W,C)
#     pooled_grads = tf.reduce_mean(grads, axis=(0,1,2)) # (C,)
#     conv_out = conv_out[0]                             # (H,W,C)

#     heatmap = tf.reduce_sum(pooled_grads * conv_out, axis=-1).numpy()  # (H,W)
#     heatmap = np.maximum(heatmap, 0)
#     if heatmap.max() > 0:
#         heatmap = heatmap / heatmap.max()
#     heatmap = (heatmap * 255).astype(np.uint8)
#     return heatmap

# def overlay_and_save(src_bgr, heatmap, out_path):
#     hm = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
#     hm = cv2.resize(hm, (src_bgr.shape[1], src_bgr.shape[0]))
#     out = cv2.addWeighted(src_bgr, 0.6, hm, 0.4, 0)
#     os.makedirs(os.path.dirname(out_path), exist_ok=True)
#     cv2.imwrite(out_path, out)

# # ====== 라벨 매핑 ======
# with open(CLASS_JSON, "r", encoding="utf-8") as f:
#     cls2idx = json.load(f)
# idx2cls = {v: k for k, v in cls2idx.items()}  # index -> label

# # ====== 모델 로드 & 워밍업 ======
# volume_model = tf.keras.models.load_model(MODEL_PATH)
# warm = np.zeros((1,224,224,3), dtype=np.float32)
# _ = volume_model.predict(warm, verbose=0)
# print("-Model loading Done-")

# # ====== 평가 루프 ======
# img_list = list_images(IMG_DIR)
# right = wrong = 0

# for img_path in tqdm.tqdm(img_list):
#     # 기존 보조 유틸 호출 (yolo_img 원본 복사)
#     _, yolo_img = img_process(img_path)
#     if yolo_img is None:
#         with open(WRONG_LOG, "a", encoding="cp949") as f:
#             f.write(f"{img_path}\tLoad Fail\n")
#         continue

#     label = os.path.basename(os.path.dirname(img_path))  # GT 라벨

#     # --- 입력 준비: YOLO crop 사용 여부 ---
#     if USE_YOLO_CROP and cropper is not None:
#         # cropper.crop_objects는 사용자 환경에 따라 반환 타입이 다를 수 있어
#         # 여기서는 list of BGR crops를 기대하고 처리
#         try:
#             crops = cropper.crop_objects(yolo_img)  # List[np.ndarray(BGR)]
#         except Exception as e:
#             print("[YOLO crop] failed:", e)
#             crops = []

#         if not crops:
#             # crop 실패 시 전체 이미지로 대체 (기존 로직 유지 방향)
#             x_batch = aggr_img_process(yolo_img)  # (1,224,224,3)
#             crop_vis_list = [yolo_img]            # 저장용 시각화 원본
#         else:
#             # 여러 crop 배치 구성
#             proc_list = []
#             crop_vis_list = []
#             for c in crops:
#                 proc = preprocess_like_train_from_bgr(c)
#                 if proc is not None:
#                     proc_list.append(proc)
#                     crop_vis_list.append(c)
#             if not proc_list:
#                 x_batch = aggr_img_process(yolo_img)
#                 crop_vis_list = [yolo_img]
#             else:
#                 x_batch = np.stack(proc_list, axis=0)  # (N,224,224,3)
#     else:
#         # YOLO crop 미사용: 전체 이미지 1장 배치
#         x_batch = aggr_img_process(yolo_img)  # (1,224,224,3)
#         crop_vis_list = [yolo_img]

#     if x_batch is None:
#         with open(WRONG_LOG, "a", encoding="cp949") as f:
#             f.write(f"{img_path}\tPreprocess None\n")
#         continue

#     # --- 예측 ---
#     t0 = time.time()
#     predictions = volume_model.predict(x_batch, verbose=0)  # (N,C)
#     pred_time_list.append(time.time() - t0)

#     # 배치에서 최고 확률 crop 1개만 대표 판단
#     pred_idx_each = np.argmax(predictions, axis=1)  # (N,)
#     conf_each = predictions[np.arange(len(predictions)), pred_idx_each]
#     best_i = int(np.argmax(conf_each))
#     best_idx = int(pred_idx_each[best_i])
#     aggr_result = idx2cls[best_idx]
#     confidence = float(conf_each[best_i])

#     # 전체 클래스 분포(대표 crop 기준)
#     confidence_list = {idx2cls[i]: f"{predictions[best_i, i]*100:.2f}%"
#                        for i in range(predictions.shape[1])}

#     # --- 정오판정, 로깅/저장 ---
#     is_correct = (label == aggr_result)
#     if is_correct:
#         right += 1
#         # (원하면 정답도 Grad-CAM 저장해보려면 아래 함수 호출)
#         # pass
#     else:
#         wrong += 1
#         # 오답 로그
#         try:
#             with open(WRONG_LOG, "a", encoding="cp949") as f:
#                 f.write(f"{img_path}\tlabel:{label}\tPred:{aggr_result} ({confidence*100:.2f}%)\tAll:{confidence_list}\n")
#         except Exception:
#             pass

#         # 원본 저장
#         cv2.imwrite(os.path.join(OUT_ORIGINAL, os.path.basename(img_path)), yolo_img)

#         # 전처리된 대표 입력 저장(디버깅용)
#         proc_rgb = (x_batch[best_i] * 255).astype(np.uint8)     # RGB
#         proc_bgr = cv2.cvtColor(proc_rgb, cv2.COLOR_RGB2BGR)
#         cv2.imwrite(os.path.join(OUT_PROC, os.path.basename(img_path)), proc_bgr)

#         # Grad-CAM (대표 crop 기준)
#         try:
#             heat = get_gradcam_heatmap(volume_model, x_batch[best_i:best_i+1], best_idx, layer_name="block5_conv3")
#             # 합성은 원본 전체(yolo_img) 위에 하거나, crop 위에 하거나 선택 가능
#             # 여기서는 전체 원본 위에 합성
#             overlay_and_save(yolo_img, heat, os.path.join(OUT_GRADCAM, os.path.basename(img_path)))
#         except Exception as e:
#             print("[GradCAM] fail:", e)
#             traceback.print_exc()

#     acc = right / (right + wrong) * 100
#     print(f"label:{label} | Pred:{aggr_result} ({confidence*100:.2f}%) | "
#           f"{'O' if is_correct else 'X'} | Acc:{acc:.2f}%")

# # ====== 결과 요약 ======
# print("\n=== Result ===")
# print(f"Total: {len(img_list)}")
# print(f"Right: {right}")
# print(f"Wrong: {wrong}")
# print(f"Acc:   {right/(right+wrong)*100:.2f}%")

# if pred_time_list:
#     avg_ms = np.mean(pred_time_list) * 1000.0
#     p95_ms = np.percentile(pred_time_list, 95) * 1000.0
#     print(f"Latency: avg {avg_ms:.2f} ms | p95 {p95_ms:.2f} ms")
