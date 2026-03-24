import copy
import os
import tensorflow as tf
import tqdm
import numpy as np
import cv2
from keras.utils import load_img
from keras.utils import img_to_array
# 한글 경로도 지원되도록 설정
import locale
import sys
sys.path.append(r"D:\HS\Project\2025\Asia_dump\Code")
from Crop.yolo_cropper import ObjectCropper

if sys.platform == "win32":
    locale.setlocale(locale.LC_CTYPE, "ko_KR.UTF-8")

img_dir = r"D:\HS\Project\2025\Asia_dump\Code\train_data\test"
wrong_path = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\wrong_images\wrong_data_aggr.txt"

# 이미지 crop 시 주석 해제하여 사용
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

    if image is None:
        return None
    
    image = cv2.resize(image, (224, 224))

    # 1. 노이즈 제거
    img = cv2.GaussianBlur(image, (3, 3), 0)

    # 2. 이미지 채널 수 확인 및 처리
    if len(img.shape) == 2:  # 1채널 (그레이스케일), ex)img.shape : (height, width)
        img = img
    elif len(img.shape) == 3 and img.shape[2] == 3:  # 3채널 (BGR), ex) img.shape : (height, width, 3)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Invalid image format")

    # 3. CLAHE (이미지를 작은 영역으로 나누어 각 영역에서 히스토그램 평활화를 적용)
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)  # 8비트로 변환
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(10, 10))
    img = clahe.apply(img)

    # 차원 추가 및 정규화
    img = np.expand_dims(img, axis=0)  # (1, 224, 224)
    img = np.expand_dims(img, axis=-1)  # (1, 224, 224, 1)
    img = np.concatenate([img] * 3, axis=-1)  # (1, 224, 224, 3)
    img = img.astype(np.float32)
    img /= 255.0  # 정규화

    return img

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
    cropped_objects = cropper.crop_objects(yolo_img)  # yolo
    cropped_objects = aggr_img_process(cropped_objects)

    if cropped_objects is None:
        with open(f"{wrong_path}", "a", encoding="cp949") as f:
            f.write(f"{img_path}\tCrop None\n")
        continue

    # aggr 검출
    predictions2 = aggr_model.predict(cropped_objects, verbose=False) # 각 클래스별 확률값을 출력 ex)[[0.1, 0.7, 0.1, 0.1]] , verbose=False: 진행 상태 출력 x
    predicted_class2 = np.argmax(predictions2, axis=1) # 가장 높은 확률을 가진 클래스의 인덱스 반환 ex) [1] → 0.7의 인덱스
    aggr_result = aggr_labels[predicted_class2[0]] # 해당 인덱스에 해당하는 클래스 라벨을 가져옴,  predicted_class2는 1개의 원소밖에 없음 따라서 predicted_class2[0]

    if label == aggr_result:
        answer = True
        right += 1
    else:
        answer = False
        wrong += 1
        try:
            with open(f"{wrong_path}", "a", encoding="cp949") as f:
                f.write(f"{img_path}\tlabel: {label}\tPred: {aggr_result}\n")
        except Exception as e:
            pass
        original_path = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\wrong_images\original_aggr"
        os.makedirs(original_path, exist_ok=True)
        cv2.imwrite(f"{original_path}/{os.path.basename(img_path)}", yolo_img)

    count += 1
    print(f"라벨: {label}, 적재: {aggr_result} => {answer} ({right}/{count} {right/count*100:0.2f}%)")

results = f'''Total: {count}
Right: {right}
Wrong: {wrong}
Acc: {right/count*100:0.2f}%'''
try:
    with open(f"{wrong_path}", "a", encoding="cp949") as f:
        f.write(results)
except Exception as e:
    pass
print(results)