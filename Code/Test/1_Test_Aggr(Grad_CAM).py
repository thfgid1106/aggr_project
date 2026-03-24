'''
Grad_CAM 기능 추가
'''
import copy
import os
import tensorflow as tf
import tqdm
import numpy as np
import cv2
# 한글 경로도 지원되도록 설정
import locale
from keras.utils import load_img
from keras.utils import img_to_array
import sys
sys.path.append(r"D:\HS\Project\2025\Asia_dump\Code")
from Crop.yolo_cropper import ObjectCropper

from sklearn.metrics import classification_report, confusion_matrix

y_true = []
y_pred = []

if sys.platform == "win32":
    locale.setlocale(locale.LC_CTYPE, "ko_KR.UTF-8")

img_dir = r"C:\Users\thfgi\Desktop\test"
wrong_path = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\aggr\SJ\wrong_data_aggr.txt"

# 이미지 crop 시 주석 해제하여 사용
cropper = ObjectCropper(model_path=r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\cargo\251031(asia+nyj+hl)\weights\251031_crop_best(asia+nyj+hl).pt")  # YOLOv8 적재함 Crop 모델

aggr_labels = ['25mm', 'cover', 'empty', 'sand'] #asia 사용 시
# aggr_labels = ['other', 'pow'] # halla 사용 시
# aggr_labels = ['bm', 'ga', 'ms', 'pa'] # 남양주 사용 시
# aggr_labels = ['cover', 'empty', 'pow', 'stone', 'unknown'] # 한라 new class
aggr_model = tf.keras.models.load_model(r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\aggr\260106\best_260106_aggr_asia.h5") # 골재 분류 모델 

# # Grad-CAM에서 사용할 레이어 확인용
# vgg_layer = aggr_model.get_layer('vgg16')
# for layer in vgg_layer.layers:
#     print(layer.name)

# 골재 분류 후 적재량 체크 모델 추가 예정
value_model = None

init_image = r"D:\HS\Project\2025\Asia_dump\Code\models\init_image.jpg" 
print("-Model Init Start-")

try:
    img = load_img(init_image, target_size=(224, 224))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    cropper.crop_objects(init_image)  # crop 시 주석 해제
    aggr_model.predict(img_array, verbose=0)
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

    # 2. gray scale
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. CLAHE (이미지를 작은 영역으로 나누어 각 영역에서 히스토그램 평활화를 적용)
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)  # 8비트로 변환
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(10, 10))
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
        cropped_dir = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\aggr\asia\image_processed_aggr"
        os.makedirs(cropped_dir, exist_ok=True)
        cropped_img_path = f"{cropped_dir}/{os.path.basename(img_path)}.jpg"
        cv2.imwrite(cropped_img_path, obj_uint8)

        # Grad-CAM 저장
        output_dir = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\aggr\asia\gradcam_aggr"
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
    cropped_objects = cropper.crop_objects(yolo_img)  # crop 사용 시 주석 해제
    cropped_objects = aggr_img_process(cropped_objects) # crop 사용 시 인자 cropped_objects로 변경

    if cropped_objects is None:
        with open(f"{wrong_path}", "a", encoding="cp949") as f:
            f.write(f"{img_path}\tCrop None\n")
        continue

    # aggr 검출
    predictions2 = aggr_model.predict(cropped_objects, verbose=False) # 확률값 출력
    predicted_class2 = np.argmax(predictions2, axis=1) # 가장 높은 확률을 가진 클래스 인덱스 반환
    aggr_result = aggr_labels[predicted_class2[0]] # 예측 클래스 라벨

    y_true.append(label)
    y_pred.append(aggr_result)    

    confidence_list = {aggr_labels[i] : f"{predictions2[0][i]*100:.2f}%" for i in range(len(aggr_labels))}

    confidence = predictions2[0][predicted_class2[0]] # 예측 클래스 확률값

    if label == aggr_result:
        answer = True
        right += 1
        # process_misclassified_image(img_path, aggr_model, cropped_objects, label, aggr_result, predictions2, aggr_labels) # 올바른 예측도 확인하고 싶을 떄 해제
    else:
        answer = False
        wrong += 1
        try:
            with open(f"{wrong_path}", "a", encoding="cp949") as f:
                f.write(f"{img_path}\tlabel: {label}\tPred: {aggr_result} ({confidence*100:.2f}%)\tAll: {confidence_list}\n")
        except Exception as e:
            pass
        original_path = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\aggr\asia\original_aggr"
        os.makedirs(original_path, exist_ok=True)
        cv2.imwrite(f"{original_path}/{os.path.basename(img_path)}", yolo_img)

        process_misclassified_image(img_path, aggr_model, cropped_objects, label, aggr_result, predictions2, aggr_labels)

    count += 1
    
    print(f"라벨: {label}, 예측: {aggr_result} ({confidence*100:.2f}%) => {answer} ({right}/{count} {right/count*100:0.2f}%)")
    print(f"전체 클래스 확률: {confidence_list}")

results = f"Total: {count}\nRight: {right}\nWrong: {wrong}\nAcc: {right/count*100:0.2f}%\n"
try:
    with open(f"{wrong_path}", "a", encoding="cp949") as f:
        f.write(results)
except Exception as e:
    pass
print(results)




# '''
# Grad-CAM + 성능평가(Precision / Recall / F1) 통합 테스트 코드
# '''
# import copy, os, sys, locale
# import tensorflow as tf
# import numpy as np
# import cv2
# import tqdm
# from sklearn.metrics import classification_report, confusion_matrix
# from keras.utils import load_img, img_to_array

# sys.path.append(r"D:\HS\Project\2025\Asia_dump\Code")
# from Crop.yolo_cropper import ObjectCropper

# if sys.platform == "win32":
#     locale.setlocale(locale.LC_CTYPE, "ko_KR.UTF-8")

# # ===================== 경로 설정 =====================
# img_dir = r"D:\HS\Project\2025\Asia_dump\Code_nyj\data\aggr\split\251205\test"
# output_root = r"D:\HS\Project\2025\Asia_dump\Code_nyj\Test_output"

# wrong_path = os.path.join(output_root, "wrong_data_aggr.txt")
# os.makedirs(output_root, exist_ok=True)

# # ===================== 모델 로드 =====================
# cropper = ObjectCropper(
#     model_path=r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\cargo\251031(asia+nyj+hl)\weights\251031_crop_best(asia+nyj+hl).pt"
# )

# aggr_labels = ['bm', 'ga', 'ms', 'pa'] # 남양주 사용 시

# aggr_model = tf.keras.models.load_model(
#     r"D:\HS\Project\2025\Asia_dump\Code_nyj\train_outputs\aggr\251209\best_251209_aggr_nyj.h5"
# )

# # ===================== 성능 평가용 리스트 =====================
# y_true = []
# y_pred = []

# # ===================== 유틸 함수 =====================
# def load_image(img_path):
#     with open(img_path, "rb") as f:
#         file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
#         return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

# def aggr_img_process(image):
#     if image is None:
#         return None

#     image = cv2.resize(image, (224, 224))
#     img = cv2.GaussianBlur(image, (3, 3), 0)
#     img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     if img.dtype != np.uint8:
#         img = img.astype(np.uint8)

#     clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(10, 10))
#     img = clahe.apply(img)

#     img = np.expand_dims(img, axis=(0, -1))
#     img = np.concatenate([img] * 3, axis=-1)
#     img = img.astype(np.float32) / 255.0
#     return img

# # ===================== Grad-CAM =====================
# def get_gradcam_heatmap(model, img_array, class_index, layer_name='block5_conv3'):
#     vgg16 = model.get_layer("vgg16")
#     target_layer = vgg16.get_layer(layer_name)

#     grad_model = tf.keras.models.Model(
#         inputs=vgg16.input,
#         outputs=[target_layer.output, vgg16.output]
#     )

#     with tf.GradientTape() as tape:
#         conv_out, preds = grad_model(img_array)
#         loss = preds[:, class_index]

#     grads = tape.gradient(loss, conv_out)
#     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
#     heatmap = tf.reduce_mean(conv_out * pooled_grads, axis=-1)

#     heatmap = np.maximum(heatmap.numpy(), 0)
#     heatmap /= np.max(heatmap) if np.max(heatmap) != 0 else 1
#     heatmap = (heatmap * 255).astype(np.uint8)
#     return np.squeeze(heatmap)

# def save_gradcam_image(img, heatmap, save_path):
#     heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
#     heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
#     overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
#     cv2.imwrite(save_path, overlay)

# # ===================== 테스트 루프 =====================
# img_list = [
#     os.path.join(r, f)
#     for r, _, files in os.walk(img_dir)
#     for f in files if f.lower().endswith(('.jpg', '.png', '.jpeg'))
# ]

# right, wrong = 0, 0

# for img_path in tqdm.tqdm(img_list):
#     label = os.path.basename(os.path.dirname(img_path))  # GT
#     img = load_image(img_path)

#     cropped = cropper.crop_objects(img)
#     cropped = aggr_img_process(cropped)

#     if cropped is None:
#         continue

#     preds = aggr_model.predict(cropped, verbose=0)
#     pred_idx = np.argmax(preds, axis=1)[0]
#     pred_label = aggr_labels[pred_idx]
#     confidence = preds[0][pred_idx]

#     # ===== 성능 지표 수집 =====
#     y_true.append(label)
#     y_pred.append(pred_label)

#     if label == pred_label:
#         right += 1
#     else:
#         wrong += 1

#         # Grad-CAM 저장
#         heatmap = get_gradcam_heatmap(aggr_model, cropped, pred_idx)
#         save_dir = os.path.join(output_root, "gradcam")
#         os.makedirs(save_dir, exist_ok=True)
#         save_gradcam_image(img, heatmap, os.path.join(save_dir, os.path.basename(img_path)))

# # ===================== 결과 출력 =====================
# total = len(y_true)
# acc = right / total * 100

# print(f"\nTotal: {total}")
# print(f"Right: {right}")
# print(f"Wrong: {wrong}")
# print(f"Accuracy: {acc:.2f}%")

# print("\n=== Classification Report ===")
# report = classification_report(
#     y_true, y_pred,
#     labels=aggr_labels,
#     target_names=aggr_labels,
#     digits=3
# )
# print(report)

# cm = confusion_matrix(y_true, y_pred, labels=aggr_labels)
# print("\nConfusion Matrix\n", cm)



'''
- 학습 전처리와 완전 일치
- YOLO crop 결과 (list/ndarray/단일) 모두 대응
- 배치 예측 + 평균 앙상블
- 라벨 매핑(class_indices.json) 자동 로드
- Grad-CAM: 최종 클래스에 가장 기여한 crop 1장 저장
'''
# import os, sys, json, locale
# import numpy as np
# import cv2
# import tensorflow as tf
# import tqdm

# # ===== 경로 설정 =====
# BASE_CODE_DIR = r"D:\HS\Project\2025\Asia_dump\Code"
# sys.path.append(BASE_CODE_DIR)

# IMG_DIR = r"D:\HS\Project\2025\Asia_dump\Code\data\aggr\251113\split\test"
# RUN_DATE = "251113" # 일자 수정
# OUTPUT_ROOT = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\aggr\HL" #사업소별 경로 수정
# MODEL_DIR = fr"D:\HS\Project\2025\Asia_dump\Code\train_outputs\aggr\{RUN_DATE}" # 사업소별 경로 수정
# MODEL_PATH = os.path.join(MODEL_DIR, f"best_{RUN_DATE}_aggr.h5") # 사업소별 분류기명 수정
# CLASS_JSON = os.path.join(MODEL_DIR, "class_indices.json")
# WRONG_LOG = os.path.join(OUTPUT_ROOT, "wrong_data_aggr.txt")

# # ===== YOLO cropper =====
# from Crop.yolo_cropper import ObjectCropper
# CROPPER = ObjectCropper(
#     model_path=r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\cargo\251031(asia+nyj+hl)\weights\251031_crop_best(asia+nyj+hl).pt"
# )

# if sys.platform == "win32":
#     try:
#         locale.setlocale(locale.LC_CTYPE, "ko_KR.UTF-8")
#     except Exception:
#         pass

# # ===== 출력 디렉터리 =====
# for sub in ["original_aggr", "image_processed_aggr", "gradcam_aggr"]:
#     os.makedirs(os.path.join(OUTPUT_ROOT, sub), exist_ok=True)
# DIR_ORI = os.path.join(OUTPUT_ROOT, "original_aggr")
# DIR_PROC = os.path.join(OUTPUT_ROOT, "image_processed_aggr")
# DIR_CAM = os.path.join(OUTPUT_ROOT, "gradcam_aggr")

# # ===== 유틸 =====
# def load_image_ko(path):
#     try:
#         with open(path, "rb") as f:
#             arr = np.asarray(bytearray(f.read()), dtype=np.uint8)
#         return cv2.imdecode(arr, cv2.IMREAD_COLOR)
#     except:
#         return None

# def list_images(root):
#     EXTS = (".jpg", ".jpeg", ".png", ".bmp")
#     return [os.path.join(r, f) for r, _, files in os.walk(root) for f in files if f.lower().endswith(EXTS)]

# def to_bgr_uint8(img):
#     if img is None: return None
#     arr = img
#     if arr.dtype != np.uint8:
#         arr = arr.astype(np.float32)
#         mx = float(np.max(arr)) if arr.size else 1.0
#         if mx <= 1.0: arr *= 255.0
#         arr = np.clip(arr, 0, 255).astype(np.uint8)
#     if arr.ndim == 2:
#         arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
#     elif arr.ndim == 3:
#         c = arr.shape[2]
#         if c == 1:
#             arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
#         elif c == 4:
#             arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
#         elif c > 3:
#             arr = arr[:, :, :3]
#     else:
#         return None
#     return arr

# def preprocessing_image(image_any):
#     bgr = to_bgr_uint8(image_any)
#     if bgr is None: return None
#     img = cv2.resize(bgr, (224, 224))
#     img = cv2.GaussianBlur(img, (3, 3), 0)
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     clahe = cv2.createCLAHE(clipLimit=3, tileGridSize=(8, 8))
#     gray = clahe.apply(gray)
#     gray = np.expand_dims(gray, axis=-1)
#     x = np.concatenate([gray]*3, axis=-1)
#     x = x.astype(np.float32) / 255.0
#     return x

# def preprocess_batch(images_any):
#     arrs = [preprocessing_image(im) for im in images_any if im is not None]
#     return np.stack(arrs, axis=0) if len(arrs) > 0 else None

# # ===== 라벨 자동 매핑 =====
# with open(CLASS_JSON, "r", encoding="utf-8") as f:
#     class_indices = json.load(f)
# idx2label = {v:k for k,v in class_indices.items()}
# label_order = [idx2label[i] for i in range(len(idx2label))]

# # ===== 모델 로드 =====
# print("YOLO 모델 로딩 완료")
# print("- Model Init Start -")
# aggr_model = tf.keras.models.load_model(MODEL_PATH)
# aggr_model.predict(np.zeros((1,224,224,3), dtype=np.float32), verbose=0)
# print("- Model Loading Done -")

# # ===== Grad-CAM =====
# def get_gradcam_heatmap(model, img_array, class_index, layer_name='block5_conv3'):
#     vgg = model.get_layer("vgg16")
#     target = vgg.get_layer(layer_name)
#     grad_model = tf.keras.models.Model(
#         inputs=vgg.input,
#         outputs=[target.output, vgg.output]
#     )

#     with tf.GradientTape() as tape:
#         conv_out, preds = grad_model(img_array)   # conv_out: (1, H, W, C)
#         loss = preds[:, class_index]

#     grads = tape.gradient(loss, conv_out)         # (1, H, W, C)
#     pooled = tf.reduce_mean(grads, axis=(0, 1, 2))  # (C,)
#     heat = tf.reduce_mean(tf.multiply(pooled, conv_out), axis=-1).numpy()  # (1, H, W) 예상

#     # 음수 제거
#     heat = np.maximum(heat, 0)

#     # (1, H, W) → (H, W)
#     if heat.ndim == 3 and heat.shape[0] == 1:
#         heat = heat[0]
#     elif heat.ndim == 3 and heat.shape[-1] == 1:
#         heat = heat[..., 0]

#     # 정규화 후 uint8 변환
#     mx = np.max(heat)
#     if mx > 0:
#         heat = heat / mx
#     heat = (heat * 255).astype(np.uint8)

#     return heat

# def save_gradcam_overlay(src_bgr, heatmap, out_path):
#     heatmap = cv2.resize(heatmap, (src_bgr.shape[1], src_bgr.shape[0]))
#     hmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
#     over = cv2.addWeighted(src_bgr, 0.6, hmap, 0.4, 0)
#     cv2.imwrite(out_path, over)

# # ===== 평가 루프 =====
# imgs = list_images(IMG_DIR)
# total = right = wrong = 0
# open(WRONG_LOG, "w").close()

# for p in tqdm.tqdm(imgs):
#     total += 1
#     y_true = os.path.basename(os.path.dirname(p))
#     frame = load_image_ko(p)
#     if frame is None:
#         continue

#     # === YOLO crop 사용 시 ===
#     # crops = CROPPER.crop_objects(frame)
#     # if isinstance(crops, np.ndarray):
#     #     crops = [crops] if crops.ndim == 3 else []
#     # elif isinstance(crops, (list, tuple)):
#     #     crops = list(crops)
#     # else:
#     #     crops = []

#     # if crops is None or len(crops) == 0: # crop 실패 시 스킵
#     #     print(f"{os.path.basename(p)} - Crop Fail")
#     #     with open(WRONG_LOG, "a", encoding="cp949") as f:
#     #         f.write(f"{p}\tCropFail\n")
#     #     continue

#     # # === 원본 사용 시 ===
#     crops = [frame]

#     # === 예측 ===
#     batch = preprocess_batch(crops)
#     if batch is None:
#         with open(WRONG_LOG, "a", encoding="cp949") as f:
#             f.write(f"{p}\tPreprocessFail\n")
#         continue

#     probs = aggr_model.predict(batch, verbose=0)
#     mean_probs = np.mean(probs, axis=0)
#     pred_idx = int(np.argmax(mean_probs))
#     y_pred = idx2label[pred_idx]
#     conf = float(mean_probs[pred_idx])

#     prob_dict = {label_order[i]: f"{mean_probs[i]*100:.2f}%" for i in range(len(mean_probs))}
#     ok = (y_true == y_pred)

#     if ok:
#         right += 1
#     else:
#         wrong += 1
#         cv2.imwrite(os.path.join(DIR_ORI, os.path.basename(p)), frame)
#         with open(WRONG_LOG, "a", encoding="cp949") as f:
#             f.write(f"{p}\tlabel:{y_true}\tpred:{y_pred} ({conf*100:.2f}%)\tAll:{prob_dict}\n")

#         # Grad-CAM
#         best_i = int(np.argmax(probs[:, pred_idx]))
#         # best_crop = crops[best_i] # crop 사용 시
#         best_crop = frame  # 원본 사용 시
#         best_x = preprocessing_image(best_crop)
#         if best_x is not None:
#             heat = get_gradcam_heatmap(aggr_model, best_x[None,...], pred_idx)
#             cv2.imwrite(os.path.join(DIR_PROC, os.path.basename(p)), (best_x*255).astype(np.uint8)[:,:,::-1])
#             save_gradcam_overlay(to_bgr_uint8(best_crop), heat, os.path.join(DIR_CAM, os.path.basename(p)))

#     print(f"[{total}] label:{y_true} | Pred:{y_pred} ({conf*100:.2f}%) | Acc:{right/total*100:.2f}%")

# # ===== 결과 요약 =====
# acc = right / max(total,1) * 100
# summary = f"Total:{total}\nRight:{right}\nWrong:{wrong}\nAcc:{acc:.2f}%\n"
# print(summary)
# with open(WRONG_LOG, "a", encoding="cp949") as f:
#     f.write(summary)