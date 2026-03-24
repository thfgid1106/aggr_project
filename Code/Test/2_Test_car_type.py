# import tensorflow as tf
# import numpy as np
# import os
# import cv2
# from keras.preprocessing.image import ImageDataGenerator
# import sys

# # 한글 경로 지원을 위한 설정
# if sys.platform == "win32":
#     os.system("chcp 65001 > nul")

# # 테스트 데이터 경로 설정
# test_dir = r'C:\Users\thfgi\Desktop\HL\empty' # 테스트 데이터 경로
# model = tf.keras.models.load_model(r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\car_type\250226\best_250226_car_type_clsf.h5") # 모델 경로
# log_file = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\wrong_images\wrong_data_car_type.txt"
# wrong_image_dir = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\wrong_images\car_type"
# wrong_processed_dir = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\wrong_images\processed_dir"
# wrong_gradcam_dir = os.path.join(wrong_image_dir, "gradcam_car_type")
# original_image_dir = os.path.join(wrong_gradcam_dir, "original_car_type")

# # 테스트 데이터 전처리
# test_datagen = ImageDataGenerator(rescale=1./255)
# test_generator = test_datagen.flow_from_directory(
#     test_dir,
#     target_size=(224, 224),
#     batch_size=1,
#     class_mode='categorical',
#     shuffle=False
# )

# # 클래스 인덱스 매핑 가져오기
# class_indices = test_generator.class_indices
# class_labels = {v: k for k, v in class_indices.items()}

# # 예측 수행
# predictions = model.predict(test_generator, steps=test_generator.samples)
# predicted_classes = np.argmax(predictions, axis=1)

# # Grad-CAM을 위한 함수 정의
# def compute_gradcam(image, model, class_index, layer_name='block5_conv3'):
#     # VGG16 서브 모델 가져오기
#     vgg16_model = model.get_layer("vgg16")  # VGG16 부분 모델만 추출
#     target_layer = vgg16_model.get_layer(layer_name)  # Grad-CAM 대상 레이어

#     # 새로운 모델 생성
#     grad_model = tf.keras.models.Model(
#         inputs=vgg16_model.input, 
#         outputs=[target_layer.output, vgg16_model.output]
#     )
    
#     with tf.GradientTape() as tape:
#         conv_outputs, predictions = grad_model(np.expand_dims(image, axis=0))
#         loss = predictions[:, class_index]
    
#     grads = tape.gradient(loss, conv_outputs)[0]
#     pooled_grads = tf.reduce_mean(grads, axis=(0, 1))
    
#     heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_outputs[0]), axis=-1)
#     heatmap = np.maximum(heatmap, 0)
#     heatmap /= np.max(heatmap)
    
#     return heatmap

# # Grad-CAM 결과를 저장하는 함수
# def save_gradcam(image_path, gradcam_output, save_dir):
#     image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
#     image = cv2.resize(image, (224, 224))

#     # heatmap 크기를 image에 맞게 조정
#     heatmap = cv2.resize(gradcam_output, (image.shape[1], image.shape[0]))

#     # heatmap을 0~255로 변환 후 COLORMAP 적용 (uint8로 변환)
#     heatmap = np.uint8(255 * heatmap)
#     heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

#     # 두 이미지를 합성하기 위해 heatmap을 3채널로 맞춤
#     overlay = cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)

#     os.makedirs(save_dir, exist_ok=True)
#     save_path = os.path.join(save_dir, os.path.basename(image_path))
#     cv2.imencode('.jpg', overlay)[1].tofile(save_path)

# # 원본 이미지를 저장하는 함수
# def save_original_image(image_path, save_dir):
#     image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
#     os.makedirs(save_dir, exist_ok=True)
#     save_path = os.path.join(save_dir, os.path.basename(image_path))
#     cv2.imencode('.jpg', image)[1].tofile(save_path)

# # 예측 결과 비교 및 Grad-CAM 적용
# discrepancies = []
# correct = 0
# wrong = 0

# for i, (filename, true_class) in enumerate(zip(test_generator.filenames, test_generator.classes)):
#     predicted_class = predicted_classes[i]
#     true_label = class_labels[true_class]
#     predicted_label = class_labels[predicted_class]
#     file_path = os.path.normpath(os.path.join(test_dir, filename))
    
#     if not os.path.exists(file_path):
#         print(f"[경고] 파일이 존재하지 않음: {file_path}")
#         continue
    
#     probabilities = predictions[i]
#     probability_str = ', '.join([f"{class_labels[idx]}: {prob:.2%}" for idx, prob in enumerate(probabilities)])
#     log_message = f"{filename} | 라벨: {true_label}, 예측: {predicted_label} -> {'정답' if true_class == predicted_class else '오답'} | 확률: {probability_str}"
#     print(log_message)

#     if true_class != predicted_class:
#         wrong += 1
#         discrepancies.append(log_message + "\n")
        
#         # Grad-CAM 적용
#         image = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)
#         image = cv2.resize(image, (224, 224)) / 255.0
#         gradcam_output = compute_gradcam(image, model, predicted_class)
#         save_gradcam(file_path, gradcam_output, wrong_gradcam_dir)
#         save_original_image(file_path, original_image_dir)
#     else:
#         correct += 1
    
# accuracy = (correct / (correct + wrong)) * 100
# summary = f"Total: {correct + wrong}\nCorrect: {correct}\nWrong: {wrong}\nAccuracy: {accuracy:.2f}%\n"

# discrepancies.append(summary)
# with open(log_file, 'a', encoding='utf-8') as f:
#     f.writelines(discrepancies)

# print(summary)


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

img_dir = r"D:\HS\Project\2025\Asia_dump\Code\train_data\test_cat_type"
wrong_path = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\aggr\asia\car_type\wrong_data_in_out.txt"

# 이미지 crop 시 주석 해제하여 사용
cropper = ObjectCropper(model_path=r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\cargo\250805(asia+nyj+hl)\weights\250805_crop_best(asia+nyj+hl).pt")  # YOLOv8 적재함 Crop 모델

cartype_labels = ['dump', 'not_dump']
cartype_model = tf.keras.models.load_model(r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\car_type\250226\best_250226_car_type_clsf.h5") # car_type 모델

init_image = r"D:\HS\Project\2025\Asia_dump\Code\models\init_image.jpg" 
print("-Model Init Start-")

img = load_img(init_image, target_size=(224, 224))
img_array = img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array /= 255.0

try:
    # cropper.crop_objects(init_image)  # yolo
    cartype_model.predict(img_array, verbose=0)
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

    # 2. gray scale
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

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
        cropped_dir = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\aggr\asia\car_type\image_processed_inout"
        os.makedirs(cropped_dir, exist_ok=True)
        cropped_img_path = f"{cropped_dir}/{os.path.basename(img_path)}.jpg"
        cv2.imwrite(cropped_img_path, obj_uint8)

        # Grad-CAM 저장
        output_dir = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\aggr\asia\car_type\gradcam_inout"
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

    # 예측 결과 및 확률
    predictions2 = cartype_model.predict(cropped_objects, verbose=False)
    predicted_class2 = np.argmax(predictions2, axis=1)
    cartype_result = cartype_labels[predicted_class2[0]]
    confidence = predictions2[0][predicted_class2[0]]
    confidence_list = {cartype_labels[i]: f"{predictions2[0][i]*100:.2f}%" for i in range(len(cartype_labels))}

    if label == cartype_result:
        answer = True
        right += 1
    else:
        answer = False
        wrong += 1
        try:
            with open(wrong_path, "a", encoding="cp949") as f:
                f.write(
                    f"{img_path}\t" f"Label: {label}\t" f"Pred: {cartype_result} ({confidence*100:.2f}%)\t" f"All: {confidence_list}\n"
                )
        except Exception as e:
            pass
        original_path = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\aggr\asia\car_type\original_in_out"
        os.makedirs(original_path, exist_ok=True)
        cv2.imwrite(f"{original_path}/{os.path.basename(img_path)}", yolo_img)

        process_misclassified_image(img_path, cartype_model, cropped_objects, label, cartype_result, predictions2, cartype_labels)

    count += 1
    print(f"라벨: {label}, 적재: {cartype_result} ({confidence*100:.2f}%) => {answer} ({right}/{count} {right/count*100:0.2f}%)")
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