import cv2
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import tensorflow as tf
import os
import tqdm
# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from tensorflow.keras import layers, models
'''
미사용
'''

mode = "test" # test: predict, else 클래스 확인

# 테스트 폴더
# input_path = r"Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\data\aggr\aggr_datasets_241104_to_241204\test"
input_path = r"Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\data\test"
# 클래스 확인
train_dir = r'Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\촬영 사진\20241105\덤프 O\입차'

# 폴더만 분리
folder_path_list = [os.path.join(input_path, x) for x in os.listdir(input_path)]

input_model = r"train_outputs/aggr/241213/241213_aggr.h5"
# 모델 로드
model = tf.keras.models.load_model(input_model)

# class_labels = ['in', 'out']
class_labels = ["25mm", "cover", "empty", "sand"]
# class_labels = ["25mm 골재", "덮개", "비어있음(empty)", "부순모래"]
# class_labels = ['empty', '25mm', 'cover', 'sand']
# class_labels = ['비어있음(empty)', '25mm 골재', '덮개', '부순모래']

if mode == "test":
    def run_pred(img_path):
        # 테스트할 이미지 경로
        test_image_path = fr"{img_path}"  # 테스트할 이미지 경로

        # 이미지 불러오기 및 전처리
        img = image.load_img(test_image_path, target_size=(224, 224))  # 이미지 크기 조정
        img_array = image.img_to_array(img)  # 이미지를 배열로 변환

        # 1. 노이즈 제거
        img = cv2.GaussianBlur(img_array, (3, 3), 0)

        # 2. gray scale
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 3. 히스토그램 평활화
        if img.dtype != np.uint8:
            img = img.astype(np.uint8)  # 8비트로 변환
        img = cv2.equalizeHist(img)
        # 차원 추가 및 정규화
        img = np.expand_dims(img, axis=0)  # (1, 224, 224)
        img = np.expand_dims(img, axis=-1)  # (1, 224, 224, 1)
        img = np.concatenate([img] * 3, axis=-1)  # (1, 224, 224, 3)
        img = img.astype(np.float32)
        img /= 255.0  # 정규화

        # 예측
        try:
            predictions = model.predict(img)
            predicted_class = np.argmax(predictions, axis=1)
            predicted_label = class_labels[predicted_class[0]]
        except Exception as e:
            print(f"Error: {e}\t{img_path}")
            return f"Error"

        return predicted_label

    total_count = 0
    correct_count = 0
    wrong_count = 0

    TF = ""
    # 테스트
    for img_folder_path in tqdm.tqdm(folder_path_list):  # ['asia dump\\cover dmp', 'asia dump\\dmp', 'asia dump\\not dmp', 'asia dump\\road']
        label = os.path.basename(img_folder_path)
        img_list = os.listdir(img_folder_path)
        idx = 0
        for img_path in img_list:
            # 이미지 파일 확장자 체크
            image_full_path = os.path.join(img_folder_path, img_path)
            if not img_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                continue
            pred = run_pred(image_full_path)
            if pred.startswith("Error"):
                continue

            if label == pred:
                correct_count += 1
            else:
                wrong_count += 1
            total_count += 1

            print(f"label: {label}\tpred: {pred} =>\t{label==pred}({correct_count}/{total_count} || {correct_count/total_count*100:0.2f}%)")

    results_txt = f'''total:
    \t{total_count}개 중
    \tTrue: {correct_count}
    \tFalse: {wrong_count}
    \t인식률: {correct_count/total_count*100:0.2f}%
    '''
    print(results_txt)
    with open("aggr_results.txt", "w") as f:
        f.write(results_txt)

else:
    # 데이터 증강 및 이미지 전처리
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(224, 224),  # 이미지 크기 조정
        batch_size=32,
        class_mode='categorical'  # 다중 클래스 분류
    )

    # 클래스 이름 가져오기
    class_indices = train_generator.class_indices
    class_labels = list(class_indices.keys())
    print(class_labels)
