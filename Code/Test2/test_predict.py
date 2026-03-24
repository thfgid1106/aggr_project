import numpy as np
from keras.preprocessing import image
import matplotlib.pyplot as plt
import tensorflow as tf
import os
import tqdm
# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from tensorflow.keras import layers, models

# 테스트 폴더
input_path = r"E:\project\code\aggregate\dump_notDump\asia_dump_241022\dump_car_type_clsf_datasets\test"

# 폴더만 분리
folder_path_list = [os.path.join(input_path, x) for x in os.listdir(input_path)]

# 모델 로드
model = tf.keras.models.load_model('best_dump_car_type_clsf_datasets_1024.h5')

def run_pred(img_path):
    # 테스트할 이미지 경로
    test_image_path = fr"{img_path}"  # 테스트할 이미지 경로

    # 이미지 불러오기 및 전처리
    img = image.load_img(test_image_path, target_size=(224, 224))  # 이미지 크기 조정
    img_array = image.img_to_array(img)  # 이미지를 배열로 변환
    img_array = np.expand_dims(img_array, axis=0)  # 차원 추가
    img_array /= 255.0  # 정규화

    # 예측
    try:
        predictions = model.predict(img_array)
        predicted_class = np.argmax(predictions, axis=1)

        class_labels = ['dump', 'not_dump']

        predicted_label = class_labels[predicted_class[0]]
    except Exception as e:
        print(f"오류: {e}")
        return "오류"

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

        if pred == "오류":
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
# with open("results2.txt", "w") as f:
#     f.write(results_txt)





# 클래스 확인
# train_dir = r'E:\project\code\aggregate\dump_notDump\asia_dump_datasets\train'
# # 데이터 증강 및 이미지 전처리
# train_datagen = ImageDataGenerator(
#     rescale=1./255,
#     rotation_range=40,
#     width_shift_range=0.2,
#     height_shift_range=0.2,
#     shear_range=0.2,
#     zoom_range=0.2,
#     horizontal_flip=True,
#     fill_mode='nearest'
# )
# train_generator = train_datagen.flow_from_directory(
#     train_dir,
#     target_size=(224, 224),  # 이미지 크기 조정
#     batch_size=32,
#     class_mode='categorical'  # 다중 클래스 분류
# )

# 클래스 이름 가져오기
# class_indices = train_generator.class_indices
# class_labels = list(class_indices.keys())