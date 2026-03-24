import tensorflow as tf
from keras.preprocessing.image import ImageDataGenerator
from keras import layers, models
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.applications import VGG16
import cv2
import numpy as np
import datetime
import os
import csv
'''적재함 부피 측정'''

# 데이터 경로
train_dir = r'D:\HS\Project\2025\Asia_dump\Code\data\HL\volume\251112\split\train'  
validation_dir = r'D:\HS\Project\2025\Asia_dump\Code\data\HL\volume\251112\split\val'

num_class = len(os.listdir(train_dir))
print(f"class: {os.listdir(train_dir)}, {num_class}개")

today = datetime.datetime.now().strftime("%y%m%d")
model_name = f"{today}_volume_HL"

output_dir = os.path.join(r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\volume_HL", today)
os.makedirs(output_dir, exist_ok=True)

def preprocessing_image(image):
    # 이미지가 NumPy 배열인지 확인
    if isinstance(image, str):
        image = cv2.imread(image)

    # 이미지 크기 조정
    # image = cv2.resize(image, (224, 224)) #제너레이터에서 리사이즈 함

    # 1. 노이즈 제거
    img = cv2.GaussianBlur(image, (3, 3), 0)

    # 2. gray scale (RGB 기준)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # 3. CLAHE (이미지를 작은 영역으로 나누어 각 영역에서 히스토그램 평활화를 적용)
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)  # 8비트로 변환
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8))
    img = clahe.apply(img)

    # 차원 추가 및 정규화
    img = img[..., None]              # (H,W,1)
    img = np.repeat(img, 3, axis=2)   # (H,W,3)
    img = img.astype(np.float32) / 255.0

    return img

train_datagen = ImageDataGenerator(
    rotation_range=40,
    width_shift_range=0.2, # 이미지의 너비 방향으로 최대 ±20% 이동
    height_shift_range=0.2, # 높이 방향으로
    shear_range=0.2, # 전단 변환 최대 20% (이미지의 한쪽 방향을 기울여 찌그러뜨리는 변환)
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest', # 변형으로 인해 생긴 빈 픽셀을 가장 가까운 픽셀 값으로 채움
    preprocessing_function=preprocessing_image  # 전처리 함수 추가
)

validation_datagen = ImageDataGenerator(
    preprocessing_function=preprocessing_image  # 전처리 함수 추가
)

# 이미지 제너레이터 생성
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),  # 이미지 크기 조정
    batch_size=32,
    class_mode='categorical'  # 다중 클래스 분류
)

validation_generator = validation_datagen.flow_from_directory(
    validation_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

# Vgg 모델 구성
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(), # Flatten 대신
    #layers.Flatten(),
    layers.Dense(512, activation='relu'),
    layers.Dense(num_class, activation='softmax')  # 아웃풋 클래스 자동 맞추기
])

# 학습률 설정
learning_rate = 0.0001  # 원하는 학습률 값으로 설정
optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

# 모델 컴파일
model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

# 콜백 설정
early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
model_checkpoint = ModelCheckpoint(f'{output_dir}/best_{model_name}.h5', save_best_only=True, monitor='val_loss')

# 모델 훈련
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=200,
    callbacks=[early_stopping, model_checkpoint]
)

import json
with open(os.path.join(output_dir, "class_indices.json"), "w", encoding="utf-8") as f:
    json.dump(train_generator.class_indices, f, ensure_ascii=False, indent=2)

# 모델 저장 (최종 모델)
model.save(f'{output_dir}/{model_name}.h5')

# import tensorflow as tf
# from keras.preprocessing.image import ImageDataGenerator
# from keras import layers, models
# from keras.callbacks import EarlyStopping, ModelCheckpoint
# from keras.applications import VGG16
# import cv2
# import numpy as np
# import datetime
# import os
# import csv

# from keras.applications.vgg16 import preprocess_input
# '''
# 전처리 방식 변경 (preprocess_input)
# '''

# # 데이터 경로
# train_dir = r'D:\HS\Project\2025\Asia_dump\Code\data\HL\volume\split\251017\train'  # 훈련 데이터(2_split_img_train_val_test 코드의 output 경로)가 있는 폴더 경로
# validation_dir = r'D:\HS\Project\2025\Asia_dump\Code\data\HL\volume\split\251017\val'  # 검증 데이터(2_split_img_train_val_test 코드의 output 경로)가 있는 폴더 경로

# num_class = len(os.listdir(train_dir))
# print(f"class: {os.listdir(train_dir)}, {num_class}개")

# today = datetime.datetime.now().strftime("%y%m%d")
# model_name = f"{today}_volume"

# output_dir = os.path.join(r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\volume_HL", today)
# os.makedirs(output_dir, exist_ok=True)

# train_datagen = ImageDataGenerator(
#     rotation_range=40,
#     width_shift_range=0.2, # 이미지의 너비 방향으로 최대 ±20% 이동
#     height_shift_range=0.2, # 높이 방향으로
#     shear_range=0.2, # 전단 변환 최대 20% (이미지의 한쪽 방향을 기울여 찌그러뜨리는 변환)
#     zoom_range=0.2,
#     horizontal_flip=True,
#     fill_mode='nearest', # 변형으로 인해 생긴 빈 픽셀을 가장 가까운 픽셀 값으로 채움
#     preprocessing_function=preprocess_input    # 전처리 함수 추가
# )

# validation_datagen = ImageDataGenerator(
#     preprocessing_function=preprocess_input    # 전처리 함수 추가
# )

# # 이미지 제너레이터 생성
# train_generator = train_datagen.flow_from_directory(
#     train_dir,
#     target_size=(224, 224),  # 이미지 크기 조정
#     batch_size=32,
#     class_mode='categorical'  # 다중 클래스 분류
# )

# validation_generator = validation_datagen.flow_from_directory(
#     validation_dir,
#     target_size=(224, 224),
#     batch_size=32,
#     class_mode='categorical'
# )

# # Vgg 모델 구성
# base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
# model = models.Sequential([
#     base_model,
#     layers.GlobalAveragePooling2D(), # Flatten 대신
#     #layers.Flatten(),
#     layers.Dense(512, activation='relu'),
#     layers.Dense(num_class, activation='softmax')  # 아웃풋 클래스 자동 맞추기
# ])

# # 학습률 설정
# learning_rate = 0.001  # 원하는 학습률 값으로 설정
# optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

# # 모델 컴파일
# model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

# # if os.path.exists('models/aggr_clsf.h5'):
# #     model = tf.keras.models.load_model('models/aggr_clsf.h5')

# # 콜백 설정
# # early_stopping = EarlyStopping(monitor='val_loss', patience=200, restore_best_weights=True)
# model_checkpoint = ModelCheckpoint(f'{output_dir}/best_{model_name}.h5', save_best_only=True, monitor='val_loss')

# # 모델 훈련
# history = model.fit(
#     train_generator,
#     steps_per_epoch=train_generator.samples // train_generator.batch_size,
#     validation_data=validation_generator,
#     validation_steps=validation_generator.samples // validation_generator.batch_size,
#     epochs=100,
#     callbacks=[model_checkpoint]  # 콜백 추가
# )

# # 모델 저장 (최종 모델)
# model.save(f'{output_dir}/{model_name}.h5')