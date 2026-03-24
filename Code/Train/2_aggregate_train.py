import tensorflow as tf
from keras.preprocessing.image import ImageDataGenerator
from keras import layers, models
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from keras.applications import VGG16
import cv2
import numpy as np
import datetime, os, json, glob

''' ver1
기존 코드
'''

# 데이터 경로
train_dir = r'D:\HS\Project\2025\Asia_dump\Code\data\HL\aggr\260303\split\train_aug'  
validation_dir = r'D:\HS\Project\2025\Asia_dump\Code\data\HL\aggr\260303\split\val'
num_class = len(os.listdir(train_dir))
print(f"class: {os.listdir(train_dir)}, {num_class}개")

today = datetime.datetime.now().strftime("%y%m%d")
model_name = f"{today}_aggr_HL" # 사업소별 파일명 수정

output_dir = os.path.join(r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\aggr_HL", today) # 사업소별 경로 수정
os.makedirs(output_dir, exist_ok=True)

def preprocessing_image(image):
    # 이미지가 NumPy 배열인지 확인
    if isinstance(image, str):
        image = cv2.imread(image)
    # 이미지 크기 조정
    image = cv2.resize(image, (224, 224))

    # 1. 노이즈 제거
    img = cv2.GaussianBlur(image, (3, 3), 0)

    # 2. gray scale
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. CLAHE (이미지를 작은 영역으로 나누어 각 영역에서 히스토그램 평활화 적용)
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)  # 8비트로 변환
    clahe = cv2.createCLAHE(clipLimit=3, tileGridSize=(8, 8))
    img = clahe.apply(img)

    # 차원 추가 및 정규화
    img = np.expand_dims(img, axis=0)  # 첫 번째 차원에 크기를 추가하여 배치 차원을 만듦 → (1, 224, 224), 1은 이미지의 배치 크기를 의미
    img = np.expand_dims(img, axis=-1)  # 마지막 차원에 차원을 추가 → (1, 224, 224, 1) 형태, 마지막 차원은 이미지의 채널 수, 처음에는 흑백 이미지로 가정하고 1개의 채널을 추가
    img = np.concatenate([img] * 3, axis=-1)  # 이미지의 채널을 3개로 복사 → (1, 224, 224, 3) 형태가 되어 RGB 색상으로 변환
    img = img.astype(np.float32)
    img /= 255.0  # 정규화

    return img[0]  # (224, 224, 3) 형태로 반환

train_datagen = ImageDataGenerator(
    # rotation_range=40,
    width_shift_range=0.2, # 이미지의 너비 방향으로 최대 ±20% 이동
    height_shift_range=0.2, # 높이 방향으로
    shear_range=0.2, # 전단 변환 최대 20% (이미지의 한쪽 방향을 기울여 찌그러뜨리는 변환)
    # zoom_range=0.2,
    horizontal_flip=False,
    fill_mode='nearest', # 변형으로 인해 생긴 빈 픽셀을 가장 가까운 픽셀 값으로 채움
    preprocessing_function=preprocessing_image  
)

validation_datagen = ImageDataGenerator(
    preprocessing_function=preprocessing_image  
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

# Vgg 모델
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model = models.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(512, activation='relu'),
    layers.Dense(num_class, activation='softmax')  # 아웃풋 클래스 자동 맞추기
])

# 학습률 설정
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001 )

# 모델 컴파일
model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

# 콜백 설정
early_stopping = EarlyStopping(monitor='val_loss', patience=40, restore_best_weights=True)
model_checkpoint = ModelCheckpoint(f'{output_dir}/best_{model_name}.h5', save_best_only=True, monitor='val_loss')

# 모델 훈련
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // validation_generator.batch_size,
    epochs=300,
    callbacks=[early_stopping, model_checkpoint] 
)

model.save(f'{output_dir}/{model_name}.h5')

# 클래스 매핑 저장(추론 시 필요)
with open(os.path.join(output_dir, "class_indices.json"), "w", encoding="utf-8") as f:
    json.dump(train_generator.class_indices, f, ensure_ascii=False, indent=2)

''' ver2
- 전처리 방식 변경 (preprocess_input)
- 모델 구성 변경
'''
# from keras.applications.vgg16 import preprocess_input

# # 데이터 경로
# train_dir = r'D:\HS\Project\2025\Asia_dump\Code\data\HL\aggr\250923\split\train'  
# validation_dir = r'D:\HS\Project\2025\Asia_dump\Code\data\HL\aggr\250923\split\val'

# num_class = len(os.listdir(train_dir))
# print(f"class: {os.listdir(train_dir)}, {num_class}개")

# today = datetime.datetime.now().strftime("%y%m%d")
# model_name = f"{today}_aggr_hl" # 사업소별 분류기명 수정

# output_dir = os.path.join(r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\aggr_HL", today) #사업소별 경로 수정
# os.makedirs(output_dir, exist_ok=True)

# train_datagen = ImageDataGenerator(
#     rotation_range=20,
#     width_shift_range=0.2, # 이미지의 너비 방향으로 최대 ±20% 이동
#     height_shift_range=0.2, # 높이 방향으로
#     shear_range=0.2, # 전단 변환 최대 20% (이미지의 한쪽 방향을 기울여 찌그러뜨리는 변환)
#     zoom_range=0.2,
#     horizontal_flip=False,
#     fill_mode='nearest', # 변형으로 인해 생긴 빈 픽셀을 가장 가까운 픽셀 값으로 채움
#     preprocessing_function=preprocess_input   
# )

# validation_datagen = ImageDataGenerator(
#     preprocessing_function=preprocess_input  
# )

# # 이미지 제너레이터 생성
# train_generator = train_datagen.flow_from_directory(
#     train_dir,
#     target_size=(224, 224), 
#     batch_size=32,
#     class_mode='categorical'  # 다중 클래스 분류
# )
# print(train_generator.class_indices)  # 인덱스 확인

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
#     layers.BatchNormalization(),                 # Dense 후 정규화 (학습 안정화 및 일반화)
#     layers.Dropout(0.4),                         # 과적합 방지 핵심    
#     layers.Dense(num_class, activation='softmax')  # 아웃풋 클래스 자동 맞추기
# ])

# optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)

# # 모델 컴파일
# model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

# # 콜백 설정
# early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
# model_checkpoint = ModelCheckpoint(f'{output_dir}/best_{model_name}.h5', save_best_only=True, monitor='val_loss')
# reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, cooldown=2, min_lr=1e-6, verbose=1)

# # 모델 훈련
# history = model.fit(
#     train_generator,
#     steps_per_epoch= len(train_generator),
#     validation_data=validation_generator,
#     validation_steps=len(validation_generator),
#     epochs=300,
#     callbacks=[early_stopping, model_checkpoint, reduce_lr]
# )

# # 모델 저장 (최종 모델)
# model.save(f'{output_dir}/{model_name}.h5')

# # 클래스 매핑 저장(추론 시 필수)
# with open(os.path.join(output_dir, "class_indices.json"), "w", encoding="utf-8") as f:
#     json.dump(train_generator.class_indices, f, ensure_ascii=False, indent=2)