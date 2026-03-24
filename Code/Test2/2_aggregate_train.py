import tensorflow as tf
from keras.preprocessing.image import ImageDataGenerator
from keras import layers, models
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.applications import VGG16
import cv2
import numpy as np
import datetime
import os

# 데이터 경로
train_dir = r'Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\data\aggr\aggr_datasets_241104_to_241204\train'  # 훈련 데이터가 있는 폴더 경로
validation_dir = r'Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\data\aggr\aggr_datasets_241104_to_241204\val'  # 검증 데이터가 있는 폴더 경로
model_name = f"241213_aggr"
num_class = len(os.listdir(train_dir))
print(f"class: {os.listdir(train_dir)}, {num_class}개")

today = datetime.datetime.now().strftime("%y%m%d")

output_dir = os.path.join("train_outputs/aggr", today)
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

    return img[0]  # (224, 224, 3) 형태로 반환

train_datagen = ImageDataGenerator(
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    preprocessing_function=preprocessing_image  # 전처리 함수 추가
)


validation_datagen = ImageDataGenerator(
    preprocessing_function=preprocessing_image  # 전처리 함수 추가
    )

# 이미지 제너레이터 생성
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),  # 이미지 크기 조정
    batch_size=64,
    class_mode='categorical'  # 다중 클래스 분류
)

validation_generator = validation_datagen.flow_from_directory(
    validation_dir,
    target_size=(224, 224),
    batch_size=64,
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
learning_rate = 0.0001  # 원하는 학습률 값으로 설정
optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

# 모델 컴파일
model.compile(loss='categorical_crossentropy',
              optimizer=optimizer,
              metrics=['accuracy'])


# if os.path.exists('models/aggr_clsf.h5'):
#     model = tf.keras.models.load_model('models/aggr_clsf.h5')

# 콜백 설정
early_stopping = EarlyStopping(monitor='val_loss', patience=200, restore_best_weights=True)
model_checkpoint = ModelCheckpoint(f'{output_dir}/best_{model_name}.h5', save_best_only=True, monitor='val_loss')

# 모델 훈련
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // validation_generator.batch_size,
    epochs=1000,
    callbacks=[early_stopping, model_checkpoint]  # 콜백 추가
)

# 모델 저장 (최종 모델)
model.save(f'{output_dir}/{model_name}.h5')

# 241204수 ['empty', '25mm', 'cover', 'sand'] 4개로 나옴