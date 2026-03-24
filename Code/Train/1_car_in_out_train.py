import datetime
import tensorflow as tf
from keras.preprocessing.image import ImageDataGenerator
from keras import layers, models
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.applications import VGG16
import os

# 데이터 경로
train_dir = r'Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\data\in_out\250526_in_out_datasets\train'  # 훈련 데이터가 있는 폴더 경로
validation_dir = r'Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\data\in_out\250526_in_out_datasets\val'  # 검증 데이터가 있는 폴더 경로

today = datetime.datetime.now().strftime("%y%m%d")

model_name = f"{today}_car_in_out"
output_dir = os.path.join(r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\in_out", today)
os.makedirs(output_dir, exist_ok=True)

num_class = len(os.listdir(train_dir))
print(f"class: {os.listdir(train_dir)}, {num_class}개")

train_datagen = ImageDataGenerator(
    rescale=1./255,  # 이미지 픽셀 값을 0과 1 사이로 정규화
    rotation_range=20,  # 이미지를 -40~40도 범위로 회전
    width_shift_range=0.2,  # 이미지의 수평 방향으로 최대 20% 이동
    height_shift_range=0.2,  # 이미지의 수직 방향으로 최대 20% 이동
    shear_range=0.2,  # 이미지에 최대 20% 기울임 효과 적용
    zoom_range=0.2,  # 이미지를 최대 20% 확대/축소
    fill_mode='nearest',  # 이미지를 회전/이동 후 비어 있는 부분을 가장 가까운 픽셀 값으로 채우기
    brightness_range=[0.8, 1.2],  # 이미지 밝기 80%에서 120% 사이로 조정
    channel_shift_range=30.0  # 이미지 색상 채널을 최대 30단위만큼 변화
)

validation_datagen = ImageDataGenerator(rescale=1./255)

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
    layers.Dense(2, activation='softmax') 
])

# 학습률 설정
learning_rate = 0.0001  # 원하는 학습률 값으로 설정
optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

# 모델 컴파일
model.compile(loss='categorical_crossentropy',
              optimizer=optimizer,
              metrics=['accuracy'])

# if os.path.exists(f'{model_name}.h5'):
#     model = tf.keras.models.load_model(f'{model_name}.h5')

# 콜백 설정
early_stopping = EarlyStopping(monitor='val_loss', patience=200, restore_best_weights=True) # 조기 종료
model_checkpoint = ModelCheckpoint(f'{output_dir}/best_{model_name}.h5', save_best_only=True, monitor='val_loss')

# 모델 훈련
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size, #(전체 훈련 샘플 수 / 배치 크기)
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // validation_generator.batch_size, # (전체 검증 샘플 수 / 배치 크기)
    epochs=1000,
    callbacks=[early_stopping, model_checkpoint]  # 콜백 추가
)

# 모델 저장 (최종 모델)
model.save(f'{output_dir}/{model_name}.h5')