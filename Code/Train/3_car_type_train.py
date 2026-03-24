import tensorflow as tf
from keras.preprocessing.image import ImageDataGenerator
from keras import layers, models
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.applications import VGG16
import os
import datetime
'''차량 종류(dump, not_dump) 학습'''

# 데이터 경로
train_dir = r'Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\data\car_type\split\20250226(add)\train'  # 훈련 데이터가 있는 폴더 경로
validation_dir = r'Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\data\car_type\split\20250226(add)\val'  # 검증 데이터가 있는 폴더 경로

num_class = len(os.listdir(train_dir))
print(f"class: {os.listdir(train_dir)}, {num_class}개")

today = datetime.datetime.now().strftime("%y%m%d")
model_name = f"{today}_car_type"

output_dir = os.path.join(r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\car_type", today)
os.makedirs(output_dir, exist_ok=True)

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    brightness_range=[0.8, 1.2],  # 밝기 조정
    channel_shift_range=30.0  # 색상 변화
)

validation_datagen = ImageDataGenerator(rescale=1./255)

# 이미지 제너레이터 생성
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224), 
    batch_size=32,
    class_mode='categorical'  # 다중 클래스 분류
)

validation_generator = validation_datagen.flow_from_directory(
    validation_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

# vgg 모델
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model = models.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(512, activation='relu'),
    layers.Dense(num_class, activation='softmax')
])

# 학습률 설정
learning_rate = 0.0001
optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

# 모델 컴파일
model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

# if os.path.exists(f'{model_name}.h5'):
#     model = tf.keras.models.load_model(f'{model_name}.h5')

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
    callbacks=[early_stopping, model_checkpoint] # 콜백
)

# 모델 저장
model.save(f'{output_dir}/{model_name}.h5')