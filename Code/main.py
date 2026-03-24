import copy
import time
import os
import cv2
import numpy as np
import tensorflow as tf

from starlette.responses import JSONResponse
from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import PlainTextResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from keras.preprocessing import image
from PIL import Image as PILImage
from io import BytesIO

from Crop.yolo_cropper import ObjectCropper

# 라벨 및 모델 로드
in_out_label = ["in", "out"]
in_out_model = tf.keras.models.load_model('models/car_in_out_clsf.h5') # 입출차 모델 경로

class_labels = ['dump', 'not_dump']
model = tf.keras.models.load_model('models/car_type_clsf.h5') # 차종 모델 경로

cropper = ObjectCropper(model_path='models/cargo_crop.pt') # 욜로 Crop 경로

aggr_labels = ['25mm', 'cover', 'empty', 'sand']
aggr_model = tf.keras.models.load_model('models/aggr_clsf.h5') # 골재 분류 모델 경로

app = FastAPI()
templates = Jinja2Templates(directory="templates")

def aggr_img_process(image):
    # 이미지가 NumPy 배열인지 확인
    if isinstance(image, str):
        image = cv2.imread(image)

    # 1. 노이즈 제거
    img = cv2.GaussianBlur(image, (3, 3), 0)

    # 2. 이미지 채널 수 확인 및 처리
    if len(img.shape) == 2:  # 1채널 (그레이스케일)
        img = img
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    '''
    히스토그램 평활화 → CLAHE로 변경
    '''
    # # 3. 히스토그램 평활화
    # if img.dtype != np.uint8:
    #     img = img.astype(np.uint8)  # 8비트로 변환
    # img = cv2.equalizeHist(img)
    
    # 3. CLAHE (이미지를 작은 영역으로 나누어 각 영역에서 히스토그램 평활화를 적용)
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)  # 8비트로 변환
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8))
    img = clahe.apply(img)

    # 차원 추가 및 정규화
    img = np.expand_dims(img, axis=0)  # (1, 224, 224)
    img = np.expand_dims(img, axis=-1)  # (1, 224, 224, 1)
    img = np.concatenate([img] * 3, axis=-1)  # (1, 224, 224, 3)
    img = img.astype(np.float32)
    img /= 255.0  # 정규화

    return img

def init_predict():
    """모델 초기화 및 예측 실행"""
    init_image_path = "models/init_image.jpg"
    if not os.path.exists(init_image_path):
        return
    img = image.load_img(init_image_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    in_out_model.predict(img_array)
    model.predict(img_array)
    aggr_model.predict(img_array)
    print("-Model loading Done-")

# 모델 초기화 호출
init_predict()

async def predict(img_array, yolo_img):
    """이미지 예측 수행"""
    print("Prediction started")
    start_time = time.time()

    # 입출차 예측
    inout_pred = in_out_model.predict(img_array)
    inout_pred_class = np.argmax(inout_pred, axis=1)
    result_in_out = in_out_label[inout_pred_class[0]]
    print(result_in_out)

    # 차종 예측
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions, axis=1)
    result_class = class_labels[predicted_class[0]]

    # if result_in_out == "in" and result_class == "dump":
    try:
        # YOLO로 적재함 크롭
        cropped_objects = cropper.crop_objects(yolo_img)
        cropped_objects = aggr_img_process(cropped_objects)  
        # cropped_objects = np.expand_dims(cropped_objects, axis=0)  # 차원 추가
        # cropped_objects = np.expand_dims(cropped_objects, axis=-1)  # (1, 224, 224, 1)로 변환
        # cropped_objects = np.concatenate([cropped_objects] * 3, axis=-1)  # (1, 224, 224, 3)로 변환
        # cropped_objects = cropped_objects.astype(np.float32)  # 255나누기 위해
        # cropped_objects /= 255.0

        # 골재 분류 예측
        aggr_predictions = aggr_model.predict(cropped_objects)
        predicted_aggr_class = np.argmax(aggr_predictions, axis=1)
        result = f"{result_in_out},{result_class},{aggr_labels[predicted_aggr_class[0]]},17"
    except Exception as e:
        result = f"{result_in_out},{result_class}"
        print(f"Dump prediction error: {e}")
    # else:
    #     result = f"{result_in_out},{result_class}"

    print(f"Prediction time: {time.time() - start_time:.2f} seconds")
    return result

@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    """홈페이지 응답"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/dmpclsf")
async def dmpclsf(
        file1: UploadFile = File(None),
        file2: UploadFile = File(None),
        file3: UploadFile = File(None),
        file4: UploadFile = File(None)
):
    """파일 업로드 후 분류 실행"""
    print("파일 전송받음")
    tmp_img = copy.copy(file2)  # 파일 복사
    result = await run_classification(file2)
    response_result = result if result else "not match"
    print(f"results: {response_result}")
    return PlainTextResponse(response_result)

async def run_classification(file: UploadFile):
    """파일에서 이미지 추출 및 예측 수행"""
    try:
        contents = await file.read()
        img = PILImage.open(BytesIO(contents))

        # 이미지 크기 가져오기 및 자르기
        # width, height = img.size
        # left_crop = int(width * 0.17)
        # right_crop = int(width * 0.17)
        # img_cropped = img.crop((left_crop, 0, width - right_crop, height))

        # YOLO에 사용할 이미지 변환
        img_yolo = image.img_to_array(img)
        img_yolo = cv2.cvtColor(img_yolo.astype('uint8'), cv2.COLOR_RGB2BGR)

        # 메인 이미지 크기 조정 및 배열 변환
        img_resized = img.resize((224, 224))
        img_array = image.img_to_array(img_resized) / 255.0
        if img_array.shape[-1] == 4:
            img_array = img_array[..., :3]

        return await predict(np.expand_dims(img_array, axis=0), img_yolo)
    except Exception as e:
        print(e)
        return JSONResponse(content={"error": str(e)}, status_code=400)