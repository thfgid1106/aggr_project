import copy
import time

import cv2
import numpy as np
from starlette.responses import JSONResponse
import tensorflow as tf
import os
from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import PlainTextResponse, HTMLResponse
from fastapi.templating import Jinja2Templates

from tensorflow.keras.preprocessing import image
from PIL import Image as PILImage
from io import BytesIO

from yolo_cropper import ObjectCropper

in_out_model = tf.keras.models.load_model('models/in_out_clsf.h5')
in_out_label = ["in", "out"]

model = tf.keras.models.load_model('models/car_type_clsf.h5')
class_labels = ['dump', 'not_dump']

aggr_model = tf.keras.models.load_model('models/aggr_clsf.h5')
aggr_labels = ['25mm', 'cover', 'empty', 'sand']

app = FastAPI()
templates = Jinja2Templates(directory="templates")

tmp_img = None

cropper = ObjectCropper(model_path='models/cargo.pt')  # YOLOv8 모델 경로


def init_Predict():
    init_image = "models/init_image.jpg"
    if not os.path.exists(init_image):
        return
    img = image.load_img(init_image, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    in_out_model.predict(img_array)
    model.predict(img_array)
    aggr_model.predict(img_array)
    print("-Model loading Done-")

init_Predict()

async def Predict(img_array, yolo_img):
    print("start")
    start = time.time()
    inout_pred = in_out_model.predict(img_array)
    inout_pred_class = np.argmax(inout_pred, axis=1)
    result = in_out_label[inout_pred_class[0]]
    if result == "in": # 적재함 crop 해서 사용
        predictions = model.predict(img_array)
        predicted_class = np.argmax(predictions, axis=1)
        result = class_labels[predicted_class[0]]
        print(f"result: {result}")
        if result == "dump":
            cropped_objects = cropper.crop_objects(yolo_img) # yolo
            print("여기가 문제")
            cropped_objects = np.expand_dims(cropped_objects, axis=0)

            predictions2 = aggr_model.predict(cropped_objects)
            predicted_class2 = np.argmax(predictions2, axis=1)
            result = f"{result},{aggr_labels[predicted_class2[0]]},17루베"

    else:
        predictions = model.predict(img_array)
        predicted_class = np.argmax(predictions, axis=1)
        result = f"{result},{class_labels[predicted_class[0]]}"

    print(f"pred time: {time.time()-start:0.2f}초")

    return result

@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/dmpclsf")
async def dmpclsf(
        file1: UploadFile = File(None),
        file2: UploadFile = File(None),
        file3: UploadFile = File(None),
        file4: UploadFile = File(None)
):
    global tmp_img
    print("파일 전송받음")
    tmp_img = copy.copy(file2)
    result = await run_classification(file2)
    print(f"results: {result}")
    if result is None:
        response_result = "not match"
    else:
        response_result = f"{result}"

    return PlainTextResponse(response_result)

async def run_classification(file: UploadFile):
    try:
        contents = await file.read()
        img = PILImage.open(BytesIO(contents))

        # 이미지 크기 가져오기
        width, height = img.size

        # 좌우 각각 15% 잘라내기
        left_crop = int(width * 0.17)
        right_crop = int(width * 0.17)

        # 이미지 자르기
        img_cropped = img.crop((left_crop, 0, width - right_crop, height))

        # YOLO에 사용할 이미지를 BGR 형식으로 변환
        img_yolo = image.img_to_array(img_cropped)
        img_yolo = cv2.cvtColor(img_yolo.astype('uint8'), cv2.COLOR_RGB2BGR)

        img = img.resize((224, 224))  # 이미지를 (224, 224) 크기로 조정

        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0

        # 4채널에서 3채널로 줄이기
        if img_array.shape[-1] == 4:  # 마지막 차원이 4인지 확인
            img_array = img_array[..., :3]  # 첫 세 채널(BGR 또는 RGB)만 사용

        return await Predict(img_array, img_yolo)
    except Exception as e:
        print(e)
        return JSONResponse(content={"error": str(e)}, status_code=400)
