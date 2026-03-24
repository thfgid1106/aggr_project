import copy
import time

import numpy as np
from starlette.responses import JSONResponse
from tensorflow.keras.preprocessing import image
import tensorflow as tf
import os
from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import PlainTextResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image as PILImage
from io import BytesIO

model = tf.keras.models.load_model('model/dump_classification_model.h5')
class_labels = ['cover_dmp', 'dmp', 'not_dmp', 'road']

aggr_model = tf.keras.models.load_model('model/aggr_clsf.h5')
aggr_labels = ['25mm', 'cover', 'empty', 'sand']

app = FastAPI()
templates = Jinja2Templates(directory="templates")

tmp_img = None

def init_Predict():
    init_image = "model/init_image.jpg"
    if not os.path.exists(init_image):
        return
    img = image.load_img(init_image, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    model.predict(img_array)
    aggr_model.predict(img_array)
    print("-Model loading Done-")

init_Predict()

async def Predict(img_array):
    start = time.time()
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions, axis=1)
    result = class_labels[predicted_class[0]]

    if result == "dmp":
        predictions2 = aggr_model.predict(img_array)
        predicted_class2 = np.argmax(predictions2, axis=1)
        result = f"{result},{aggr_labels[predicted_class2[0]]},17루베"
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

        img = img.resize((224, 224))  # 이미지를 (224, 224) 크기로 조정
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0

        return await Predict(img_array)
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=400)
