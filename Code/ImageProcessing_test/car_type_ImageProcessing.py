import copy
import os
import cv2
import numpy as np
import tensorflow as tf
from Crop.yolo_cropper import ObjectCropper
'''
1. 차량 종류 전처리 테스트
2. 아세아 수원 사업소 기준
'''
img_dir = r"../Test_output/wrong_images"
img_list = [os.path.join(img_dir, x) for x in os.listdir(img_dir)]
# not_dump = r"Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\촬영 사진\20241105\덤프 O\출차\비어있음(empty)\20240903115508_006다9633_CAM_2.jpg"
# not_dump2 = r"Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\촬영 사진\20241105\덤프 O\입차\25mm 골재\20241029094731_서울06너5625_CAM_2.jpg"

input_model = r"models\car_type_clsf.h5"

model = tf.keras.models.load_model(input_model)

class_labels = ["dump", "not_dump"]

cropper = ObjectCropper(model_path=r"Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\models\cargo_crop.pt")
def imread(img_path):
    return cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR) # img_path를 바이너리 형태로 읽어 Numpy 배열로 변환, fromfile() : 읽은 바이너리 데이터를 cv에서 이미지로 번환

def preprocessing_image(image):

    image = cv2.resize(image, (224, 224))
    # 1. 노이즈 제거
    img = cv2.GaussianBlur(image, (3, 3), 0)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. 히스토그램 평활화 (대비 조정)
    img = cv2.equalizeHist(img)
    img = np.expand_dims(img, axis=0)  # 차원 추가
    img = np.expand_dims(img, axis=-1)  # (1, 224, 224, 1)로 변환
    img = np.concatenate([img] * 3, axis=-1)  # (1, 224, 224, 3)로 변환
    img = img.astype(np.float32)
    img /= 255.0  # 정규화

    return img

def pred(img):
    pred1 = model.predict(img) # 결과는 각 클래스에 대한 확률을 가진 배열, ex) pred1 = [[0.8, 0.2]]  # dump일 확률 80%, not_dump일 확률 20%
    pred1_class = np.argmax(pred1, axis=1) # 확률값 중 가장 높은 값의 인덱스(클래스 번호)를 찾음, 결과: [0] (0번 클래스)
    pred1 = class_labels[pred1_class[0]] # pred1_class[0]은 가장 높은 확률을 가진 클래스 인덱스를 의미, 이를 class_label 리스트에서 찾아 클래스명(문자열)으로 변환.
    return pred1

for img_path in img_list:
    dump_img = imread(img_path)

    ori_dump_img = copy.copy(dump_img)

    dump_img = preprocessing_image(dump_img)

    print(f"sand: {pred(dump_img)}")

    sand_crop = preprocessing_image(cropper.crop_objects(ori_dump_img))

    cv2.imshow("sand", dump_img[0])
    cv2.imshow("sand_crop", sand_crop[0])
    cv2.waitKey(0)
    cv2.destroyAllWindows()
