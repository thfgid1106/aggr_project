'''
    1. 오인식 된 이미지(test_output폴더), 적재함 전처리 확인용
    2. 아세아 수원 사업소 기준
    
    [wrong_txt_path txt 내용의 이미지 경로들 확인]
    ex) 
    - Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\아세아 수원 사업소\아세아 수원 사업소 11.05~12.04\dmp\in\sand\20241106145709_경기06코6267_CAM_2.jpg	label: sand	Pred: 25mm
'''

import copy
import cv2
import numpy as np
from Crop.yolo_cropper import ObjectCropper

wrong_txt_path = r"C:\Users\SHLab\Desktop\HS\Project\2025\Asia_dump\Code\Test\Test_output\train_wrong_data.txt"
img_list = []
with open(wrong_txt_path, "r", encoding="cp949") as f:
    f_list = f.readlines()

for txt in f_list:
    if txt.startswith("Total"):
        break
    img_list.append(txt.split("\t"))

cropper = ObjectCropper(model_path=r"Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\models\cargo_crop.pt")
def imread(img_path):
    # np.fromfile() : 파일을 바이너리 모드로 읽어들여 np배열 및 8비트로 변환
    # cv2.imdecode () : 바이너리 데이터(NumPy 배열)를 OpenCV 이미지 형식(BGR)으로 변환
    return cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR) 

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

for img_things in img_list:
    if len(img_things) == 3:
        img_path, label, pred = img_things
    else:
        img_path, label = img_things
        pred = ""
    dump_img = imread(img_path)

    ori_dump_img = copy.copy(dump_img)

    crop_img = cropper.crop_objects(ori_dump_img)
    if crop_img is None:
        continue
    sand_crop = preprocessing_image(crop_img)

    cv2.imshow(f"ori_{label}_{pred}", ori_dump_img)
    cv2.imshow(f"{label}_{pred}", sand_crop[0])
    cv2.waitKey(0)
    cv2.destroyAllWindows()