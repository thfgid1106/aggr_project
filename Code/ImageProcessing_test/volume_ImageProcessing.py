import cv2
import numpy as np
import tensorflow as tf

'''
1. 차량 입출차 전처리 테스트
2. 아세아 수원 사업소 기준
'''
img_path = r"D:\HS\Project\2025\Asia_dump\Code\data\HL\volume\251112\origin\90p\90p (31).jpg"

def imread(img_path):
    return cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)

def preprocessing_image(image):
    # 이미지 크기 조정
    image = cv2.resize(image, (224, 224))

    # 1. 노이즈 제거
    img = cv2.GaussianBlur(image, (3, 3), 0)

    # 2. gray scale
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. CLAHE (이미지를 작은 영역으로 나누어 각 영역에서 히스토그램 평활화를 적용)
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)  # 8비트로 변환
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8))
    img = clahe.apply(img)

    # 차원 추가 및 정규화
    img = np.expand_dims(img, axis=0)  # 첫 번째 차원에 크기를 추가하여 배치 차원을 만듦 → (1, 224, 224), 1은 이미지의 배치 크기를 의미
    img = np.expand_dims(img, axis=-1)  # 마지막 차원에 차원을 추가 → (1, 224, 224, 1) 형태, 마지막 차원은 이미지의 채널 수, 처음에는 흑백 이미지로 가정하고 1개의 채널을 추가
    img = np.concatenate([img] * 3, axis=-1)  # 이미지의 채널을 3개로 복사 → (1, 224, 224, 3) 형태가 되어 RGB 색상으로 변환
    img = img.astype(np.float32)
    img /= 255.0  # 정규화

    return img[0]  # (224, 224, 3) 형태로 반환

# for img_path in img_list:
ori_img = imread(img_path)

proc_img = preprocessing_image(ori_img)

# print(f"in_out: {pred(proc_img)}")

cv2.imshow("ori_volume_img", ori_img)
cv2.imshow("processing_volume_img", proc_img)
cv2.waitKey(0)
cv2.destroyAllWindows()