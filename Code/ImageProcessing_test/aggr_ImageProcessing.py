import cv2
import sys
sys.path.append(r"D:\HS\Project\2025\Asia_dump\Code")
from Crop.yolo_cropper import ObjectCropper
import numpy as np
'''
이미지 전처리 확인용
(train 적용하기 전 확인용)
'''
yolo_model_path = r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\cargo\250805(asia+nyj+hl)\weights\250805_crop_best(asia+nyj+hl).pt"

mm_path = r"D:\HS\Project\2025\Asia_dump\Code\data\processing_test\25mm\20251016050305_충북06도7233_CAM_2.jpg"
sand_path = r"D:\HS\Project\2025\Asia_dump\Code\data\processing_test\sand\20251027055119_충남06모5219_CAM_2.jpg"
cover_path = r"D:\HS\Project\2025\Asia_dump\Code\data\processing_test\25mm\20251021062610_경기06코6267_CAM_2.jpg"
empty_path = r"D:\HS\Project\2025\Asia_dump\Code\data\processing_test\sand\20251028053558_경기06조8657_CAM_2.jpg"

Crop = ObjectCropper(yolo_model_path)
sand_crop = Crop.crop_objects(sand_path)
mm_crop = Crop.crop_objects(mm_path)
cover_crop = Crop.crop_objects(cover_path)
empty_crop = Crop.crop_objects(empty_path)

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

    # 3. CLAHE (이미지를 작은 영역으로 나누어 각 영역에서 히스토그램 평활화를 적용)
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)  # 8비트로 변환
    clahe = cv2.createCLAHE(clipLimit=3, tileGridSize=(8, 8))
    img = clahe.apply(img)

    # # 4. 조명 불균형 보정 (Top-Hat 변환)
    # kernel_size = 5  # 커널 크기는 이미지의 크기와 조명 조건에 따라 조정 가능
    # kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    # top_hat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
    # img = cv2.add(img, top_hat) 

    # 차원 추가 및 정규화
    img = np.expand_dims(img, axis=0)  # 첫 번째 차원에 크기를 추가하여 배치 차원을 만듦 → (1, 224, 224), 1은 이미지의 배치 크기를 의미
    img = np.expand_dims(img, axis=-1)  # 마지막 차원에 차원을 추가 → (1, 224, 224, 1) 형태, 마지막 차원은 이미지의 채널 수, 처음에는 흑백 이미지로 가정하고 1개의 채널을 추가
    img = np.concatenate([img] * 3, axis=-1)  # 이미지의 채널을 3개로 복사 → (1, 224, 224, 3) 형태가 되어 RGB 색상으로 변환
    img = img.astype(np.float32)
    img /= 255.0  # 정규화

    return img[0]  # 배치 차원 제거, (224, 224, 3) 형태로 반환

# 각 이미지를 전처리할 때 복사본을 생성하여 처리
sand_gray = preprocessing_image(sand_crop.copy())
mm_gray = preprocessing_image(mm_crop.copy())
cover_gray = preprocessing_image(cover_crop.copy())
empty_gray = preprocessing_image(empty_crop.copy())

cv2.imshow("sand", sand_gray)
cv2.imshow("25mm", mm_gray)
cv2.imshow("cover", cover_gray)
cv2.imshow("empty", empty_gray)
cv2.waitKey(0)
cv2.destroyAllWindows()