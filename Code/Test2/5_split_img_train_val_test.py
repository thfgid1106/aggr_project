import os
import cv2
import numpy as np
import tqdm
import random

# 입력란
input_folder_path = r"Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\data\aggr_crop_data_241105_1204"
output_folder_path = r"Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\data\aggr_crop_datasets_241105_1204"
split_ratio = {"train": 7, "val": 2, "test": 1}

# 출력 폴더 생성
for f in ["train", "val", "test"]:
    for i in os.listdir(input_folder_path):
        output = os.path.join(output_folder_path, f, i)
        if not os.path.exists(output):
            os.makedirs(output)

# 폴더만 분리
folder_path_list = [os.path.join(input_folder_path, x) for x in os.listdir(input_folder_path)]

def augment_image(image):
    # 회전
    if random.random() < 0.3:
        angle = random.randint(-7, 7)
        h, w = image.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        image = cv2.warpAffine(image, M, (w, h))

    # 수평 뒤집기
    elif random.random() < 0.6:
        image = cv2.flip(image, 1)

    # 밝기 조정
    elif random.random() <= 1:
        value = random.randint(-50, 50)
        image = cv2.convertScaleAbs(image, alpha=1, beta=value)

    return image

# 이미지 처리
for label_folder_path in tqdm.tqdm(folder_path_list):
    label = os.path.basename(label_folder_path)
    img_list = os.listdir(label_folder_path)
    idx = 0
    for img_path in img_list:
        # 이미지 파일 확장자 체크
        if not img_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            continue

        mode = "train" if idx < split_ratio["train"] else \
               "val" if idx < split_ratio["train"] + split_ratio["val"] else "test"
        if idx == 9:
            idx = 0
        else:
            idx += 1

        # 이미지 불러오기
        input_img_path = os.path.join(label_folder_path, img_path)
        img_array = np.fromfile(input_img_path, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        # 증강된 이미지 저장
        augmented_img = augment_image(img)

        # 원본 이미지 저장
        img_name = os.path.basename(img_path)
        new_img_name = os.path.join(output_folder_path, mode, label, img_name)
        extension = os.path.splitext(new_img_name)[1]  # 이미지 확장자

        # 원본 이미지 저장
        result, encoded_img = cv2.imencode(extension, img)
        if result:
            with open(new_img_name, mode='w+b') as f:
                encoded_img.tofile(f)

        # 증강된 이미지 파일명 생성
        augmented_img_name = os.path.splitext(img_name)[0] + "_aug" + extension
        new_augmented_img_name = os.path.join(output_folder_path, mode, label, augmented_img_name)

        # 증강된 이미지 저장
        result, encoded_augmented_img = cv2.imencode(extension, augmented_img)
        if result:
            with open(new_augmented_img_name, mode='w+b') as f:
                encoded_augmented_img.tofile(f)

print("모든 이미지가 증강되어 저장되었습니다.")
