import os
import cv2
import numpy as np
import tqdm
import random
'''
골재, 차량
한 폴더에 있는 이미지를 ["train", "val"] 비율(8:2)로 분리하고 증강까지 처리하는 코드
'''

# 입력 폴더: 클래스별 이미지가 존재하는 상위 폴더
input_folder_path = r"D:\HS\Project\2025\daeheung_crusher\Code\Data\crusher_volume\aug\250912"
# 출력 폴더: train/val로 나뉘어 저장됨
output_folder_path = r"D:\HS\Project\2025\daeheung_crusher\Code\Data\crusher_volume\split\250912"
os.makedirs(output_folder_path, exist_ok=True)

# 분할 비율 설정 (test 없음)
split_ratio = {"train": 8, "val": 2}

# 출력 폴더 생성
for f in ["train", "val"]:
    for cls in os.listdir(input_folder_path):
        output = os.path.join(output_folder_path, f, cls)
        if not os.path.exists(output) and not cls.lower().endswith("thumbs.db"):
            os.makedirs(output)

# 증강 함수
def augment_image(image):
    # 수평 뒤집기
    if random.random() < 0.6:
        image = cv2.flip(image, 1)

    # # 회전
    # elif random.random() < 0.3:
    #     angle = random.randint(-7, 7)
    #     h, w = image.shape[:2]
    #     M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    #     image = cv2.warpAffine(image, M, (w, h))

    # 밝기 조정
    elif random.random() <= 1:
        value = random.randint(-50, 50)
        image = cv2.convertScaleAbs(image, alpha=1, beta=value)

    # 가우시안 노이즈 추가
    elif random.random() < 0.5:
        noise = np.random.normal(0, 25, image.shape)  # 평균 0, 표준편차 25
        image = np.clip(image + noise, 0, 255).astype(np.uint8)

    # 대비 조정
    elif random.random() < 0.5:
        alpha = random.uniform(0.8, 1.2)  # 대비 강도를 0.9에서 1.1 사이로 설정
        image = cv2.convertScaleAbs(image, alpha=alpha, beta=0)

    return image

# 클래스별 이미지 폴더 리스트
folder_path_list = [os.path.join(input_folder_path, x) for x in os.listdir(input_folder_path)]

# 이미지 처리
for label_folder_path in tqdm.tqdm(folder_path_list):
    if label_folder_path.lower().endswith("thumbs.db"):
        continue
    label = os.path.basename(label_folder_path)
    img_list = [img for img in os.listdir(label_folder_path)
                if img.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]

    # 이미지 섞기 (랜덤 셔플)
    random.shuffle(img_list)

    # train/val 분할 기준 계산
    total_imgs = len(img_list)
    train_cutoff = int(total_imgs * (split_ratio["train"] / sum(split_ratio.values())))

    for idx, img_path in enumerate(img_list):
        mode = "train" if idx < train_cutoff else "val"

        # 이미지 불러오기
        input_img_path = os.path.join(label_folder_path, img_path)
        img_array = np.fromfile(input_img_path, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        # 증강 이미지 생성
        augmented_img = augment_image(img)

        # 파일명 및 확장자 추출
        img_name = os.path.basename(img_path)
        extension = os.path.splitext(img_name)[1]

        # 원본 저장
        save_img_path = os.path.join(output_folder_path, mode, label, img_name)
        result, encoded_img = cv2.imencode(extension, img)
        if result:
            with open(save_img_path, mode='w+b') as f:
                encoded_img.tofile(f)

        # 증강 이미지 저장
        augmented_img_name = os.path.splitext(img_name)[0] + "_aug" + extension
        save_aug_img_path = os.path.join(output_folder_path, mode, label, augmented_img_name)
        result, encoded_augmented_img = cv2.imencode(extension, augmented_img)
        if result:
            with open(save_aug_img_path, mode='w+b') as f:
                encoded_augmented_img.tofile(f)

print("모든 이미지가 8:2 비율로 분할 및 증강 저장되었습니다.")

# '''
# 증강 후 마스킹 적용 버전
# '''
# import os
# import cv2
# import numpy as np
# import tqdm
# import random

# # 테프 화장 보조 (border replicate)
# BORDER_MODE = cv2.BORDER_REPLICATE

# # 입력/출력 경로 설정
# input_folder_path = r"D:\HS\Project\2025\daeheung_crusher\Code\Data\crusher_volume\crop\250808"
# output_folder_path = r"D:\HS\Project\2025\daeheung_crusher\Code\Data\crusher_volume\split\250808"
# os.makedirs(output_folder_path, exist_ok=True)

# # 분할 비율 설정
# split_ratio = {"train": 8, "val": 2}

# # 출력 폴더 생성
# for f in ["train", "val"]:
#     for cls in os.listdir(input_folder_path):
#         output = os.path.join(output_folder_path, f, cls)
#         if not os.path.exists(output) and not cls.lower().endswith("thumbs.db"):
#             os.makedirs(output)

# # 파워 포인트 사각형 마스크 + blur mask

# def apply_corner_triangle_mask(img, blur=True):
#     h, w = img.shape[:2]
#     mask = np.ones_like(img, dtype=np.uint8) * 255

#     # 왼쪽 상단 사각형
#     left_triangle = np.array([
#         [[0, 0],
#          [int(w * 0.6), 0],
#          [0, int(h * 0.55)]]
#     ], dtype=np.int32)
#     cv2.fillPoly(mask, left_triangle, (0, 0, 0))

#     # 오른쪽 하단 사각형
#     right_triangle = np.array([
#         [[w, h],
#          [int(w * 0.7), h],
#          [w, int(h * 0.25)]]
#     ], dtype=np.int32)
#     cv2.fillPoly(mask, right_triangle, (0, 0, 0))

#     # blur 적용
#     if blur:
#         mask = cv2.GaussianBlur(mask, (21, 21), 0)

#     return (img.astype(np.float32) * (mask.astype(np.float32) / 255)).astype(np.uint8)

# # 증가 함수
# def augment_image(image):
#     h, w = image.shape[:2]

#     if random.random() < 0.3:
#         angle = random.randint(-7, 7)
#         M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
#         image = cv2.warpAffine(image, M, (w, h), borderMode=BORDER_MODE)

#     elif random.random() <= 1:
#         value = random.randint(-50, 50)
#         image = cv2.convertScaleAbs(image, alpha=1, beta=value)

#     elif random.random() < 0.5:
#         noise = np.random.normal(0, 25, image.shape)
#         image = np.clip(image + noise, 0, 255).astype(np.uint8)

#     elif random.random() < 0.5:
#         alpha = random.uniform(0.8, 1.2)
#         image = cv2.convertScaleAbs(image, alpha=alpha, beta=0)

#     return image

# # 폴더 분리
# folder_path_list = [os.path.join(input_folder_path, x) for x in os.listdir(input_folder_path)]

# for label_folder_path in tqdm.tqdm(folder_path_list):
#     if label_folder_path.lower().endswith("thumbs.db"):
#         continue

#     label = os.path.basename(label_folder_path)
#     img_list = [img for img in os.listdir(label_folder_path)
#                 if img.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]

#     random.shuffle(img_list)
#     total_imgs = len(img_list)
#     train_cutoff = int(total_imgs * (split_ratio["train"] / sum(split_ratio.values())))

#     for idx, img_path in enumerate(img_list):
#         mode = "train" if idx < train_cutoff else "val"

#         input_img_path = os.path.join(label_folder_path, img_path)
#         img_array = np.fromfile(input_img_path, np.uint8)
#         img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

#         # 원본 마스크 + blur
#         masked_img = apply_corner_triangle_mask(img, blur=True)

#         # 증가 + 마스크
#         augmented_img = augment_image(img)
#         masked_augmented_img = apply_corner_triangle_mask(augmented_img, blur=True)

#         img_name = os.path.basename(img_path)
#         new_img_path = os.path.join(output_folder_path, mode, label, img_name)
#         ext = os.path.splitext(img_name)[1]

#         result, encoded_img = cv2.imencode(ext, masked_img)
#         if result:
#             with open(new_img_path, mode='w+b') as f:
#                 encoded_img.tofile(f)

#         aug_name = os.path.splitext(img_name)[0] + "_aug" + ext
#         aug_path = os.path.join(output_folder_path, mode, label, aug_name)
#         result, encoded_aug_img = cv2.imencode(ext, masked_augmented_img)
#         if result:
#             with open(aug_path, mode='w+b') as f:
#                 encoded_aug_img.tofile(f)

# print("마스크와 증강이 적용되어 저장 완료되었습니다.")