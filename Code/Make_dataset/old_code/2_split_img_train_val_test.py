import os
import cv2
import numpy as np
import tqdm
import random
'''
골재, 차량
한 폴더에 있는 이미지 ["train", "val", "test"] 사용하기 위해 분리하는 코드

yolo_split 코드와 유사(주석 참조)
'''

#--------증강 구조 변경 (각 이미지에 모든 증강 적용) --------
import os, random, cv2, numpy as np, tqdm

# ==================== 설정 ====================
input_folder_path  = r"D:\HS\Project\2025\Asia_dump\Code_nyj\data\aggr\crop\250918"
output_folder_path = r"D:\HS\Project\2025\Asia_dump\Code_nyj\data\aggr\split\250918"
os.makedirs(output_folder_path, exist_ok=True)

split_ratio = {"train": 7, "val": 2, "test": 1}
cycle_len = sum(split_ratio.values())

BRIGHTNESS_FRAC = 0.20   # 밝기 ±20%
CONTRAST_FRAC   = 0.10   # 대비 ±10%
NOISE_STD_RANGE = (3, 10)
BLUR_KERNELS    = [3, 5]

KEEP_ORIGINAL = True   # 원본 저장 여부

# ==================== 출력 폴더 생성 ====================
for split in ["train", "val", "test"]:
    for cls in os.listdir(input_folder_path):
        if cls.lower() == "thumbs.db": continue
        os.makedirs(os.path.join(output_folder_path, split, cls), exist_ok=True)

# ==================== 증강 함수들 ====================
def aug_brightness(img):
    beta = random.randint(int(-255*BRIGHTNESS_FRAC), int(255*BRIGHTNESS_FRAC))
    return cv2.convertScaleAbs(img, alpha=1.0, beta=beta)

def aug_contrast(img):
    alpha = random.uniform(1.0 - CONTRAST_FRAC, 1.0 + CONTRAST_FRAC)
    return cv2.convertScaleAbs(img, alpha=alpha, beta=0)

def aug_hflip(img):
    return cv2.flip(img, 1)

def aug_noise(img):
    std = random.uniform(*NOISE_STD_RANGE)
    noise = np.random.normal(0, std, img.shape).astype(np.float32)
    out = img.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)

def aug_blur(img):
    k = random.choice(BLUR_KERNELS)
    return cv2.GaussianBlur(img, (k, k), 0)

def aug_rotate(img):
    h, w = img.shape[:2]
    angle = random.uniform(-10, 10)  # ±10도
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT101)

def aug_shadow(img):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    # 랜덤 다각형 생성
    poly = np.array([[
        [random.randint(0, w), random.randint(0, h)],
        [random.randint(0, w), random.randint(0, h)],
        [random.randint(0, w), random.randint(0, h)],
        [random.randint(0, w), random.randint(0, h)]
    ]], dtype=np.int32)
    cv2.fillPoly(mask, poly, 255)
    shadow_strength = random.uniform(0.4, 0.8)
    dark = (img.astype(np.float32) * shadow_strength).astype(np.uint8)
    out = np.where(mask[..., None] == 255, dark, img)
    return out

# 7종 증강 파이프라인
AUG_PIPELINE = [
    ("bright",   aug_brightness),
    ("contrast", aug_contrast),
    ("flip",     aug_hflip),
    ("noise",    aug_noise),
    ("blur",     aug_blur),
    ("rotate",   aug_rotate),
    ("shadow",   aug_shadow),
]

# ==================== 데이터 분할 & 저장 ====================
folder_path_list = [os.path.join(input_folder_path, x) for x in os.listdir(input_folder_path)]

for label_folder_path in tqdm.tqdm(folder_path_list):
    if not os.path.isdir(label_folder_path): continue
    if label_folder_path.lower().endswith("thumbs.db"): continue

    label = os.path.basename(label_folder_path)
    img_list = [f for f in os.listdir(label_folder_path)
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]

    idx = 0
    for img_fn in img_list:
        # 분배 모드
        if idx < split_ratio["train"]:
            mode = "train"
        elif idx < split_ratio["train"] + split_ratio["val"]:
            mode = "val"
        else:
            mode = "test"
        idx = (idx + 1) % cycle_len

        # 로드
        input_img_path = os.path.join(label_folder_path, img_fn)
        img_array = np.fromfile(input_img_path, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None: continue

        base, ext = os.path.splitext(img_fn)
        out_dir = os.path.join(output_folder_path, mode, label)

        # (옵션) 원본 저장
        if KEEP_ORIGINAL:
            out_path = os.path.join(out_dir, img_fn)
            ok, enc = cv2.imencode(ext, img)
            if ok:
                with open(out_path, "w+b") as f: enc.tofile(f)

        # ---- 증강은 train에서만 7장 생성 ----
        if mode == "train":
            for suffix, fn in AUG_PIPELINE:
                aug_img = fn(img)
                aug_name = f"{base}_{suffix}{ext}"
                aug_out_path = os.path.join(out_dir, aug_name)
                ok, enc = cv2.imencode(ext, aug_img)
                if ok:
                    with open(aug_out_path, "w+b") as f: enc.tofile(f)

print("✅ 완료: train에만 7가지 증강 생성 (밝기/대비/플립/노이즈/블러/회전/그림자)")

#----------기존 증강 코드----------
# # 입력란
# input_folder_path = r"D:\HS\Project\2025\daeheung_crusher\Code\Data\crusher_volume\crop\250829" # 1_yolo_cargo_clsf_labeling 코드의 output 경로(4분류 상위 폴더까지)
# output_folder_path = r"D:\HS\Project\2025\daeheung_crusher\Code\Data\crusher_volume\split\250829" # split된 output 데이터 경로
# os.makedirs(output_folder_path, exist_ok=True)

# split_ratio = {"train": 7, "val": 2, "test": 1}

# # 출력 폴더 생성
# for f in ["train", "val", "test"]:
#     for i in os.listdir(input_folder_path):
#         output = os.path.join(output_folder_path, f, i)
#         if not os.path.exists(output):
#             if output.endswith("thumbs.db"):
#                 continue
#             os.makedirs(output)

# # 폴더만 분리
# folder_path_list = [os.path.join(input_folder_path, x) for x in os.listdir(input_folder_path)]

# def augment_image(image):
#     # 수평 뒤집기
#     if random.random() < 0.6:
#         image = cv2.flip(image, 1)

#     # # 회전
#     # elif random.random() < 0.3:
#     #     angle = random.randint(-7, 7)
#     #     h, w = image.shape[:2]
#     #     M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
#     #     image = cv2.warpAffine(image, M, (w, h))

#     # 밝기 조정
#     elif random.random() <= 1:
#         value = random.randint(-50, 50)
#         image = cv2.convertScaleAbs(image, alpha=1, beta=value)

#     # 가우시안 노이즈 추가
#     elif random.random() < 0.5:
#         noise = np.random.normal(0, 25, image.shape)  # 평균 0, 표준편차 25
#         image = np.clip(image + noise, 0, 255).astype(np.uint8)

#     # 대비 조정
#     elif random.random() < 0.5:
#         alpha = random.uniform(0.8, 1.2)  # 대비 강도를 0.9에서 1.1 사이로 설정
#         image = cv2.convertScaleAbs(image, alpha=alpha, beta=0)

#     return image

# # 이미지 처리
# for label_folder_path in tqdm.tqdm(folder_path_list):
#     if label_folder_path.endswith("thumbs.db"):
#         continue
#     label = os.path.basename(label_folder_path)
#     img_list = os.listdir(label_folder_path)
#     idx = 0
#     for img_path in img_list:
#         # 이미지 파일 확장자 체크
#         if not img_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
#             continue

#         mode = "train" if idx < split_ratio["train"] else "val" if idx < split_ratio["train"] + split_ratio["val"] else "test"
#         if idx == 9:
#             idx = 0
#         else:
#             idx += 1

#         # 이미지 불러오기
#         input_img_path = os.path.join(label_folder_path, img_path)
#         img_array = np.fromfile(input_img_path, np.uint8) 
#         img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

#         # 증강된 이미지 저장
#         augmented_img = augment_image(img)

#         # 원본 이미지 저장
#         img_name = os.path.basename(img_path)
#         new_img_name = os.path.join(output_folder_path, mode, label, img_name)
#         extension = os.path.splitext(new_img_name)[1]  # 이미지 확장자

#         # 원본 이미지 저장
#         result, encoded_img = cv2.imencode(extension, img)
#         if result:
#             with open(new_img_name, mode='w+b') as f:
#                 encoded_img.tofile(f)

#         # 증강된 이미지 파일명 생성
#         augmented_img_name = os.path.splitext(img_name)[0] + "_aug" + extension
#         new_augmented_img_name = os.path.join(output_folder_path, mode, label, augmented_img_name)

#         # 증강된 이미지 저장
#         result, encoded_augmented_img = cv2.imencode(extension, augmented_img)
#         if result:
#             with open(new_augmented_img_name, mode='w+b') as f:
#                 encoded_augmented_img.tofile(f)

# print("모든 이미지가 증강되어 저장되었습니다.")