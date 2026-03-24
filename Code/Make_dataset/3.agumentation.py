'''
crop 이미지(원본만) 증강하여 저장하는 코드 (밝기/대비 다중 강도 지원)
'''

import os
import cv2
import numpy as np
import tqdm
import random

# ==================== 설정 ====================
input_folder_path  = r"D:\HS\Project\2025\Asia_dump\Code\data\HL\aggr\260303\split\train"
output_folder_path = r"D:\HS\Project\2025\Asia_dump\Code\data\HL\aggr\260303\split\train_aug"
os.makedirs(output_folder_path, exist_ok=True)

# 파일 확장자 허용 목록
IMG_EXTS = ('.png', '.jpg', '.jpeg')

# ---- 다중 강도 목록 (원하는 만큼 추가/음수 가능) ----
BRIGHTNESS_LEVELS = [-0.15, -0.10]      # +10%, +20% 밝게 (음수 넣으면 어둡게)
CONTRAST_LEVELS   = [-0.20, -0.10]      # +10%, +20% 대비 (음수 넣으면 대비 감소)

# 기타 증강 옵션
NOISE_STD_RANGE = (3, 10)
BLUR_KERNELS    = [3, 5]   # 반드시 홀수
ROTATE_DEG      = 5        # ±5도
SHADOW_ALPHA_RANGE = (0.4, 0.8)  # 그림자 강도
KEEP_ORIGINAL = True

# ==================== 증강 함수들 ====================
def apply_brightness(img, frac):
    beta = int(255 * frac)
    return cv2.convertScaleAbs(img, alpha=1.0, beta=beta)

def apply_contrast(img, frac):
    alpha = 1.0 + float(frac)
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
    angle = random.uniform(-ROTATE_DEG, ROTATE_DEG)
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT101)

def aug_shadow(img):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    poly = np.array([[
        [random.randint(0, w), random.randint(0, h)],
        [random.randint(0, w), random.randint(0, h)],
        [random.randint(0, w), random.randint(0, h)],
        [random.randint(0, w), random.randint(0, h)]
    ]], dtype=np.int32)
    cv2.fillPoly(mask, poly, 255)
    alpha = random.uniform(*SHADOW_ALPHA_RANGE)
    dark = (img.astype(np.float32) * alpha).astype(np.uint8)
    out = np.where(mask[..., None] == 255, dark, img)
    return out

# 단일(1회) 증강 파이프라인 (원본 기준 각각 1장씩)
SINGLE_AUGS = [
    ("flip",   aug_hflip),
    ("noise",  aug_noise),
    ("blur",   aug_blur)
    # ("rotate", aug_rotate),
    # ("shadow", aug_shadow),
]

# ==================== 유틸: 안전 저장 (Windows 호환) ====================
def imread_any(path):
    arr = np.fromfile(path, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def imwrite_any(path, img):
    ext = os.path.splitext(path)[1]
    ok, enc = cv2.imencode(ext, img)
    if ok:
        with open(path, "wb") as f:
            enc.tofile(f)
    return ok

def unique_path(base_path):
    """동일 파일명이 이미 존재하면 _1, _2 …를 붙여 충돌 방지"""
    if not os.path.exists(base_path):
        return base_path
    root, ext = os.path.splitext(base_path)
    i = 1
    while True:
        cand = f"{root}_{i}{ext}"
        if not os.path.exists(cand):
            return cand
        i += 1

def frac_suffix(frac):
    """+0.20 -> p20 / -0.10 -> n10"""
    sign = "p" if frac >= 0 else "n"
    return f"{sign}{int(abs(frac) * 100)}"

# ==================== 메인 로직 ====================
class_dirs = [d for d in os.listdir(input_folder_path) if os.path.isdir(os.path.join(input_folder_path, d))]

total_in = 0
total_out = 0

for cls in class_dirs:
    in_cls_dir  = os.path.join(input_folder_path, cls)
    out_cls_dir = os.path.join(output_folder_path, cls)
    os.makedirs(out_cls_dir, exist_ok=True)

    img_files = [f for f in os.listdir(in_cls_dir) if f.lower().endswith(IMG_EXTS)]

    for img_fn in tqdm.tqdm(img_files, desc=f"[{cls}]"):
        in_path = os.path.join(in_cls_dir, img_fn)
        img = imread_any(in_path)
        if img is None:
            continue

        base, ext = os.path.splitext(img_fn)
        total_in += 1

        # 0) 원본 저장
        if KEEP_ORIGINAL:
            out_path = unique_path(os.path.join(out_cls_dir, img_fn))
            if imwrite_any(out_path, img):
                total_out += 1

        # 1) 밝기: 다중 강도 전부 저장 (원본 기준 각각)
        for frac in BRIGHTNESS_LEVELS:
            aug = apply_brightness(img, frac)
            name = f"{base}_bright_{frac_suffix(frac)}{ext}"
            path = unique_path(os.path.join(out_cls_dir, name))
            if imwrite_any(path, aug):
                total_out += 1

        # 2) 대비: 다중 강도 전부 저장 (원본 기준 각각)
        for frac in CONTRAST_LEVELS:
            aug = apply_contrast(img, frac)
            name = f"{base}_contrast_{frac_suffix(frac)}{ext}"
            path = unique_path(os.path.join(out_cls_dir, name))
            if imwrite_any(path, aug):
                total_out += 1

        # 3) 나머지 증강들: 각 1장씩 (원본 기준)
        for suffix, fn in SINGLE_AUGS:
            aug = fn(img)
            name = f"{base}_{suffix}{ext}"
            path = unique_path(os.path.join(out_cls_dir, name))
            if imwrite_any(path, aug):
                total_out += 1

print(f"✅ 완료! 입력 이미지: {total_in}장, 저장된 파일(원본+증강): {total_out}장")
print(f"   - 출력 경로: {output_folder_path}")