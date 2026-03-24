"""
Cargo Detection + Empty Segmentation 기반 Fill Ratio 테스트 코드
 - Cargo bbox 먼저 crop
 - Empty segmentation 수행
 - fill percent 계산
 - 마스크 및 시각화 저장
"""

from ultralytics import YOLO
import cv2
import numpy as np
import os
from pathlib import Path

# ==========================================================
# [1] 모델 경로
# ==========================================================
CARGO_MODEL_PATH = r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\cargo\251031(asia+nyj+hl)\weights\251031_crop_best(asia+nyj+hl).pt"
EMPTY_MODEL_PATH = r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\empty\260108_empty\weights\best_260108_volume_asia_nyj.pt"

cargo_model = YOLO(CARGO_MODEL_PATH)
seg_model   = YOLO(EMPTY_MODEL_PATH)

print("✅ 모델 로딩 완료")


# ==========================================================
# [2] 테스트 경로
# ==========================================================
test_dir = Path(r"C:\Users\thfgi\Desktop\test_empty")

output_dir = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\empty\asia_crop_test"
mask_dir   = os.path.join(output_dir, "masks")

os.makedirs(output_dir, exist_ok=True)
os.makedirs(mask_dir, exist_ok=True)


# ==========================================================
# [3] Cargo Crop 함수
# ==========================================================
def crop_largest_cargo(img, conf=0.3):

    results = cargo_model.predict(img, conf=conf, save=False, verbose=False)

    if len(results) == 0 or results[0].boxes is None:
        return None

    boxes = results[0].boxes.xyxy.cpu().numpy()

    if len(boxes) == 0:
        return None

    # 가장 큰 bbox 선택
    areas = (boxes[:,2] - boxes[:,0]) * (boxes[:,3] - boxes[:,1])
    idx = np.argmax(areas)

    x1, y1, x2, y2 = boxes[idx].astype(int)

    return img[y1:y2, x1:x2]


# ==========================================================
# [4] 시각화 함수
# ==========================================================
def save_visualization(image, cargo_mask, empty_mask, save_path, alpha=0.5):

    h, w = image.shape[:2]
    overlay = np.zeros((h, w, 3), dtype=np.uint8)

    overlay[cargo_mask == 1] = (0, 255, 0)   # cargo: 초록
    overlay[empty_mask == 1] = (0, 0, 255)   # empty: 빨강

    vis_img = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)
    cv2.imwrite(save_path, vis_img)


# ==========================================================
# [5] 이미지 반복
# ==========================================================
for img_path in test_dir.glob("*.*"):

    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        print(f"⚠️ 이미지 로드 실패: {img_path.name}")
        continue

    # ------------------------------------------------------
    # 1️⃣ Cargo 먼저 crop
    # ------------------------------------------------------
    crop_img = crop_largest_cargo(img_bgr)

    if crop_img is None:
        print(f"⚠️ Cargo 검출 실패: {img_path.name}")
        continue

    h, w = crop_img.shape[:2]

    # ------------------------------------------------------
    # 2️⃣ Empty segmentation
    # ------------------------------------------------------
    result = seg_model.predict(crop_img, save=False, verbose=False)[0]

    if result.masks is None:
        print(f"⚠️ 마스크 없음: {img_path.name}")
        continue

    masks   = result.masks.data.cpu().numpy()
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)

    cargo_mask = np.zeros((h, w), dtype=np.uint8)
    empty_mask = np.zeros((h, w), dtype=np.uint8)

    for i, cls_id in enumerate(cls_ids):

        threshold = 0.4 if cls_id == 0 else 0.2
        m = (masks[i] > threshold).astype(np.uint8)
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)

        if cls_id == 0:
            cargo_mask = np.maximum(cargo_mask, m)
        elif cls_id == 1:
            empty_mask = np.maximum(empty_mask, m)

    total_cargo = int(np.sum(cargo_mask == 1))
    total_empty = int(np.sum(empty_mask == 1))

    if total_cargo == 0:
        print(f"⚠️ Cargo mask 0: {img_path.name}")
        continue

    # ------------------------------------------------------
    # 3️⃣ Fill Ratio 계산
    # ------------------------------------------------------
    fill_ratio = (total_cargo - total_empty) / total_cargo
    fill_ratio = float(np.clip(fill_ratio, 0.0, 1.0))
    fill_percent = fill_ratio * 100.0

    print(f"[{img_path.name}] Fill: {fill_percent:.2f}%")

    # ------------------------------------------------------
    # 4️⃣ 저장
    # ------------------------------------------------------
    base = img_path.stem

    save_visualization(
        crop_img,
        cargo_mask,
        empty_mask,
        os.path.join(output_dir, f"{base}_vis_{fill_percent:.1f}.png")
    )

    cv2.imwrite(os.path.join(mask_dir, f"{base}_truckmask.png"), cargo_mask * 255)
    cv2.imwrite(os.path.join(mask_dir, f"{base}_emptymask.png"), empty_mask * 255)


print("\n✅ 전체 테스트 완료")