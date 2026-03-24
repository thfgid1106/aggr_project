'''
부피 예측 분류기 테스트 코드
    - 적재함 영역 / empty 영역 마스크 이미지 저장
    - 예측 정확도 측정
    - 임계값(90%) ±1% 이내는 정답 처리
    테스트데이터 폴더(클래스)에 따라 임계값 수정 필요
'''
from ultralytics import YOLO
import cv2
import numpy as np
import os
from pathlib import Path

# ========== [1] 모델 로드 ==========
model_path = r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\empty\260108_empty\weights\best_260108_volume_asia_nyj.pt"
seg_model = YOLO(model_path)

# ========== [2] 테스트 데이터 경로 ==========
test_base_dir = Path(r"D:\HS\Project\2025\Asia_dump\Code\train_data\volume_test")
output_dir = r'D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\empty\asia'
mask_save_dir = os.path.join(output_dir, "masks")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(mask_save_dir, exist_ok=True)

wrong_path = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\empty\asia\wrong_data_empty.txt"
os.makedirs(os.path.dirname(wrong_path), exist_ok=True)

subfolders = ['97under', '97over']

# ===== 판정 기준(퍼센트) & 표시 자리수 & 허용 오차 =====0516
THRESH_PERCENT = 97.0
ROUND_DECIMALS = 1          # 표시에 맞춰 1자리 반올림
TOL_PERCENT    = 1.0        # ±1% 이내는 정답 처리

# ========== [3] 정확도 측정 초기화 ==========
total = 0
correct = 0

# ========== [4] 시각화 함수 ==========
def save_visualization(image, cargo_mask, empty_mask, save_path, alpha=0.5):
    h, w = image.shape[:2]
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    overlay[cargo_mask == 1] = (0, 255, 0)     # cargo: 초록색
    overlay[empty_mask == 1] = (0, 0, 255)     # empty: 빨간색
    vis_img = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)
    cv2.imwrite(save_path, vis_img)

# ========== [5] 테스트 이미지 반복 ==========
for folder in subfolders:
    label = folder  # '90under' 또는 '90over'
    img_dir = test_base_dir / folder

    for img_path in img_dir.glob("*.*"):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"⚠️ 이미지 로드 실패: {img_path.name}")
            continue
        h, w = img_bgr.shape[:2]

        result = seg_model.predict(source=img_bgr, save=False, verbose=False)[0]
        if result.masks is None:
            print(f"⚠️ 마스크 없음: {img_path.name}")
            continue

        masks = result.masks.data.cpu().numpy()
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)

        cargo_mask = np.zeros((h, w), dtype=np.uint8)
        empty_mask = np.zeros((h, w), dtype=np.uint8)

        for i, cls_id in enumerate(cls_ids):
            threshold_mask = 0.4 if cls_id == 0 else 0.2
            m = (masks[i] > threshold_mask).astype(np.uint8)
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            if cls_id == 0:
                cargo_mask = np.maximum(cargo_mask, m)
            elif cls_id == 1:
                empty_mask = np.maximum(empty_mask, m)

        total_cargo = int(np.sum(cargo_mask == 1))
        total_empty = int(np.sum(empty_mask == 1))
        if total_cargo == 0:
            print(f"⚠️ 적재함 검출 실패: {img_path.name}")
            continue

        # 채움 비율 → 퍼센트
        fill_ratio = (total_cargo - total_empty) / total_cargo
        fill_ratio = float(np.clip(fill_ratio, 0.0, 1.0))
        fill_percent_raw = fill_ratio * 100.0
        fill_percent_r = round(fill_percent_raw, ROUND_DECIMALS)  # 표시/판정 동일 기준

        # 기본 이진 판정(표시 자리수 기준)
        pred_label = '97under' if fill_percent_r < THRESH_PERCENT else '97over'

        total += 1

        # ---------- 허용 오차(±1%) 적용 ----------
        # 라벨이 달라도 임계값에서 ±TOL_PERCENT 이내면 정답 처리
        within_tol = abs(fill_percent_r - THRESH_PERCENT) <= TOL_PERCENT
        is_correct = (pred_label == label) or within_tol
        tol_mark = "≈" if (within_tol and pred_label != label) else ""

        status = "✅" if is_correct else "❌"
        print(f"{status}{tol_mark} [{img_path.name}] label: {label}, pred: {pred_label} "
              f"({fill_percent_r:.1f}% | raw={fill_percent_raw:.3f}%)")

        if is_correct:
            correct += 1
        else:
            with open(wrong_path, "a", encoding="cp949") as f:
                f.write(f"{img_path.name}\tlabel:{label}\tPred:{fill_percent_r:.1f}% {pred_label}\n")

        # 시각화 저장
        base_name = img_path.stem
        save_visualization(img_bgr, cargo_mask, empty_mask, os.path.join(output_dir, f"{base_name}_vis.png"))
        cv2.imwrite(os.path.join(mask_save_dir, f"{base_name}_truckmask.png"), cargo_mask * 255)
        cv2.imwrite(os.path.join(mask_save_dir, f"{base_name}_emptymask.png"), empty_mask * 255)

# ========== [6] 최종 결과 ==========
print(f"\n총 이미지 수: {total}")
print(f"정답 수: {correct}")
print(f"오답 수: {total - correct}")
print(f"최종 정확도: {correct / total * 100:.2f}%")


# import os
# import cv2
# import numpy as np
# from glob import glob
# from ultralytics import YOLO

# # ============================================================
# # 1. 설정
# # ============================================================
# MODEL_PATH = r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\empty\260108_empty\weights\best.pt"              # YOLOv8-seg 모델
# IMAGE_DIR  = r"D:\HS\Project\2025\Asia_dump\Code\data\empty\260108_empty\test\images"          # 테스트 이미지 폴더
# LABEL_DIR  = r"D:\HS\Project\2025\Asia_dump\Code\data\empty\260108_empty\test\labels"          # GT label(txt)
# SAVE_DIR   = r"D:\HS\Project\2025\Asia_dump\Code\Test\Test_output\empty\asia\results"         # 결과 저장 폴더

# CONF_THRES = 0.25
# IOU_THRES  = 0.5

# # 클래스 매핑 (학습 YAML과 동일해야 함)
# CARGO_ID = 0
# EMPTY_ID = 1

# os.makedirs(SAVE_DIR, exist_ok=True)
# os.makedirs(os.path.join(SAVE_DIR, "overlay"), exist_ok=True)

# # ============================================================
# # 2. IoU 계산
# # ============================================================
# def iou_score(pred, gt):
#     inter = np.logical_and(pred, gt).sum()
#     union = np.logical_or(pred, gt).sum()
#     return inter / (union + 1e-6)

# def fmt_iou(x):
#     """None -> 'N/A', float -> 소수 3자리 문자열"""
#     return "N/A" if x is None else f"{x:.3f}"

# # ============================================================
# # 3. GT mask 로드 (YOLO seg polygon)
# # ============================================================
# def load_gt_masks(label_path, shape):
#     h, w = shape
#     gt_cargo = np.zeros((h, w), dtype=np.uint8)
#     gt_empty = np.zeros((h, w), dtype=np.uint8)

#     if not os.path.exists(label_path):
#         return gt_cargo, gt_empty

#     with open(label_path, "r") as f:
#         for line in f:
#             data = list(map(float, line.split()))
#             cls = int(data[0])   # 반드시 int
#             pts = data[1:]

#             if len(pts) < 6 or len(pts) % 2 != 0:
#                 continue

#             pts = np.array(pts).reshape(-1, 2)
#             pts[:, 0] *= w
#             pts[:, 1] *= h
#             poly = pts.astype(np.int32)

#             if cls == CARGO_ID:
#                 cv2.fillPoly(gt_cargo, [poly], 1)
#             elif cls == EMPTY_ID:
#                 cv2.fillPoly(gt_empty, [poly], 1)

#     return gt_cargo, gt_empty

# # ============================================================
# # 4. Pred mask 생성 (YOLOv8 seg)
# # ============================================================
# def predict_masks(model, img):
#     h, w = img.shape[:2]
#     pred_cargo = np.zeros((h, w), dtype=np.uint8)
#     pred_empty = np.zeros((h, w), dtype=np.uint8)

#     result = model(img, conf=CONF_THRES, iou=IOU_THRES, verbose=False)[0]
#     if result.masks is None:
#         return pred_cargo, pred_empty

#     for seg, cls in zip(result.masks.data, result.boxes.cls):
#         cls_id = int(cls)
#         seg = seg.cpu().numpy() > 0.5

#         if cls_id == CARGO_ID:
#             pred_cargo[seg] = 1
#         elif cls_id == EMPTY_ID:
#             pred_empty[seg] = 1

#     return pred_cargo, pred_empty

# # ============================================================
# # 5. 시각화
# # ============================================================
# def overlay_visual(img, gt_cargo, gt_empty, pred_cargo, pred_empty, text=""):
#     vis = img.copy().astype(np.float32)

#     # Pred fill
#     vis[pred_cargo == 1] = vis[pred_cargo == 1] * 0.6 + np.array([0, 255, 0]) * 0.4
#     vis[pred_empty == 1] = vis[pred_empty == 1] * 0.6 + np.array([255, 255, 0]) * 0.4

#     vis = vis.astype(np.uint8)

#     # GT contour (얇게)
#     for mask, color in [
#         (gt_cargo, (0, 0, 255)),   # 🔴 cargo
#         (gt_empty, (255, 0, 0)),   # 🔵 empty
#     ]:
#         if mask.sum() > 0:
#             cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#             cv2.drawContours(vis, cnts, -1, color, 1, cv2.LINE_AA)

#     if text:
#         cv2.putText(vis, text, (10, 30),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3, cv2.LINE_AA)
#         cv2.putText(vis, text, (10, 30),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 1, cv2.LINE_AA)

#     return vis

# # ============================================================
# # 6. 메인
# # ============================================================
# def main():
#     model = YOLO(MODEL_PATH)

#     images = sorted(
#         glob(os.path.join(IMAGE_DIR, "*.jpg")) +
#         glob(os.path.join(IMAGE_DIR, "*.png"))
#     )

#     cargo_ious = []
#     empty_ious = []

#     for img_path in images:
#         name = os.path.splitext(os.path.basename(img_path))[0]
#         label_path = os.path.join(LABEL_DIR, name + ".txt")

#         img = cv2.imread(img_path)
#         h, w = img.shape[:2]

#         gt_cargo, gt_empty = load_gt_masks(label_path, (h, w))
#         pred_cargo, pred_empty = predict_masks(model, img)

#         cargo_iou = iou_score(pred_cargo == 1, gt_cargo == 1) if gt_cargo.sum() > 0 else None
#         empty_iou = iou_score(pred_empty == 1, gt_empty == 1) if gt_empty.sum() > 0 else None

#         if cargo_iou is not None:
#             cargo_ious.append(cargo_iou)
#         if empty_iou is not None:
#             empty_ious.append(empty_iou)

#         text = f"empty IoU={fmt_iou(empty_iou)} | cargo IoU={fmt_iou(cargo_iou)}"
#         vis = overlay_visual(img, gt_cargo, gt_empty, pred_cargo, pred_empty, text)

#         cv2.imwrite(os.path.join(SAVE_DIR, "overlay", f"{name}.jpg"), vis)
#         print(f"[OK] {name} | {text}")

#     print("\n===== SUMMARY =====")
#     print(f"Cargo IoU mean : {np.mean(cargo_ious):.4f}")
#     print(f"Empty IoU mean : {np.mean(empty_ious):.4f}")

# if __name__ == "__main__":
#     main()
