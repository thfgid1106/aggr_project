# from ultralytics import YOLO
# import cv2
# import os
# from pathlib import Path

# # ========== [1] 모델 로드 ==========
# model = YOLO(r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\cargo\250805(asia+nyj+hl)\weights\best.pt")

# # ========== [2] 테스트 이미지 경로 ==========
# # Path 객체로 변환해야 .is_dir(), .is_file()을 사용할 수 있습니다.
# test_path = Path(r"D:\HS\Project\2025\Asia_dump\Code\data\HL\dump")

# # ========== [3] 이미지 경로 리스트 구성 ==========
# if test_path.is_dir():
#     image_paths = list(test_path.glob("*.*"))
# elif test_path.is_file():
#     image_paths = [test_path]
# else:
#     print("❌ 유효한 경로가 아닙니다.")
#     exit()

# if not image_paths:
#     print("❌ 테스트 이미지가 없습니다.")
#     exit()

# # ========== [4] 이미지 반복 ==========
# for img_path in image_paths:
#     img = cv2.imread(str(img_path))
#     if img is None:
#         print(f"⚠️ 이미지 로드 실패: {img_path.name}")
#         continue

#     # single image 예측 모드: source에 파일 경로(str)나 numpy 배열 모두 지원됩니다
#     results = model.predict(source=str(img_path), save=False, verbose=False)
#     result = results[0]

#     vis_img = result.plot()
#     cv2.imshow("Prediction", vis_img)
#     print(f"▶ {img_path.name} - 아무 키나 누르면 다음 이미지로 넘어갑니다. (ESC: 종료)")

#     key = cv2.waitKey(0)
#     if key == 27:
#         break

# cv2.destroyAllWindows()


from ultralytics import YOLO
import cv2
import os
from pathlib import Path

# ========== [1] 모델 로드 ==========
model = YOLO(r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\cargo\251031(asia+nyj+hl)\weights\251031_crop_best(asia+nyj+hl).pt")

# ========== [2] 테스트 이미지 경로 ==========
test_path = Path(r"C:\Users\thfgi\Desktop\test\empty")

# ========== [3] 이미지 경로 리스트 ==========
if test_path.is_dir():
    image_paths = list(test_path.glob("*.*"))
elif test_path.is_file():
    image_paths = [test_path]
else:
    print("❌ 유효한 경로가 아닙니다.")
    exit()

if not image_paths:
    print("❌ 테스트 이미지가 없습니다.")
    exit()

# ========== [4] 탐지 여부 카운트 ==========
total = len(image_paths)
detected = 0

for img_path in image_paths:
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"⚠️ 이미지 로드 실패: {img_path.name}")
        continue

    results = model.predict(source=img, save=False, verbose=False)
    result = results[0]

    # 박스가 하나라도 있으면 "탐지 성공"으로 간주
    if result.boxes is not None and len(result.boxes) > 0:
        detected += 1

    # 시각화 (옵션)
    vis_img = result.plot()

    cv2.namedWindow("Prediction", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Prediction", 960, 540)
    cv2.imshow("Prediction", vis_img)
    print(f"▶ {img_path.name} - 탐지여부: {'성공' if len(result.boxes)>0 else '실패'}")
    key = cv2.waitKey(0)
    if key == 27:  # ESC
        break

cv2.destroyAllWindows()

# ========== [5] 최종 탐지율 출력 ==========
accuracy = detected / total * 100
print(f"\n총 {total}장 중 {detected}장 탐지 성공")
print(f"탐지율: {accuracy:.2f}%")