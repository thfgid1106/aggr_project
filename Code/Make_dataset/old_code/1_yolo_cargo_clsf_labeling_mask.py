import os
from ultralytics import YOLO
import cv2
import numpy as np

'''
1. 목적:
    - 골재 원본 이미지를 적재함 Crop 하며 라벨링 하기 위해 작성
    - sand, cover, empty, 25mm
    - empty는 out에 있는 데이터로 라벨링 진행
오분류 이미지 → s : pass
'''

input_path = r"D:\HS\Project\2025\daeheung_crusher\Code\Data\crusher_volume\250718\90" # 라벨링할 원본 데이터 경로 (4가지 하나씩)
output_path = r"D:\HS\Project\2025\daeheung_crusher\Code\Data\crusher_volume\crop\250722" # output 경로
os.makedirs(output_path, exist_ok=True)

# 이미지 파일 목록 가져오기
img_list = [os.path.join(input_path, x) for x in os.listdir(input_path) if x.endswith("jpg")]
success_list = []

yolo_model_path = r"D:\HS\Project\2025\daeheung_crusher\Code\Train_output\con_crop\250721\weights\best.pt" # Crop 모델 경론
model = YOLO(yolo_model_path)

# def preprocessing_image(image):
#     gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#
#     # 2. 히스토그램 평활화 (대비 조정)
#     equalized_image = cv2.equalizeHist(gray_image)
#     return equalized_image

# def apply_corner_triangle_mask(img, left_ratio=0.5):
#     h, w = img.shape[:2]
#     mask = np.ones_like(img) * 255

#     # 왼쪽 상단 삼각형
#     left_triangle = np.array([
#         [[0, 0],                      # 꼭짓점
#         [int(w * 0.6), 0],         # 오른쪽으로 이동
#         [0, int(h * 0.55)]]         # 아래로 이동
#     ], dtype=np.int32)
#     cv2.fillPoly(mask, left_triangle, (0, 0, 0))

#     # 오른쪽 하단 삼각형
#     right_triangle = np.array([
#         [[w, h],
#          [int(w * 0.7), h],
#          [w, int(h * 0.25)]]
#     ], dtype=np.int32)
#     cv2.fillPoly(mask, right_triangle, (0, 0, 0))

#     return cv2.bitwise_and(img, mask)

def cargo_detection(img_path, output_path):
    global success_list # global : 함수 내부에서 전역 변수를 수정할 때 사용
    try:
        results = model.predict(source=img_path, data=r"D:\HS\Project\2025\Asia_dump\Code\models\250512_cargo_crop.yaml", max_det=1)

        # return_img, xyxy = run(weights="CONFIG/type.pt", source=img_path, data="CONFIG/type.yaml", nosave=True)
        for result in results:
            ori_img = result.orig_img
            print(result.boxes)
            box = result.boxes.xyxy  # 각 결과에서 box 정보 추출

            if box is None or len(box) == 0:
                print(f"No objects detected in {img_path}")
                return

            x1, y1, x2, y2 = map(int, box.tolist()[0]) # 첫 번째 박스 좌표 정보(NumPy 배열)를 리스트로 변환 후 좌표값 정수로 변환

            # 이미지 크롭
            cropped_img = ori_img[y1:y2, x1:x2] # ori_img(원본 이미지)에서 바운딩 박스 영역에 해당하는 부분만 crop
            # cropped_img = preprocessing_image(cropped_img)

            # # ✅ 코너 마스킹 적용 #마스킹 할 때 주석 해제 
            # masked_img = apply_corner_triangle_mask(cropped_img, left_ratio=0.55)
            # # 마스킹 이미지 시각화
            # cv2.imshow("masked_cropped_img", masked_img)

            # 마스킹 안 할 때 시각화
            cv2.imshow("cropped_img", cropped_img)

            key = cv2.waitKey(0)  # 0을 사용하여 무한 대기  


            if key == 13:  # Enter key
                file_name = os.path.basename(img_path)
                cv2.imwrite(os.path.join(output_path, f"{x1}_{y1}_{x2}_{y2}_{file_name}"), cropped_img) # 마스킹 할 때 masked_img로 변경
                print(f'{os.path.join(output_path, f"{x1}_{y1}_{x2}_{y2}_{file_name}")}가 저장 되었습니다')
            elif key == 115:  # 's' key 스킵
                cv2.destroyAllWindows()
            elif key == 27: # esc 종료
                return "stop"

            success_list.append(img_path)
        return

    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return

# 이미지 파일 처리
for path in img_list:
    flag = cargo_detection(path, output_path=output_path)
    if flag == "stop":
        break

# 모든 창 닫기
cv2.destroyAllWindows()
# with open(f"{os.path.join(output_path, 'file_list.txt')}") as f:
#     for i in success_list:
#         f.write(i+"\n")