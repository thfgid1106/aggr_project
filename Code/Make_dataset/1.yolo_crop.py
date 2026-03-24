'''
원본 이미지 → crop 하여 저장하는 용도
경로를 상위폴더로 입력해도 하위 폴더까지 순환하여 crop
'''
import os
from ultralytics import YOLO
import cv2

# 경로 설정 (사용자 환경에 맞게 수정)
input_base_path = r"D:\HS\Project\2025\Asia_dump\Code\data\HL\aggr\260303\origin"  # train 폴더 내에 서브폴더가 있음
output_base_path = r"D:\HS\Project\2025\Asia_dump\Code\data\HL\aggr\260303\crop"
os.makedirs(output_base_path, exist_ok=True)

# crop 분류기
yolo_model_path = r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\cargo\251031(asia+nyj+hl)\weights\251031_crop_best(asia+nyj+hl).pt"
model = YOLO(yolo_model_path)

def cargo_detection(img_path, output_folder):
    try:
        results = model.predict(source=img_path, data=r"D:\HS\Project\2025\Asia_dump\Code\data\cargo\251031_cargo(asia_nyj_hl)\data.yaml", max_det=1)
        for result in results:
            ori_img = result.orig_img
            print(result.boxes)
            box = result.boxes.xyxy  # 탐지된 객체의 바운딩 박스 좌표
            
            if box is None or len(box) == 0:
                print(f"No objects detected in {img_path}")
                return False

            # 첫 번째 탐지된 객체의 좌표 추출 및 정수 변환
            x1, y1, x2, y2 = map(int, box.tolist()[0])
            cropped_img = ori_img[y1:y2, x1:x2]  # 크롭
            cv2.imshow("cropped_img", cropped_img)
            key = cv2.waitKey(0)  # 키 입력 대기

            if key == 13:  # Enter key: 저장
                file_name = os.path.basename(img_path)
                output_file = os.path.join(output_folder, f"{x1}_{y1}_{x2}_{y2}_{file_name}")
                cv2.imwrite(output_file, cropped_img)
                print(f'{output_file}가 저장되었습니다.')
            elif key == 115:  # 's' key: pass
                cv2.destroyAllWindows()
            elif key == 27:  # ESC key: 중단
                return "stop"
        return True

    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return False

# train 폴더 내의 각 서브폴더(예: 0,10,...,100)를 순회
for subfolder in os.listdir(input_base_path):
    subfolder_path = os.path.join(input_base_path, subfolder)

    if os.path.isdir(subfolder_path):
        # 출력 폴더에 서브폴더 생성
        output_subfolder = os.path.join(output_base_path, subfolder)
        os.makedirs(output_subfolder, exist_ok=True)
        # 서브폴더 내의 모든 jpg 파일 가져오기
        img_list = [os.path.join(subfolder_path, f) for f in os.listdir(subfolder_path) if f.lower().endswith("jpg")]
        
        for img_path in img_list:
            flag = cargo_detection(img_path, output_subfolder)
            if flag == "stop":
                break

cv2.destroyAllWindows()