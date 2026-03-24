import os
import cv2
import numpy as np
import tqdm
'''
(적재함에 쓸 이미지 분리하는 코드)
한 폴더에 있는 이미지 test val train으로 분리
'''
# 입력 및 출력 경로 설정
input_folder_path = r"E:\project\code\aggregate\dump_notDump\asia_dump_241022\yolo_cargo"
output_folder_path = r"E:\project\code\aggregate\dump_notDump\asia_dump_241022\yolo_cargo\datasets"
split_ratio = {"train": 7, "val": 2, "test": 1}

# 각 폴더에 대한 출력 디렉토리 생성
for f in ["train", "val", "test"]:
    os.makedirs(os.path.join(output_folder_path, f, "images"), exist_ok=True)
    os.makedirs(os.path.join(output_folder_path, f, "labels"), exist_ok=True)

# 폴더 목록 가져오기
folder_path_list = [os.path.join(input_folder_path, x) for x in os.listdir(input_folder_path)]

# 이미지 처리
for label_folder_path in tqdm.tqdm(folder_path_list): # tqdm.tqdm : 진행 상황(progress bar)을 표시하기 위한 모듈
    label = os.path.basename(label_folder_path) # os.path.basename : 맨 마지막 폴더
    img_list = os.listdir(label_folder_path)
    idx = 0
    for img_path in img_list:
        # 이미지 파일 확장자 체크
        if not img_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            continue

        # 파일 이름에서 좌표 추출
        coords = img_path.split('_')[:4]  # 앞의 4개 숫자 (x1, y1, x2, y2), ex) img_path = "123_456_789_1011_extra_info.jpg" → coords : ["123", "456", "789", "1011"]
        if len(coords) < 4:
            continue  # 좌표가 부족한 경우 건너뜀

        x1, y1, x2, y2 = map(int, coords) # coords 리스트의 각 요소를 int 타입으로 변환, ["123", "456", "789", "1011"] → [123, 456, 789, 1011]

        # 이미지 분할 비율 결정
        # idx < split_ratio["train"]일 떄 "train", idx < split_ratio["train"] + split_ratio["val"]일 떄 "val", 둘 다 아니면 "test"
        mode = "train" if idx < split_ratio["train"] else "val" if idx < split_ratio["train"] + split_ratio["val"] else "test" 
        if idx == 9:
            idx = 0
        else:
            idx += 1

        # 이미지 불러오기
        input_img_path = os.path.join(label_folder_path, img_path)
        img_array = np.fromfile(input_img_path, np.uint8) # 파일을 바이너리(바이트) 형태로 읽어와서 넘파이 배열(np.uint8)로 변환, # np.fromfile() : 경로에 한글이나 특수문자가 포함된 경우에도 안전하게 로드
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR) # 이미지 데이터를 디코딩하여 실제 이미지 형식(BGR)으로 변환, # cv2.IMREAD_COLOR: 컬러 이미지로 읽기

        # 이미지 저장 경로 설정
        new_img_name = f"{os.path.join(output_folder_path, mode, 'images', img_path)}"
        extension = os.path.splitext(new_img_name)[1]  # splitext() : 파일명과 확장자를 분리해주는 함수

        # 이미지 저장
        # result: 인코딩 성공 여부 (True/False)
        # encoded_img: 인코딩된 이미지 데이터 (넘파이 배열)
        result, encoded_img = cv2.imencode(extension, img) # cv2.imencode : 이미지를 특정 포맷(확장자)으로 인코딩하여 바이너리 형식으로 변환 
        if result:
            with open(new_img_name, mode='w+b') as f: # w+b 모드로 파일을 열어 바이너리 데이터로 저장, 쓰기(w), 바이너리(b) 모드
                encoded_img.tofile(f) # 인코딩된 이미지 파일에 저장

        # YOLO 형식으로 레이블 파일 저장
        label_file_name = img_path.replace(extension, '.txt')
        yolo_label_path = os.path.join(output_folder_path, mode, 'labels', label_file_name)

        # 이미지 크기 가져오기
        h, w = img.shape[:2]

        # 중심 좌표 및 너비/높이 계산
        x_center = (x1 + x2) / 2 / w
        y_center = (y1 + y2) / 2 / h
        width = (x2 - x1) / w
        height = (y2 - y1) / h

        # 클래스 ID가 0인 YOLO 형식으로 레이블 저장
        with open(yolo_label_path, 'w') as label_file:
            label_file.write(f"0 {x_center} {y_center} {width} {height}\n")

print("모든 이미지와 레이블이 성공적으로 저장되었습니다.")