import os
import shutil
import yaml

# 경로 설정
root_dir = r"D:\HS\Project\2025\Asia_dump\Code\volume_data\datasets\aggregate_volume_datasets"  # YOLO 데이터셋이 있는 디렉토리
output_dir = r"D:\HS\Project\2025\Asia_dump\Code\volume_data\datasets\250305"  # VGG16용 변환 데이터셋 저장 디렉토리
os.makedirs(output_dir, exist_ok=True)

# data.yaml 파일 읽기
yaml_path = os.path.join(root_dir, "data.yaml")
with open(yaml_path, "r") as f:
    data_yaml = yaml.safe_load(f)

class_names = data_yaml["names"]  # 클래스 이름 리스트 (예: ["cat", "dog", ...])

# YOLO 데이터를 VGG16 폴더 구조로 변환하는 함수
def convert_yolo_to_vgg16(split):
    images_path = os.path.join(root_dir, split, "images")
    labels_path = os.path.join(root_dir, split, "labels")
    output_split_path = os.path.join(output_dir, split)

    # 출력 디렉토리 생성
    os.makedirs(output_split_path, exist_ok=True)

    # 클래스별 폴더 생성
    for class_name in class_names:
        os.makedirs(os.path.join(output_split_path, class_name), exist_ok=True)

    # 라벨 파일을 읽어서 이미지 분류
    for label_file in os.listdir(labels_path):
        if not label_file.endswith(".txt"):
            continue  # .txt 파일이 아닐 경우 무시

        label_path = os.path.join(labels_path, label_file)
        image_name = label_file.replace(".txt", ".jpg")  # 이미지 파일명 (jpg 기준)

        # 이미지 파일이 없으면 건너뛰기
        image_path = os.path.join(images_path, image_name)
        if not os.path.exists(image_path):
            continue

        # 라벨 파일 읽기
        with open(label_path, "r") as f:
            lines = f.readlines()

        # 가장 첫 번째 객체의 클래스로 분류 (여러 객체가 있을 경우 첫 번째 기준)
        if lines:
            class_id = int(lines[0].split()[0])  # YOLO의 첫 번째 값이 클래스 ID
            class_name = class_names[class_id]  # 클래스 ID → 클래스 이름 매핑

            # 해당 클래스 폴더로 이미지 복사
            class_dir = os.path.join(output_split_path, class_name)
            shutil.copy(image_path, os.path.join(class_dir, image_name))

# train, val, test 데이터 변환 실행
for split in ["train", "valid", "test"]:
    convert_yolo_to_vgg16(split)

print("YOLO → VGG16 형식으로 변환 완료")
