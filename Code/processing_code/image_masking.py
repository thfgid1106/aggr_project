import cv2
import numpy as np
import os

def convert_to_binary_mask(image_path):
    # 원본 이미지 로드
    image = cv2.imread(image_path)
    
    # 이미지를 회색조로 변환
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 적절한 임계값을 설정하여 이진화
    _, binary_mask = cv2.threshold(gray_image, 150, 255, cv2.THRESH_BINARY)

    return binary_mask

def process_images(input_folder, output_folder):
    # 입력 폴더의 모든 이미지 파일 목록 가져오기
    image_files = [f for f in os.listdir(input_folder) if f.endswith(('jpg', 'png', 'jpeg'))]
    
    for image_file in image_files:
        image_path = os.path.join(input_folder, image_file)
        
        # 이진 마스크 생성
        binary_mask = convert_to_binary_mask(image_path)
        
        # 출력 경로 설정
        mask_file_name = os.path.splitext(image_file)[0] + '_mask.png'
        mask_output_path = os.path.join(output_folder, mask_file_name)
        
        # 이진 마스크 저장
        cv2.imwrite(mask_output_path, binary_mask)
        print(f"Saved mask for {image_file} to {mask_output_path}")

# 사용 예시
input_folder = 'C:/Users/SHLab/Desktop/HS/Project/2024/clinker/train/image'  # 원본 이미지 폴더
output_folder = 'C:/Users/SHLab/Desktop/HS/Project/2024/clinker/train/output'  # 이진 마스크 저장 폴더

# 출력 폴더가 존재하지 않으면 생성
os.makedirs(output_folder, exist_ok=True)

# 이미지 처리 시작
process_images(input_folder, output_folder)
