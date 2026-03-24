'''
90over도 빈 마스크 이미지를 만드는 코드
(모델의 입력 형태를 동일하게 하기 위해)
'''

import os
import cv2
import numpy as np

# 90over 이미지 폴더 경로
images_dir = r'D:\HS\Project\2025\Asia_dump\Code\data\volume(empty_masked)\valid\90over'

# 빈 마스크 저장할 폴더 (masks 폴더)
masks_dir = r'D:\HS\Project\2025\Asia_dump\Code\data\volume(empty_masked)\valid\90over'
os.makedirs(masks_dir, exist_ok=True)

for file_name in os.listdir(images_dir):
    if file_name.lower().endswith(('.jpg', '.png', '.jpeg')):
        img_path = os.path.join(images_dir, file_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"이미지 읽기 실패: {img_path}")
            continue
        
        height, width = img.shape[:2]

        # 빈 마스크 생성 (0으로 채움)
        empty_mask = np.zeros((height, width), dtype=np.uint8)

        # 마스크 저장 (원본 이름에 _mask.png 붙임)
        mask_save_path = os.path.join(masks_dir, file_name.rsplit('.', 1)[0] + '_mask.png')
        cv2.imwrite(mask_save_path, empty_mask)
        print(f"빈 마스크 저장 완료: {mask_save_path}")
