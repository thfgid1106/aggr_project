'''
roboflow에서 라벨링(empty) 한 coco segmentation.json 파일을
mask img로 변환
'''

import os
import json
import cv2
import numpy as np
from pycocotools import mask as maskUtils

# JSON annotation 파일 경로
json_path = r'D:\HS\Project\2025\Asia_dump\Code\data\empty_labeling_rbflow\test\_annotations.coco.json'

# 원본 이미지가 저장된 폴더 경로
images_dir = r'D:\HS\Project\2025\Asia_dump\Code\data\empty_labeling_rbflow\test'

# 마스크 이미지 저장할 폴더 경로 (없으면 생성)
masks_dir = r'D:\HS\Project\2025\Asia_dump\Code\data\mask_img\test'
os.makedirs(masks_dir, exist_ok=True)

# COCO JSON 로드
with open(json_path, 'r') as f:
    coco = json.load(f)

# 빈 공간 category id 찾기
empty_category_id = None
for cat in coco['categories']:
    if cat['name'] == 'empty':  # 실제 이름에 맞게 바꿀 것
        empty_category_id = cat['id']
        break

if empty_category_id is None:
    raise ValueError("빈 공간 category id를 찾을 수 없습니다.")

# 이미지 정보 리스트
images_info = coco['images']

# annotations 리스트
annotations = coco['annotations']

for img_info in images_info:
    file_name = img_info['file_name']
    image_id = img_info['id']
    height = img_info['height']
    width = img_info['width']

    # 원본 이미지 불러오기 (사이즈 확인용)
    img_path = os.path.join(images_dir, file_name)
    if not os.path.isfile(img_path):
        print(f"이미지 파일 없음: {img_path}, 스킵")
        continue

    # 빈 공간 마스크 초기화 (검정)
    mask = np.zeros((height, width), dtype=np.uint8)

    # 해당 이미지에 속하는 빈 공간 annotation 필터링
    anns_for_image = [ann for ann in annotations if ann['image_id'] == image_id and ann['category_id'] == empty_category_id]

    for ann in anns_for_image:
        segm = ann['segmentation']

        # polygon 형식
        if isinstance(segm, list):
            for poly in segm:
                poly = np.array(poly).reshape((-1, 2)).astype(np.int32)
                cv2.fillPoly(mask, [poly], color=255)

        # RLE 형식
        elif isinstance(segm, dict):
            rle = maskUtils.frPyObjects(segm, height, width)
            m = maskUtils.decode(rle)
            mask = np.maximum(mask, m * 255).astype(np.uint8)

    # 마스크 저장
    mask_save_path = os.path.join(masks_dir, file_name.replace('.jpg', '_mask.png'))
    cv2.imwrite(mask_save_path, mask)
    print(f"저장 완료: {mask_save_path}")