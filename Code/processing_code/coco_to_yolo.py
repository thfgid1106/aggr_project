import os
import json
from tqdm import tqdm


def convert_coco_to_yolo_segmentation(json_path, output_label_dir):
    """
    COCO format (segmentation) JSON을 YOLOv8 segmentation 포맷(.txt)으로 변환
    
    Args:
        json_path (str): COCO annotation JSON 파일 경로
        output_label_dir (str): YOLO 라벨(.txt) 저장할 폴더 경로
    """
    os.makedirs(output_label_dir, exist_ok=True)

    with open(json_path, 'r') as f:
        coco = json.load(f)

    # ID 기반 매핑 생성
    image_id_to_filename = {img['id']: img['file_name'] for img in coco['images']}
    image_id_to_size = {img['id']: (img['width'], img['height']) for img in coco['images']}
    categories = {cat['id']: idx for idx, cat in enumerate(coco['categories'])}  # category_id -> class index

    # 이미지별 어노테이션 그룹화
    annotations_by_image = {}
    for ann in coco['annotations']:
        img_id = ann['image_id']
        if img_id not in annotations_by_image:
            annotations_by_image[img_id] = []
        annotations_by_image[img_id].append(ann)

    # 변환 시작
    for img_id, anns in tqdm(annotations_by_image.items(), desc="Converting COCO to YOLOv8 format"):
        filename = image_id_to_filename[img_id]
        width, height = image_id_to_size[img_id]
        label_filename = os.path.splitext(filename)[0] + ".txt"
        label_path = os.path.join(output_label_dir, label_filename)

        with open(label_path, 'w') as f:
            for ann in anns:
                if not ann.get("segmentation") or not isinstance(ann["segmentation"], list):
                    continue  # polygon segmentation이 아닌 경우 건너뜀

                cat_id = ann['category_id']
                class_id = categories[cat_id]

                polygon = ann['segmentation'][0]  # 단일 polygon만 처리
                norm_coords = []
                for i in range(0, len(polygon), 2):
                    x = polygon[i] / width
                    y = polygon[i + 1] / height
                    x = min(max(x, 0.0), 1.0)
                    y = min(max(y, 0.0), 1.0)
                    norm_coords.extend([x, y])

                if len(norm_coords) >= 6:
                    line = f"{class_id} " + " ".join(f"{pt:.6f}" for pt in norm_coords) + "\n"
                    f.write(line)

    print(f"\n✅ 변환 완료: {output_label_dir}")


# 사용 예시
if __name__ == "__main__":
    convert_coco_to_yolo_segmentation(
        json_path=r"D:\HS\Project\2025\Asia_dump\Code\data\cargo\crop_segmentation_coco\test\_annotations.coco.json",
        output_label_dir=r"D:\HS\Project\2025\Asia_dump\Code\data\cargo\crop_segmentation_yolov8_seg\test\labels"
    )
