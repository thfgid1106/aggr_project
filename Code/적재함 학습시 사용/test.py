from ultralytics import YOLO
import cv2
import os

model = YOLO(r"D:\HS\Project\2025\Asia_dump\Code\models\250429_cargo_crop.pt")  

image_path = r"D:\HS\Project\2025\Asia_dump\Code\train_data\test\cover\20250512093327_006나8638_CAM_2.jpg"
image = cv2.imread(image_path)

results = model(image, conf=0.3)  # confidence 설정 추가

boxes = results[0].boxes
print(f"Detected boxes: {len(boxes)}")

if boxes:
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        print(f"[{i}] Box: x1={x1}, y1={y1}, x2={x2}, y2={y2}")

        cropped = image[y1:y2, x1:x2]

        # 박스 시각화
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, "Cargo", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Detected Cargo", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("❌ 감지된 적재함이 없습니다.")