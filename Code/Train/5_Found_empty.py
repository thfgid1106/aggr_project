from ultralytics import YOLO
from datetime import datetime
import os

def main():
    today = datetime.today().strftime('%y%m%d')
    output_dir = r'D:\HS\Project\2025\Asia_dump\Code\train_outputs\empty'
    os.makedirs(output_dir, exist_ok=True)
    model_name = f"{today}_empty"

    model = YOLO('yolov8s-seg.pt')
    model.train(
        data=r'D:\HS\Project\2025\Asia_dump\Code\data\empty\260108_empty\data.yaml',
        epochs=300,
        imgsz=640,
        project=output_dir,
        name=model_name,
        exist_ok=True,
        workers= 0,
        patience=30,
    )

if __name__ == '__main__': 
    main()
