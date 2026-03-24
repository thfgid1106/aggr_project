from ultralytics import YOLO
import datetime
import os

'''
적재함만 crop해서 학습 
'''
model = YOLO("yolov8n.pt")

today = datetime.datetime.now().strftime("%y%m%d")

output_dir = r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\cargo"
os.makedirs(output_dir, exist_ok=True)

yaml_path = r"D:\HS\Project\2025\Asia_dump\Code\data\cargo\251031_cargo(asia_nyj_hl)\data.yaml"
model.train(data=yaml_path, epochs=300, workers=0, patience=40, project=output_dir, name=today, exist_ok=True) 


# model = YOLO("yolov8n-seg.pt")

# yaml_path = r"D:\HS\Project\2025\Asia_dump\Code\data\cargo\seg_yolov8\data.yaml"
# model.train(data=yaml_path, epochs=300, workers=0, patience=50)
