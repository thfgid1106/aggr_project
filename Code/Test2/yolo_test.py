from ultralytics import YOLO

model = YOLO("model/type.pt")

model.predict("img.png", data="model/type.yaml")
