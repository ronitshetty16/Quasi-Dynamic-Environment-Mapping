from ultralytics import YOLO

model = YOLO("yolo12n.pt")

model.train(
    data="dataset/data.yaml",
    epochs=100,
    imgsz=640,
    batch=4,
    lr0=0.001,
    patience=10,
)
