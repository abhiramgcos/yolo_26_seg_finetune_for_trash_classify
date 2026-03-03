from ultralytics import YOLO

if __name__ == '__main__':
    # Load a pretrained YOLO11/YOLOv8 segmentation model
    # Note: Ultralytics now uses yolo11 for latest, e.g., yolo11n-seg.pt (YOLOv8 is also available)
    model = YOLO("yolov8n-seg.pt")  

    results = model.train(
        data="taco_trash_seg.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,        # Ensure using GPU 0
        workers=4,
    )
    
    print("Training Complete. Model saved to runs/segment/train/weights/best.pt")
