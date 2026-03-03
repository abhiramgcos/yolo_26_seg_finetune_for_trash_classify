import cv2
import torch
import numpy as np
from ultralytics import YOLO

model_path = "runs/segment/train/weights/best.pt"

try:
    model = YOLO(model_path).to(0)
except Exception as e:
    print(f"Warning: could not load {model_path}. Please train a model first or check path.")
    model = None

def instance_to_semantic(result, num_classes=4):
    """
    result: a single Results object from Ultralytics
    returns: HxW integer array, each pixel = semantic class id, -1 = background
    """
    h, w = result.orig_shape
    sem = np.full((h, w), -1, dtype=np.int16)

    if result.masks is None:
        return sem

    masks = result.masks.data.cpu().numpy()  # N x Mh x Mw
    cls = result.boxes.cls     # [N] torch

    for m, c in zip(masks, cls):
        c = int(c.item())
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        binary = m > 0.5
        sem[binary] = c
    return sem

def visualize_semantic(sem_map, img_bgr, classes):
    # Colors for each class 0-3
    colors = [
        (255, 0, 0),     # [0] paper: blue
        (0, 255, 255),   # [1] plastic: yellow
        (192, 192, 192), # [2] metal: silver/gray
        (0, 0, 255)      # [3] other_trash: red
    ]
    overlay = img_bgr.copy()
    alpha = 0.5

    for c_id in range(len(classes)):
        mask = (sem_map == c_id)
        if np.any(mask):
            overlay[mask] = overlay[mask] * (1 - alpha) + np.array(colors[c_id]) * alpha

    return overlay

if __name__ == '__main__':
    # Add dummy inference code if run
    import sys
    if len(sys.argv) > 1 and model:
        img_path = sys.argv[1]
        results = model(img_path, imgsz=640)[0]
        sem_map = instance_to_semantic(results, num_classes=4)
        
        orig_img = cv2.imread(img_path)
        classes = ["paper", "plastic", "metal", "other_trash"]
        vis_img = visualize_semantic(sem_map, orig_img, classes)
        
        cv2.imwrite("semantic_output.jpg", vis_img)
        print("Saved semantic_output.jpg")
