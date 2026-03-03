import json, os, random
from collections import defaultdict
from PIL import Image
from taco_class_map import TACO_TO_SUPER

TACO_ROOT = "TACO/data"
OUT_ROOT = "datasets/taco_yolo_seg"

images_dir = os.path.join(TACO_ROOT, "images")
ann_path = os.path.join(TACO_ROOT, "annotations.json")
os.makedirs(OUT_ROOT, exist_ok=True)
os.makedirs(os.path.join(OUT_ROOT, "images", "train"), exist_ok=True)
os.makedirs(os.path.join(OUT_ROOT, "images", "val"), exist_ok=True)
os.makedirs(os.path.join(OUT_ROOT, "labels", "train"), exist_ok=True)
os.makedirs(os.path.join(OUT_ROOT, "labels", "val"), exist_ok=True)

with open(ann_path, "r") as f:
    coco = json.load(f)

cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}

super_classes = ["paper", "plastic", "metal", "other_trash"]
super_to_id = {c: i for i, c in enumerate(super_classes)}

anns_by_img = defaultdict(list)
for a in coco["annotations"]:
    anns_by_img[a["image_id"]].append(a)

imgs_by_id = {im["id"]: im for im in coco["images"]}

def map_cat_to_super(cat_name: str) -> str:
    if cat_name in TACO_TO_SUPER:
        return TACO_TO_SUPER[cat_name]
    return "other_trash"

# Basic train/val split (80/20)
img_ids = list(imgs_by_id.keys())
random.seed(42)
random.shuffle(img_ids)
split_idx = int(0.8 * len(img_ids))
train_ids = set(img_ids[:split_idx])

for img_id in img_ids:
    img = imgs_by_id[img_id]
    file_name = img["file_name"]
    # Handle TACO subdirectories (batch_1, batch_2 etc) by flattening the name or keeping structure
    flat_name = file_name.replace("/", "_")
    w, h = img["width"], img["height"]

    src_img_path = os.path.join(images_dir, file_name)
    split = "train" if img_id in train_ids else "val"
    dst_img_path = os.path.join(OUT_ROOT, "images", split, flat_name)
    
    if os.path.exists(src_img_path) and not os.path.exists(dst_img_path):
        try:
            Image.open(src_img_path).save(dst_img_path)
        except Exception as e:
            print(f"Error copying {src_img_path}: {e}")
            continue

    label_path = os.path.join(
        OUT_ROOT, "labels", split, os.path.splitext(flat_name)[0] + ".txt"
    )
    lines = []
    
    if img_id in anns_by_img:
        for ann in anns_by_img[img_id]:
            cat_name = cat_id_to_name[ann["category_id"]]
            super_name = map_cat_to_super(cat_name)
            cls_id = super_to_id[super_name]

            segs = ann.get("segmentation", [])
            if not segs or isinstance(segs, dict): # Check for uncompressed RLE
                continue
            
            for poly in segs:
                if len(poly) < 6: continue # polygon needs at least 3 points
                xs = poly[0::2]
                ys = poly[1::2]
                norm = []
                for x, y in zip(xs, ys):
                    norm.append(x / w)
                    norm.append(y / h)
                line = str(cls_id) + " " + " ".join(f"{v:.6f}" for v in norm)
                lines.append(line)

    with open(label_path, "w") as f:
        f.write("\n".join(lines))
        
print("Conversion to YOLO segmentation format complete!")
