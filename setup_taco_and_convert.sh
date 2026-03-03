#!/bin/bash
set -e

echo "Setting up TACO dataset and converting to YOLO segmentation format..."

# 1. Clone and download TACO
if [ ! -d "TACO" ]; then
    git clone https://github.com/pedropro/TACO.git
fi

cd TACO
# Install TACO specific requirements if needed (though our Docker env should have them)
pip install -r requirements.txt
python3 download.py
cd ..

# 2. Convert to YOLO segmentation format
echo "Converting TACO COCO to YOLO-seg..."
python3 taco_coco_to_yolo_seg.py

echo "Setup complete! You can now run the GUI using: python3 gui_yolo_trash.py"
echo "Or train directly using: python3 train_yolo.py"
