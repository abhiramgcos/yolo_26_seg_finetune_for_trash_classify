FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# Install dependencies for Miniconda, OpenCV, and X11/Tkinter (for GUI)
RUN apt-get update && apt-get install -y \
    wget bzip2 git \
    libgl1-mesa-glx libglib2.0-0 \
    python3-tk x11-apps gettext \
    && rm -rf /var/lib/apt/lists/*

# Install Miniconda
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p /opt/conda \
    && rm /tmp/miniconda.sh
ENV PATH="/opt/conda/bin:$PATH"

# Create conda environment
RUN conda create -n yolo_trash python=3.11 -y
SHELL ["conda", "run", "-n", "yolo_trash", "/bin/bash", "-c"]

# Install PyTorch (matching CUDA 12.1)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install Ultralytics and helpers
RUN pip install ultralytics opencv-python pycocotools matplotlib pillow pyyaml && \
    pip install git+https://github.com/z00bean/coco2yolo-seg.git

WORKDIR /workspace

# Keep environment active
RUN echo "conda activate yolo_trash" >> ~/.bashrc
ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "yolo_trash"]
CMD ["bash"]
