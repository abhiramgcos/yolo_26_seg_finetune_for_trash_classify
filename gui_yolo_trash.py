import os, random, threading
from tkinter import Tk, Label, Button, Entry, filedialog, StringVar
from PIL import Image, ImageTk
from ultralytics import YOLO

class TrashGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLO26 Trash Segmentation")

        self.dataset_yaml = StringVar()
        self.model_path = StringVar(value="yolov8n-seg.pt")
        self.epochs = StringVar(value="100")
        self.imgsz = StringVar(value="640")

        Label(root, text="Dataset YAML:").grid(row=0, column=0, sticky="w")
        Entry(root, textvariable=self.dataset_yaml, width=40).grid(row=0, column=1)
        Button(root, text="Browse", command=self.browse_yaml).grid(row=0, column=2)

        Label(root, text="Model .pt:").grid(row=1, column=0, sticky="w")
        Entry(root, textvariable=self.model_path, width=40).grid(row=1, column=1)
        Button(root, text="Browse", command=self.browse_model).grid(row=1, column=2)

        Label(root, text="Epochs:").grid(row=2, column=0, sticky="w")
        Entry(root, textvariable=self.epochs, width=10).grid(row=2, column=1, sticky="w")

        Label(root, text="Img Size:").grid(row=3, column=0, sticky="w")
        Entry(root, textvariable=self.imgsz, width=10).grid(row=3, column=1, sticky="w")

        Button(root, text="Preview Dataset", command=self.preview_random).grid(row=4, column=0)
        Button(root, text="Start Training", command=self.start_training_thread).grid(row=4, column=1)

        self.status = Label(root, text="Idle")
        self.status.grid(row=5, column=0, columnspan=3, sticky="w")

        self.img_label = Label(root)
        self.img_label.grid(row=6, column=0, columnspan=3)

    def browse_yaml(self):
        path = filedialog.askopenfilename(filetypes=[("YAML", "*.yaml")])
        if path:
            self.dataset_yaml.set(path)

    def browse_model(self):
        path = filedialog.askopenfilename(filetypes=[("Weights", "*.pt")])
        if path:
            self.model_path.set(path)

    def get_train_images_dir(self):
        import yaml
        try:
            with open(self.dataset_yaml.get(), "r") as f:
                cfg = yaml.safe_load(f)
            root = cfg.get("path", os.path.dirname(self.dataset_yaml.get()))
            train_rel = cfg.get("train", "images/train")
            return os.path.join(root, train_rel)
        except Exception as e:
            print("Error loading yaml:", e)
            return ""

    def preview_random(self):
        if not self.dataset_yaml.get():
            self.status.config(text="Select dataset yaml first")
            return
        imgs_dir = self.get_train_images_dir()
        if not imgs_dir or not os.path.exists(imgs_dir):
            self.status.config(text="Invalid train images dir from YAML")
            return
        all_imgs = [f for f in os.listdir(imgs_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        if not all_imgs:
            self.status.config(text="No images found in train dir")
            return
        img_path = os.path.join(imgs_dir, random.choice(all_imgs))
        img = Image.open(img_path).resize((480, 360))
        self.tk_img = ImageTk.PhotoImage(img)
        self.img_label.config(image=self.tk_img)
        self.status.config(text=f"Preview: {os.path.basename(img_path)}")

    def start_training_thread(self):
        t = threading.Thread(target=self.train_model)
        t.daemon = True
        t.start()

    def train_model(self):
        try:
            self.status.config(text="Training started...")
            model = YOLO(self.model_path.get())
            results = model.train(
                data=self.dataset_yaml.get(),
                epochs=int(self.epochs.get()),
                imgsz=int(self.imgsz.get()),
                device=0
            )
            self.status.config(text="Training finished")
        except Exception as e:
            self.status.config(text=f"Error: {e}")

if __name__ == "__main__":
    root = Tk()
    app = TrashGUI(root)
    root.mainloop()
