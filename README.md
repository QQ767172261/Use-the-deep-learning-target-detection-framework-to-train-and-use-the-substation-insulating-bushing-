      使用深度学习目标检测框架训练使用变电站绝缘套管红外检测数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9c204d0271cc4e9799aa5efffd764770.png)

变电站绝缘套管红外检测数据集 1分类包含变压器热缺陷。共计图片10000+张。YOLO的txt格式。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c61b695d49f44d4b85c8c5b0a1affc07.png)

      
    附数据增强代码，数据集介绍变压器是变电站的心脏中枢在运行过程中要求工作必须可靠一旦出现故障轻则造成设备损坏重则引发火情危及正常的站内安全因此必须及时且有效地对变压器进行热缺陷检测以防止安全事故发生。
    
    在变压器出现故障的前夕，都伴随着自身温度的升高，而红外热成像是发现变压器热缺陷的检测技术，为变压器的热缺陷、设备状态、安全运行监测提供红外安全检测。
    


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e2918ee9653a4fb4bfb02490d3fa15a5.png)
使用深度学习目标检测框架训练使用变电站绝缘套管红外检测数据集 识别变压器的热缺陷 温度过热

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/530efcb1a5754232a06ed6bd770562bd.png)
变电站绝缘套管红外检测数据集，并且标注文件已经转换为YOLO适用的TXT格式，我们可以直接进行模型训练、评估以及可视化。以下是详细的步骤：

以下仅供参考！

1. **环境准备**：
   - 安装必要的库。

2. **数据集组织**：
   - 确认数据集的结构和路径。
   - 数据增强（如果需要）。

3. **模型定义与训练**：
   - 使用YOLOv8进行目标检测。

4. **评估与可视化**：
   - 评估模型性能。
   - 可视化结果。

### 环境准备

首先，我们需要安装必要的库。您可以使用以下命令来设置环境：

```bash
pip install ultralytics opencv-python-headless pandas scikit-learn albumentations
```

### 数据集组织

假设您的数据集已经按照YOLO格式组织好，并且包含以下文件夹结构：

```
datasets/substation_insulators/
├── images/
│   ├── train/
│   │   ├── image0.jpg
│   │   ├── image1.jpg
│   │   └── ...
│   ├── val/
│   │   ├── image0.jpg
│   │   ├── image1.jpg
│   │   └── ...
│   └── test/
│       ├── image0.jpg
│       ├── image1.jpg
│       └── ...
└── labels/
    ├── train/
    │   ├── image0.txt
    │   ├── image1.txt
    │   └── ...
    ├── val/
    │   ├── image0.txt
    │   ├── image1.txt
    │   └── ...
    └── test/
        ├── image0.txt
        ├── image1.txt
        └── ...
```

并且每个图像都有一个对应的TXT标签文件。

### 创建YAML配置文件

确保您有一个正确的YAML配置文件 `substation_insulators.yaml` 来描述数据集。以下是示例配置文件：

```yaml
[<title="YOLOv8 Configuration File for Substation Insulator Defects Detection">]
train: ../datasets/substation_insulators/images/train
val: ../datasets/substation_insulators/images/val
test: ../datasets/substation_insulators/images/test

nc: 1
names: ['变压器热缺陷']
```

将上述内容保存为 `datasets/substation_insulators/substation_insulators.yaml`。

### 分割数据集为训练集、验证集和测试集

我们将使用Python脚本来按8:1:1的比例分割数据集。以下是分割数据集的脚本 `split_dataset.py`:

```python
[<title="Split Dataset into Train, Validation, and Test Sets">]
import os
import random
from sklearn.model_selection import train_test_split
from pathlib import Path

# Define paths
base_path = Path('datasets/substation_insulators')
images_dir = base_path / 'JPEGImages'
annotations_dir = base_path / 'labels'
train_images_dir = base_path / 'images/train'
train_labels_dir = base_path / 'labels/train'
val_images_dir = base_path / 'images/val'
val_labels_dir = base_path / 'labels/val'
test_images_dir = base_path / 'images/test'
test_labels_dir = base_path / 'labels/test'

# Create directories if they don't exist
os.makedirs(train_images_dir, exist_ok=True)
os.makedirs(train_labels_dir, exist_ok=True)
os.makedirs(val_images_dir, exist_ok=True)
os.makedirs(val_labels_dir, exist_ok=True)
os.makedirs(test_images_dir, exist_ok=True)
os.makedirs(test_labels_dir, exist_ok=True)

# List all image files
image_files = list(images_dir.glob('*.jpg'))  # Adjust extension if necessary

# Shuffle the image files
random.shuffle(image_files)

# Split ratios
train_ratio = 0.8
val_ratio = 0.1
test_ratio = 0.1

# Calculate split indices
num_images = len(image_files)
train_split = int(num_images * train_ratio)
val_split = int(num_images * (train_ratio + val_ratio))

# Split images and labels
train_images = image_files[:train_split]
val_images = image_files[train_split:val_split]
test_images = image_files[val_split:]

def copy_files(source_images, dest_images_dir, dest_labels_dir):
    for img_file in source_images:
        label_file = annotations_dir / (img_file.stem + '.txt')
        if label_file.exists():
            os.symlink(img_file, dest_images_dir / img_file.name)
            os.symlink(label_file, dest_labels_dir / label_file.name)

copy_files(train_images, train_images_dir, train_labels_dir)
copy_files(val_images, val_images_dir, val_labels_dir)
copy_files(test_images, test_images_dir, test_labels_dir)

print("Dataset splitting completed.")
```

### 数据增强

为了提高模型的泛化能力，我们可以使用数据增强技术。以下是数据增强的脚本 `data_augmentation.py`:

```python
[<title="Data Augmentation Script using Albumentations">]
import cv2
import numpy as np
import os
from pathlib import Path
from albumentations import (
    HorizontalFlip, VerticalFlip, RandomBrightnessContrast,
    ShiftScaleRotate, CLAHE, RandomGamma, HueSaturationValue,
    Compose, BboxParams
)

# Define paths
base_path = Path('datasets/substation_insulators')
images_dir = base_path / 'JPEGImages'
annotations_dir = base_path / 'labels'
augmented_images_dir = base_path / 'augmented_images'
augmented_labels_dir = base_path / 'augmented_labels'

# Create directories if they don't exist
os.makedirs(augmented_images_dir, exist_ok=True)
os.makedirs(augmented_labels_dir, exist_ok=True)

# Define augmentation transformations
transform = Compose([
    HorizontalFlip(p=0.5),
    VerticalFlip(p=0.5),
    ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.2, rotate_limit=45, p=0.5),
    RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    RandomGamma(gamma_limit=(80, 120), p=0.5),
    HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
    CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.5)
], bbox_params=BboxParams(format='yolo', min_visibility=0.3, label_fields=['class_labels']))

def read_label(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    bboxes = []
    class_labels = []
    for line in lines:
        parts = line.strip().split()
        class_labels.append(int(parts[0]))
        bboxes.append([float(x) for x in parts[1:]])
    return bboxes, class_labels

def write_label(file_path, bboxes, class_labels):
    with open(file_path, 'w') as f:
        for cls, bbox in zip(class_labels, bboxes):
            f.write(f"{cls} {' '.join(map(str, bbox))}\n")

def augment_image(image, bboxes, class_labels):
    transformed = transform(image=image, bboxes=bboxes, class_labels=class_labels)
    augmented_image = transformed['image']
    augmented_bboxes = transformed['bboxes']
    augmented_class_labels = transformed['class_labels']
    return augmented_image, augmented_bboxes, augmented_class_labels

# Process each image and its corresponding label
for image_file in images_dir.glob('*.jpg'):
    label_file = annotations_dir / (image_file.stem + '.txt')
    
    if not label_file.exists():
        continue
    
    image = cv2.imread(str(image_file))
    bboxes, class_labels = read_label(label_file)
    
    augmented_image, augmented_bboxes, augmented_class_labels = augment_image(image, bboxes, class_labels)
    
    new_image_path = augmented_images_dir / (image_file.stem + '_aug.jpg')
    new_label_path = augmented_labels_dir / (label_file.stem + '_aug.txt')
    
    cv2.imwrite(str(new_image_path), augmented_image)
    write_label(new_label_path, augmented_bboxes, augmented_class_labels)

print("Data augmentation completed.")
```

### 模型定义与训练

我们将使用YOLOv8进行目标检测。以下是训练脚本 `train_detection.py`:

```python
[<title="Training Script for Substation Insulator Defects Detection using YOLOv8">]
from ultralytics import YOLO

# Load a model
model = YOLO('yolov8n.pt')  # load a pretrained model (recommended for training)

# Train the model
results = model.train(
    data='../datasets/substation_insulators/substation_insulators.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    project='../runs/train',
    name='substation_insulator_defects_detection'
)

# Evaluate the model
metrics = model.val()
results = model.export(format='onnx')  # export the trained model to ONNX format
```

### 评估与可视化

使用YOLOv8自带的评估脚本来评估目标检测模型。

```python
[<title="Evaluation Script for Substation Insulator Defects Detection using YOLOv8">]
from ultralytics import YOLO

# Load the best model
best_model = YOLO('../runs/train/substation_insulator_defects_detection/weights/best.pt')

# Evaluate the model on the validation dataset
metrics = best_model.val(data='../datasets/substation_insulators/substation_insulators.yaml', conf=0.5, iou=0.45)
print(metrics)
```

### 用户界面

我们将使用 PyQt5 创建一个简单的 GUI 来加载和运行模型进行实时预测。以下是用户界面脚本 `ui.py`:

```python
[<title="PyQt5 Main Window for Substation Insulator Defects Detection">]
import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QTimer
from ultralytics import YOLO

# Load model
detection_model = YOLO('../runs/train/substation_insulator_defects_detection/weights/best.pt')

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("变电站绝缘套管红外检测系统")
        self.setGeometry(100, 100, 800, 600)

        self.initUI()

    def initUI(self):
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        self.layout = QVBoxLayout()

        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.image_label)

        self.load_image_button = QPushButton("加载图像", self)
        self.load_image_button.clicked.connect(self.load_image)
        self.layout.addWidget(self.load_image_button)

        self.start_prediction_button = QPushButton("开始预测", self)
        self.start_prediction_button.clicked.connect(self.start_prediction)
        self.layout.addWidget(self.start_prediction_button)

        self.stop_prediction_button = QPushButton("停止预测", self)
        self.stop_prediction_button.clicked.connect(self.stop_prediction)
        self.layout.addWidget(self.stop_prediction_button)

        self.central_widget.setLayout(self.layout)

        self.image_path = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

    def load_image(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图像文件", "", "Images (*.png *.jpg *.jpeg);;All Files (*)", options=options)
        if file_name:
            self.image_path = file_name
            self.display_image(file_name)

    def display_image(self, path):
        pixmap = QPixmap(path)
        scaled_pixmap = pixmap.scaled(self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio)
        self.image_label.setPixmap(scaled_pixmap)

    def start_prediction(self):
        if self.image_path is not None and not self.timer.isActive():
            self.timer.start(30)  # Update frame every 30 ms

    def stop_prediction(self):
        if self.timer.isActive():
            self.timer.stop()
            self.image_label.clear()

    def update_frame(self):
        original_image = cv2.imread(self.image_path)
        image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

        # Detection
        results = detection_model.predict(image_rgb, size=640, conf=0.5, iou=0.45)[0]

        for box in results.boxes.cpu().numpy():
            r = box.xyxy[0].astype(int)
            cls = int(box.cls[0])
            conf = box.conf[0]

            # Map class ID to name
            class_names = ['变压器热缺陷']
            class_name = class_names[cls]

            # Draw bounding box
            cv2.rectangle(image_rgb, (r[0], r[1]), (r[2], r[3]), (0, 255, 0), 2)

            # Put text
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(image_rgb, f'{class_name} ({conf:.2f})', (r[0], r[1] - 10), font, 0.9, (0, 255, 0), 2)

        h, w, ch = image_rgb.shape
        bytes_per_line = ch * w
        qt_image = QImage(image_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        scaled_pixmap = pixmap.scaled(self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio)
        self.image_label.setPixmap(scaled_pixmap)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

请确保将路径替换为您实际的路径。

### 使用说明

1. **配置路径**：
   - 确保 `datasets/substation_insulators` 目录结构正确，并且包含 `images` 和 `labels` 子目录。
   - 确保 `runs/train/substation_insulator_defects_detection/weights/best.pt` 是训练好的 YOLOv8 模型权重路径。

2. **运行脚本**：
   - 在终端中运行 `split_dataset.py` 脚本来分割数据集。
   - 在终端中运行 `data_augmentation.py` 脚本来进行数据增强。
   - 在终端中运行 `train_detection.py` 脚本来训练目标检测模型。
   - 在终端中运行 `evaluate_detection.py` 来评估目标检测模型性能。
   - 在终端中运行 `ui.py` 来启动 GUI 应用程序。

3. **注意事项**：
   - 确保所有必要的工具箱已安装，特别是 `ultralytics` 和 `PyQt5`。
   - 根据需要调整参数，如 `epochs` 和 `batch_size`。

### 示例

假设您的数据文件夹结构如下：
```
datasets/
└── substation_insulators/
    ├── images/
    │   ├── train/
    │   │   ├── image0.jpg
    │   │   ├── image1.jpg
    │   │   └── ...
    │   ├── val/
    │   │   ├── image0.jpg
    │   │   ├── image1.jpg
    │   │   └── ...
    │   └── test/
    │       ├── image0.jpg
    │       ├── image1.jpg
    │       └── ...
    └── labels/
        ├── train/
        │   ├── image0.txt
        │   ├── image1.txt
        │   └── ...
        ├── val/
        │   ├── image0.txt
        │   ├── image1.txt
        │   └── ...
        └── test/
            ├── image0.txt
            ├── image1.txt
            └── ...
```

并且每个图像都有一个对应的TXT标签文件。运行 `ui.py` 后，您可以点击按钮来加载图像并进行变电站绝缘套管红外检测。

### 总结

通过上述步骤，我们可以构建一个全面的变电站绝缘套管红外检测系统，包括数据集准备、环境部署、模型定义、训练、评估、结果分析、可视化以及用户界面开发。以下是所有相关的代码文件：

1. **分割数据集脚本** (`split_dataset.py`)
2. **数据增强脚本** (`data_augmentation.py`)
3. **目标检测训练脚本** (`train_detection.py`)
4. **YOLOv8 配置文件** (`substation_insulators.yaml`)
5. **目标检测评估脚本** (`evaluate_detection.py`)
6. **用户界面** (`ui.py`)


