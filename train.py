import os
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, random_split

# ========== 0. CẤU HÌNH ĐƯỜNG DẪN (SỬA CHO ĐÚNG) ==========
train_data_dir = r"F:\Project\Dog_Cat\data\train"  # THAY = thư mục chứa ảnh
train_label_csv = r"F:\Project\Dog_Cat\lable\lables.csv"                      # THAY = file labels.csv có sẵn
model_save_path = r"F:\Project\Dog_Cat\cat_dog_model.pth"              # nơi lưu model

# Kiểm tra tồn tại
if not os.path.exists(train_data_dir):
    raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {train_data_dir}")
if not os.path.exists(train_label_csv):
    raise FileNotFoundError(f"Không tìm thấy file labels.csv: {train_label_csv}")

# ========== 1. CẤU HÌNH THIẾT BỊ ==========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ========== 2. ĐỊNH NGHĨA MÔ HÌNH CNN ==========
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),           # 128 -> 64

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),           # 64 -> 32

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),           # 32 -> 16
        )

        self.global_pool = nn.AdaptiveAvgPool2d((4, 4))  # 128 x 4 x 4

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x

# ========== 3. DATASET ==========

class CatDogDataset(Dataset):
    """
    labels.csv dạng:
    filename,label
    cat.0.jpg,0
    dog.0.jpg,1
    ...
    """
    def __init__(self, image_dir, label_file, transform=None):
        self.image_dir = image_dir
        self.labels_df = pd.read_csv(label_file)
        self.transform = transform
        self.valid_samples = []

        for idx in range(len(self.labels_df)):
            img_name = self.labels_df.iloc[idx]["filename"]
            label = int(self.labels_df.iloc[idx]["label"])
            img_path = os.path.join(self.image_dir, img_name)
            if os.path.exists(img_path):
                self.valid_samples.append((img_name, label))

        print(f"Số mẫu hợp lệ: {len(self.valid_samples)}")

    def __len__(self):
        return len(self.valid_samples)

    def __getitem__(self, idx):
        img_name, label = self.valid_samples[idx]
        img_path = os.path.join(self.image_dir, img_name)
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label

# ========== 4. THAM SỐ & TRANSFORMS ==========
image_size = 128
batch_size = 32
learning_rate = 0.001
num_epochs = 7
val_ratio = 0.2

train_transforms = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.RandomRotation(degrees=20),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ========== 5. TẠO DATASET & DATALOADER ==========
full_dataset = CatDogDataset(
    image_dir=train_data_dir,
    label_file=train_label_csv,
    transform=train_transforms
)

val_size = int(val_ratio * len(full_dataset))
train_size = len(full_dataset) - val_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

# gán transform cho val
val_dataset.dataset.transform = val_transforms

train_dataloader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=0)   # num_workers=0 cho Windows
val_dataloader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=0)

dataloaders = {"train": train_dataloader, "val": val_dataloader}
dataset_sizes = {"train": len(train_dataset), "val": len(val_dataset)}
print(f"Dataset sizes: {dataset_sizes}")

# ========== 6. KHỞI TẠO MÔ HÌNH, LOSS, OPTIMIZER ==========
model = SimpleCNN(num_classes=2).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# ========== 7. HÀM TRAIN ==========
def train_model(model, criterion, optimizer, dataloaders,
                dataset_sizes, num_epochs, device, model_save_path):
    best_val_acc = 0.0

    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print("-" * 20)

        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            correct_predictions = 0
            total_samples = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    _, preds = torch.max(outputs, 1)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                correct_predictions += torch.sum(preds == labels.data)
                total_samples += labels.size(0)

            epoch_loss = running_loss / total_samples
            epoch_acc = correct_predictions.double() / total_samples

            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            if phase == "val" and epoch_acc > best_val_acc:
                best_val_acc = epoch_acc
                torch.save(model.state_dict(), model_save_path)
                print(f"--> Lưu model mới tốt hơn: {model_save_path}")

        print()

    print(f"Best val Acc: {best_val_acc:.4f}")
    return model

# ========== 8. CHẠY TRAIN ==========
print("Bắt đầu huấn luyện mô hình...")
trained_model = train_model(
    model, criterion, optimizer,
    dataloaders, dataset_sizes,
    num_epochs, device, model_save_path
)
print("Huấn luyện hoàn tất.")
print(f"Model tốt nhất lưu tại: {model_save_path}")

from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for inputs, labels in val_dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

print(classification_report(all_labels, all_preds, target_names=["cat","dog"]))

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(all_labels, all_preds)
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

