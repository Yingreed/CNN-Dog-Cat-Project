# predict.py
import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import pandas as pd

# ===== 1. Định nghĩa đúng kiến trúc SimpleCNN (giống file train.py) =====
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

# ===== 2. Cấu hình thiết bị và đường dẫn =====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_path = r"F:\Project\Dog_Cat\cat_dog_model.pth"
test_image_dir = r"F:\Project\Dog_Cat\data\test"
output_csv_path = r"F:\Project\Dog_Cat\predictions.csv"

if not os.path.exists(model_path):
    raise FileNotFoundError(f"Không tìm thấy file model: {model_path}")
if not os.path.exists(test_image_dir):
    raise FileNotFoundError(f"Không tìm thấy thư mục test: {test_image_dir}")

image_size = 128

# ===== 3. Transform ảnh test =====
#chuẩn hoá ảnh giống như lúc train model 
test_transforms = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ===== 4. Load model =====
model = SimpleCNN(num_classes=2).to(device)
state_dict = torch.load(model_path, map_location=device)
model.load_state_dict(state_dict)
model.eval()

# ===== 5. Hàm dự đoán 1 ảnh =====
def predict_image(image_path, model, transform, device):
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        _, predicted_class = torch.max(output, 1)

    return predicted_class.item(), probabilities.cpu().numpy()[0]

# ===== 6. Dự đoán cả folder test và lưu CSV =====
predictions_data = []

for image_file in os.listdir(test_image_dir):
    if not image_file.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue

    image_path = os.path.join(test_image_dir, image_file)

    try:
        predicted_class, probabilities = predict_image(
            image_path, model, test_transforms, device
        )
        class_name = "dog" if predicted_class == 1 else "cat"  # 0: cat, 1: dog

        predictions_data.append({
            'filename': image_file,
            'predicted_class': class_name,
            'cat_probability': float(probabilities[0]),
            'dog_probability': float(probabilities[1]),
        })

        print(
            f"{image_file}: {class_name} "
            f"(cat={probabilities[0]:.4f}, dog={probabilities[1]:.4f})"
        )

    except Exception as e:
        print(f"Lỗi ảnh {image_file}: {e}")
        predictions_data.append({
            'filename': image_file,
            'predicted_class': 'error',
            'cat_probability': -1,
            'dog_probability': -1,
        })

predictions_df = pd.DataFrame(predictions_data)
predictions_df.to_csv(output_csv_path, index=False)
print("Done:", output_csv_path)
