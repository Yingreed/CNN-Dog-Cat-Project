# predict.py
import torch
from torchvision import transforms
from PIL import Image
import os
from model.model import SimpleCNN
import pandas as pd

# 1. Cấu hình thiết bị và tham số
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {device}")
if device.type == "cuda":
    print("🎮 GPU:", torch.cuda.get_device_name(0))
    print("🧠 Memory Allocated:", torch.cuda.memory_allocated() / 1024**2, "MB")
    print("📦 Memory Cached:", torch.cuda.memory_reserved() / 1024**2, "MB")

# 🔁 Đổi đường dẫn theo máy bạn
model_path = r'D:\Project\Dog_Cat\cat_dog_model.pth'  # ví dụ lưu cùng thư mục predict.py
test_image_dir = r'D:\Project\Dog_Cat\data\test'    # folder ảnh test (đặt ảnh vào đây)
output_csv_path = 'predictions.csv'

image_size = 128

# 2. Transform ảnh test
test_transforms = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 3. Load model đã train
model = SimpleCNN(num_classes=2).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# 4. Hàm dự đoán một ảnh
def predict_image(image_path, model, transform, device):
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        _, predicted_class = torch.max(output, 1)

    return predicted_class.item(), probabilities.cpu().numpy()[0]

# 5. Dự đoán nhiều ảnh và lưu kết quả
predictions_data = []

for image_file in os.listdir(test_image_dir):
    image_path = os.path.join(test_image_dir, image_file)
    if not image_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        continue
    try:
        predicted_class, probabilities = predict_image(image_path, model, test_transforms, device)
        class_name = "dog" if predicted_class == 1 else "cat"
        predictions_data.append({
            'filename': image_file,
            'predicted_class': class_name,
            'cat_probability': probabilities[0],
            'dog_probability': probabilities[1]
        })
        print(f"📷 {image_file} → 🐾 {class_name} | Cat: {probabilities[0]:.4f}, Dog: {probabilities[1]:.4f}")
    except Exception as e:
        print(f"❌ Lỗi ảnh {image_file}: {e}")
        predictions_data.append({
            'filename': image_file,
            'predicted_class': 'error',
            'cat_probability': -1,
            'dog_probability': -1
        })

# 6. Xuất kết quả ra file CSV
predictions_df = pd.DataFrame(predictions_data)
predictions_df.to_csv(output_csv_path, index=False)
print(f"\n✅ Đã lưu kết quả vào: {output_csv_path}")
