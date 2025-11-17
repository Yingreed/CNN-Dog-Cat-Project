# prepare_yolo_data.py
from pathlib import Path
import shutil
import random
import pandas as pd

# ----------------- CẤU HÌNH -----------------
ROOT = Path(__file__).resolve().parent

IMG_SRC_DIR = ROOT / "data" / "train"           # ảnh gốc
CSV_PATH    = ROOT / "lable" / "lables.csv"     # file nhãn

YOLO_ROOT   = ROOT / "yolo_data"
IMG_TRAIN   = YOLO_ROOT / "images" / "train"
IMG_VAL     = YOLO_ROOT / "images" / "val"
LBL_TRAIN   = YOLO_ROOT / "labels" / "train"
LBL_VAL     = YOLO_ROOT / "labels" / "val"

VAL_RATIO = 0.2          # 20% ảnh cho val
RANDOM_SEED = 42

# TÊN CỘT trong lables.csv – CẦN ĐÚNG VỚI FILE CỦA BẠN
IMAGE_COL = "filename"   # ví dụ: "filename", "image", "id" ...
LABEL_COL = "label"      # ví dụ: "label", "class" ...

# ----------------- CHUẨN BỊ THƯ MỤC -----------------
for d in [IMG_TRAIN, IMG_VAL, LBL_TRAIN, LBL_VAL]:
    d.mkdir(parents=True, exist_ok=True)

# ----------------- ĐỌC CSV NHÃN -----------------
if not CSV_PATH.is_file():
    print(f"Không tìm thấy file CSV: {CSV_PATH}")
    raise SystemExit

df = pd.read_csv(CSV_PATH)

if IMAGE_COL not in df.columns or LABEL_COL not in df.columns:
    print("Không đủ dữ liệu để xác minh cột IMAGE_COL / LABEL_COL trong lables.csv")
    print("Kiểm tra lại tên cột và sửa 2 biến IMAGE_COL, LABEL_COL trong script.")
    raise SystemExit

# xác định class name và map sang id (YOLO yêu cầu int)
labels_series = df[LABEL_COL].astype(str)
class_names = sorted(labels_series.unique())
name2id = {name: idx for idx, name in enumerate(class_names)}
print("Class mapping (YOLO id → tên trong CSV):")
for name, idx in name2id.items():
    print(f"  {idx}: {name}")

# ----------------- GHÉP ẢNH + NHÃN -----------------
random.seed(RANDOM_SEED)

items = []   # (path_to_image, class_id)

EXTS = [".jpg", ".jpeg", ".png", ".bmp"]

for _, row in df.iterrows():
    img_key = str(row[IMAGE_COL])
    label_name = str(row[LABEL_COL])
    cls_id = name2id[label_name]

    # Nếu img_key đã có đuôi thì dùng thẳng, ngược lại thử các đuôi phổ biến
    candidates = []
    if "." in Path(img_key).name:
        candidates.append(IMG_SRC_DIR / img_key)
    else:
        for ext in EXTS:
            candidates.append(IMG_SRC_DIR / f"{img_key}{ext}")

    img_path = None
    for p in candidates:
        if p.is_file():
            img_path = p
            break

    if img_path is None:
        # ảnh không tồn tại trong data/train → bỏ qua
        continue

    items.append((img_path, cls_id))

total_imgs = len(items)
print(f"Tổng số ảnh dùng được: {total_imgs}")
if total_imgs == 0:
    print("Không đủ dữ liệu để xử lý.")
    raise SystemExit

# ----------------- CHIA TRAIN / VAL -----------------
random.shuffle(items)
n_val = int(total_imgs * VAL_RATIO)
val_items = items[:n_val]
train_items = items[n_val:]


def copy_and_label(pairs, img_dst: Path, lbl_dst: Path):
    """
    Copy ảnh và tạo file .txt YOLO:
    bbox giả định chiếm toàn bộ ảnh: x_center=0.5, y_center=0.5, width=1.0, height=1.0
    """
    for img_path, cls_id in pairs:
        # copy ảnh
        dst_img = img_dst / img_path.name
        shutil.copy2(img_path, dst_img)

        # tạo label
        lbl_path = lbl_dst / f"{img_path.stem}.txt"
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write(f"{cls_id} 0.5 0.5 1.0 1.0\n")


copy_and_label(train_items, IMG_TRAIN, LBL_TRAIN)
copy_and_label(val_items, IMG_VAL, LBL_VAL)

print(f"Đã copy Train: {len(train_items)} ảnh")
print(f"Đã copy Val  : {len(val_items)} ảnh")
print("Hoàn tất đổ dữ liệu vào yolo_data/")
