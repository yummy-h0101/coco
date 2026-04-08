import os
import random
import shutil

# ===== 路径配置 =====
src_img_train = r"F:\coco\train2017"
src_img_val   = r"F:\coco\val2017"

src_label_train = r"F:\coco\train_labels"
src_label_val   = r"F:\coco\val_labels"

dst_root = r"F:\coco_mini"

# ===== 目标数量 =====
train_num = 15000
val_num = 2000

# ===== 自动创建目录 =====
for p in [
    "images/train", "images/val",
    "labels/train", "labels/val"
]:
    os.makedirs(os.path.join(dst_root, p), exist_ok=True)

# ===== 抽样复制函数 =====
def sample_and_copy(img_dir, label_dir, dst_img, dst_label, num):
    imgs = [f for f in os.listdir(img_dir) if f.endswith(".jpg")]
    selected = random.sample(imgs, num)

    for i, img in enumerate(selected):
        if i % 1000 == 0:
            print(f"处理进度: {i}/{num}")

        src_img_path = os.path.join(img_dir, img)
        dst_img_path = os.path.join(dst_img, img)

        label_name = img.replace(".jpg", ".txt")
        src_label_path = os.path.join(label_dir, label_name)
        dst_label_path = os.path.join(dst_label, label_name)

        shutil.copy(src_img_path, dst_img_path)

        if os.path.exists(src_label_path):
            shutil.copy(src_label_path, dst_label_path)
        else:
            open(dst_label_path, "w").close()

# ===== 执行 =====
print("开始处理训练集...")
sample_and_copy(
    src_img_train, src_label_train,
    os.path.join(dst_root, "images/train"),
    os.path.join(dst_root, "labels/train"),
    train_num
)

print("开始处理验证集...")
sample_and_copy(
    src_img_val, src_label_val,
    os.path.join(dst_root, "images/val"),
    os.path.join(dst_root, "labels/val"),
    val_num
)

print("完成！轻量数据集已生成")