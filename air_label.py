import os

# ----------------------------
# 配置区域（按你的数据集修改）
# ----------------------------
dataset_root = r"F:\coco"  # 数据集根目录
train_folder = os.path.join(dataset_root, "train2017")
val_folder = os.path.join(dataset_root, "val2017")
valid_classes = set(range(5))  # 0:bicycle, 1:car, 2:motorcycle, 3:bus, 4:truck

# ----------------------------
# 函数：检查并生成空标签
# ----------------------------
def check_and_fix(folder):
    img_files = [f for f in os.listdir(folder) if f.endswith(".jpg") or f.endswith(".png")]
    total_imgs = len(img_files)
    txt_created = 0
    invalid_labels = 0
    for img in img_files:
        txt_path = os.path.join(folder, img.rsplit(".", 1)[0] + ".txt")
        # 生成空标签
        if not os.path.exists(txt_path):
            open(txt_path, "w").close()
            txt_created += 1
        else:
            # 检查类别编号是否正确
            with open(txt_path, "r") as f:
                lines = f.readlines()
            for line in lines:
                if line.strip() == "":
                    continue
                cls_id = int(line.strip().split()[0])
                if cls_id not in valid_classes:
                    invalid_labels += 1
                    print(f"[错误类别] {txt_path}: {cls_id}")

    print(f"\n文件夹: {folder}")
    print(f"总图片数量: {total_imgs}")
    print(f"生成空标签文件: {txt_created}")
    print(f"发现非法类别标签: {invalid_labels}\n")

# ----------------------------
# 执行检查
# ----------------------------
check_and_fix(train_folder)
check_and_fix(val_folder)