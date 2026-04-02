import os

def validate_yolo_labels(images_dir, labels_dir):
    """
    验证 YOLO 标签文件是否合理
    :param images_dir: 图片路径
    :param labels_dir: YOLO 标签路径
    """
    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith((".jpg", ".png"))]
    total_images = len(image_files)
    total_bboxes = 0
    errors = []

    for img_file in image_files:
        txt_file = os.path.splitext(img_file)[0] + ".txt"
        txt_path = os.path.join(labels_dir, txt_file)
        
        if not os.path.exists(txt_path):
            # 没有车辆的图片没有 txt 文件，这里允许
            continue
        
        with open(txt_path, "r") as f:
            lines = f.readlines()
        
        for i, line in enumerate(lines):
            parts = line.strip().split()
            if len(parts) != 5:
                errors.append(f"{txt_file} 行{i+1} 数字不对: {line.strip()}")
                continue
            
            # 检查坐标是否在0~1之间
            class_id, x, y, w, h = parts
            try:
                x, y, w, h = float(x), float(y), float(w), float(h)
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                    errors.append(f"{txt_file} 行{i+1} 坐标超出0~1: {line.strip()}")
            except:
                errors.append(f"{txt_file} 行{i+1} 坐标转换错误: {line.strip()}")
            
        total_bboxes += len(lines)
    
    print(f"[INFO] 图片总数: {total_images}")
    print(f"[INFO] 总 bbox 数量: {total_bboxes}")
    print(f"[INFO] 错误数量: {len(errors)}")
    if errors:
        print("[ERROR] 详细错误如下:")
        for e in errors[:20]:  # 只显示前20个
            print(e)
    else:
        print("[INFO] 所有 YOLO 标签文件验证通过 ✅")


# ============================
# 执行验证
# ============================
train_images_dir = r"F:\coco\train2017"
val_images_dir   = r"F:\coco\val2017"
train_labels_dir = r"F:\coco\train_labels"
val_labels_dir   = r"F:\coco\val_labels"

print("==== 验证训练集 ====")
validate_yolo_labels(train_images_dir, train_labels_dir)

print("\n==== 验证验证集 ====")
validate_yolo_labels(val_images_dir, val_labels_dir)