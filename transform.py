import os
import json

# ============================
# 1️⃣ 数据路径设置
# ============================
# 图片路径
train_images_dir = r"F:\coco\train2017"
val_images_dir   = r"F:\coco\val2017"
annotations_dir  = r"F:\coco\annotations"

# COCO JSON 文件
train_json = os.path.join(annotations_dir, "instances_train2017.json")
val_json   = os.path.join(annotations_dir, "instances_val2017.json")

# YOLO 标签输出路径
train_labels_dir = r"F:\coco\train_labels"
val_labels_dir   = r"F:\coco\val_labels"

# 创建输出文件夹（如果不存在）
os.makedirs(train_labels_dir, exist_ok=True)
os.makedirs(val_labels_dir, exist_ok=True)

# ============================
# 2️⃣ 类别映射 COCO ID -> YOLO ID
# ============================
category_mapping = {
    2: 0,  # bicycle
    3: 1,  # car
    4: 2,  # motorcycle
    6: 3,  # bus
    8: 4   # truck
}

# ============================
# 3️⃣ 定义函数：生成 YOLO 标签
# ============================
def generate_yolo_labels(coco_json_path, output_dir):
    """
    读取 COCO JSON，并生成 YOLO 标签文件
    :param coco_json_path: JSON 标注路径
    :param output_dir: 输出 YOLO txt 文件夹
    """
    # 读取 JSON
    with open(coco_json_path, "r") as f:
        data = json.load(f)
    
    # 创建 image_id -> (file_name, width, height) 映射
    images_dict = {img["id"]: (img["file_name"], img["width"], img["height"]) for img in data["images"]}
    
    # image_id -> list of YOLO bbox
    image_bboxes = {}
    
    # 遍历 annotations
    for ann in data["annotations"]:
        coco_cat_id = ann["category_id"]
        if coco_cat_id not in category_mapping:
            continue  # 只保留5类车辆
        
        yolo_cat_id = category_mapping[coco_cat_id]
        image_id    = ann["image_id"]
        x, y, w, h = ann["bbox"]
        
        # 获取图片宽高
        _, img_w, img_h = images_dict[image_id]
        
        # YOLO 归一化坐标
        x_center = (x + w / 2) / img_w
        y_center = (y + h / 2) / img_h
        w_norm   = w / img_w
        h_norm   = h / img_h
        
        line = f"{yolo_cat_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"
        
        if image_id not in image_bboxes:
            image_bboxes[image_id] = []
        image_bboxes[image_id].append(line)
    
    # 写入 txt 文件
    for image_id, lines in image_bboxes.items():
        file_name, _, _ = images_dict[image_id]
        txt_name = os.path.splitext(file_name)[0] + ".txt"
        txt_path = os.path.join(output_dir, txt_name)
        with open(txt_path, "w") as f:
            f.write("\n".join(lines))
    
    print(f"[INFO] 完成生成 {output_dir} 的 YOLO 标签，共 {len(image_bboxes)} 张图片有车辆。")

# ============================
# 4️⃣ 执行函数：训练集 + 验证集
# ============================
generate_yolo_labels(train_json, train_labels_dir)
generate_yolo_labels(val_json, val_labels_dir)

print("[INFO] 所有 YOLO 标签生成完成 ✅")