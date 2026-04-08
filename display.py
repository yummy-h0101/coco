import sys
import os
from PyQt5.QtWidgets import QApplication, QLabel, QPushButton, QFileDialog, QWidget, QVBoxLayout, QHBoxLayout, QMessageBox
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
import cv2
from ultralytics import YOLO

class YOLOv8Detector(QWidget):
    def __init__(self):
        super().__init__()
        self.model_path = r"F:\coco\runs\detect\runs\train\phase2_small_object\weights\best.pt"

        if not os.path.exists(self.model_path):
            QMessageBox.critical(self, "错误", f"模型文件不存在: {self.model_path}")
            sys.exit(1)

        self.model = YOLO(self.model_path)

        self.setWindowTitle("YOLOv8 Multi Image Detector")
        self.resize(900, 650)

        self.image_paths = []
        self.results_imgs = []
        self.current_index = 0
        
        self.results_info = []

        self.init_ui()

    def init_ui(self):
        self.layout = QVBoxLayout()

        self.image_label = QLabel("请选择多张图片进行检测")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid black;")
        self.layout.addWidget(self.image_label)

        # 按钮
        self.button_layout = QHBoxLayout()

        self.load_btn = QPushButton("选择多张图片")
        self.load_btn.clicked.connect(self.load_images)

        self.prev_btn = QPushButton("上一张")
        self.prev_btn.clicked.connect(self.prev_image)
        self.prev_btn.setEnabled(False)

        self.next_btn = QPushButton("下一张")
        self.next_btn.clicked.connect(self.next_image)
        self.next_btn.setEnabled(False)

        self.save_btn = QPushButton("保存当前图片")
        self.save_btn.clicked.connect(self.save_result)
        self.save_btn.setEnabled(False)

        self.button_layout.addWidget(self.load_btn)
        self.button_layout.addWidget(self.prev_btn)
        self.button_layout.addWidget(self.next_btn)
        self.button_layout.addWidget(self.save_btn)

        self.layout.addLayout(self.button_layout)
        self.setLayout(self.layout)
        
        self.info_label = QLabel("检测信息将在这里显示")
        self.info_label.setAlignment(Qt.AlignLeft)
        self.info_label.setStyleSheet("border: 1px solid gray; padding: 5px;")
        self.layout.addWidget(self.info_label)

    # 🔥 多图加载
    def load_images(self):
        files, _ = QFileDialog.getOpenFileNames(self, "选择图片", "", "图片 (*.jpg *.png *.jpeg)")

        if files:
            self.image_paths = files
            self.results_imgs = []
            
            for f in files:
                results = self.model(f, conf=0.2)
                r = results[0]

                img = r.plot()
                self.results_imgs.append(img)

                # ====== 新增：解析检测信息 ======
                info_text = ""
                class_count = {}

                if r.boxes is not None:
                    boxes = r.boxes
                    for cls, conf in zip(boxes.cls, boxes.conf):
                        cls_id = int(cls)
                        name = self.model.names[cls_id]
                        confidence = float(conf)

                        info_text += f"{name} {confidence:.2f}\n"

                        if name not in class_count:
                            class_count[name] = 0
                        class_count[name] += 1

                summary = "统计结果:\n"
                for k, v in class_count.items():
                    summary += f"{k} × {v}\n"

                self.results_info.append(summary + "\n详细信息:\n" + info_text)
            

            # for f in files:
            #     results = self.model(f, conf=0.2)
            #     img = results[0].plot()
            #     self.results_imgs.append(img)

            self.current_index = 0
            self.show_image()

            self.prev_btn.setEnabled(True)
            self.next_btn.setEnabled(True)
            self.save_btn.setEnabled(True)

    # 显示图片
    def show_image(self):
        img = self.results_imgs[self.current_index]
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w

        qt_img = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img).scaled(
            self.image_label.width(),
            self.image_label.height(),
            Qt.KeepAspectRatio
        )
        
        self.info_label.setText(self.results_info[self.current_index])

        self.image_label.setPixmap(pixmap)
        self.setWindowTitle(f"第 {self.current_index+1} / {len(self.results_imgs)} 张")

    # 上一张
    def prev_image(self):
        if self.current_index > 0:
            self.current_index -= 1
            self.show_image()

    # 下一张
    def next_image(self):
        if self.current_index < len(self.results_imgs) - 1:
            self.current_index += 1
            self.show_image()

    # 保存
    def save_result(self):
        img = self.results_imgs[self.current_index]

        save_path, _ = QFileDialog.getSaveFileName(
            self, "保存图片", f"result_{self.current_index}.jpg",
            "JPEG (*.jpg);;PNG (*.png)"
        )

        if save_path:
            cv2.imwrite(save_path, img)
            QMessageBox.information(self, "成功", "已保存！")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = YOLOv8Detector()
    window.show()
    sys.exit(app.exec_())