import sys
import os
from PyQt5.QtWidgets import (
    QApplication, QLabel, QPushButton, QFileDialog, QWidget,
    QVBoxLayout, QHBoxLayout, QMessageBox, QSlider, QTextEdit
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
import cv2
from ultralytics import YOLO

class YOLOv8LeftImageRightInfo(QWidget):
    def __init__(self):
        super().__init__()

        # 模型路径
        self.model_path = r"F:\coco\runs\detect\runs\train\phase2_small_object\weights\best.pt"
        if not os.path.exists(self.model_path):
            QMessageBox.critical(self, "错误", f"模型文件不存在: {self.model_path}")
            sys.exit(1)

        # 加载模型
        self.model = YOLO(self.model_path)

        # 初始化窗口
        self.setWindowTitle("车型识别检测")
        self.resize(1200, 700)

        # 存储数据
        self.image_paths = []
        self.results_imgs = []
        self.results_info = []
        self.current_index = 0
        self.conf_threshold = 0.2  # 默认置信度

        self.init_ui()

    def init_ui(self):
        """初始化界面布局"""
        main_layout = QHBoxLayout()  # 左右布局

        # ===== 左侧图片显示 =====
        self.image_label = QLabel("请选择图片进行检测")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid black;")
        # 左侧占 2/3
        self.image_label.setMinimumWidth(800)
        main_layout.addWidget(self.image_label)

        # ===== 右侧信息区域 =====
        right_layout = QVBoxLayout()

        # 检测信息输出框
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setMinimumWidth(400)
        right_layout.addWidget(QLabel("检测信息"))
        right_layout.addWidget(self.info_text)

        # 置信度滑块
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setMinimum(0)
        self.conf_slider.setMaximum(100)
        self.conf_slider.setValue(int(self.conf_threshold*100))
        self.conf_slider.setTickInterval(10)
        self.conf_slider.setTickPosition(QSlider.TicksBelow)
        # 置信度标题
        right_layout.addWidget(QLabel("置信度阈值"))

        # 横向布局（滑块 + 数值）
        conf_layout = QHBoxLayout()

        # 滑块
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setMinimum(0)
        self.conf_slider.setMaximum(100)
        self.conf_slider.setValue(int(self.conf_threshold * 100))
        self.conf_slider.setTickInterval(10)
        self.conf_slider.setTickPosition(QSlider.TicksBelow)

        # 👉 数值显示 Label（新增）
        self.conf_value_label = QLabel(f"{self.conf_threshold:.2f}")
        self.conf_value_label.setFixedWidth(50)

        # 👉 绑定滑块变化事件（实时更新数值）
        self.conf_slider.valueChanged.connect(self.update_conf_label)

        # 加入布局
        conf_layout.addWidget(self.conf_slider)
        conf_layout.addWidget(self.conf_value_label)

        right_layout.addLayout(conf_layout)

        # 检测控制按钮
        self.detect_btn = QPushButton("重新检测")
        self.detect_btn.clicked.connect(self.redetect)
        right_layout.addWidget(self.detect_btn)

        # 图片翻页按钮
        self.prev_btn = QPushButton("上一张")
        self.prev_btn.clicked.connect(self.prev_image)
        self.prev_btn.setEnabled(False)

        self.next_btn = QPushButton("下一张")
        self.next_btn.clicked.connect(self.next_image)
        self.next_btn.setEnabled(False)

        self.save_btn = QPushButton("保存当前图片")
        self.save_btn.clicked.connect(self.save_result)
        self.save_btn.setEnabled(False)

        # 多图加载按钮
        self.load_btn = QPushButton("选择多张图片")
        self.load_btn.clicked.connect(self.load_images)

        right_layout.addWidget(self.load_btn)
        right_layout.addWidget(self.prev_btn)
        right_layout.addWidget(self.next_btn)
        right_layout.addWidget(self.save_btn)

        main_layout.addLayout(right_layout)

        self.setLayout(main_layout)

    # ===== 功能函数 =====
    def load_images(self):
        """选择多张图片进行检测"""
        files, _ = QFileDialog.getOpenFileNames(self, "选择图片", "", "图片 (*.jpg *.png *.jpeg)")
        if not files:
            return

        self.image_paths = files
        self.current_index = 0
        self.prev_btn.setEnabled(True)
        self.next_btn.setEnabled(True)
        self.save_btn.setEnabled(True)
        self.redetect()  # 首次检测

    def redetect(self):
        """根据滑块置信度进行检测"""
        if not self.image_paths:
            return
        self.conf_threshold = self.conf_slider.value() / 100  # 获取滑块值
        self.results_imgs = []
        self.results_info = []

        for f in self.image_paths:
            results = self.model(f, conf=self.conf_threshold)
            r = results[0]
            img = r.plot()
            self.results_imgs.append(img)

            # 解析检测信息
            info_text = ""
            class_count = {}
            if r.boxes is not None:
                boxes = r.boxes
                for cls, conf in zip(boxes.cls, boxes.conf):
                    cls_id = int(cls)
                    name = self.model.names[cls_id]
                    confidence = float(conf)
                    info_text += f"{name} {confidence:.2f}\n"
                    class_count[name] = class_count.get(name, 0) + 1

            summary = "统计结果:\n" + "\n".join(f"{k} × {v}" for k,v in class_count.items())
            self.results_info.append(summary + "\n详细信息:\n" + info_text)

        self.show_image()

    def show_image(self):
        """显示当前图像和信息"""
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
        self.image_label.setPixmap(pixmap)
        self.info_text.setText(self.results_info[self.current_index])
        self.setWindowTitle(f"第 {self.current_index+1} / {len(self.results_imgs)} 张")

    def prev_image(self):
        if self.current_index > 0:
            self.current_index -= 1
            self.show_image()

    def next_image(self):
        if self.current_index < len(self.results_imgs) - 1:
            self.current_index += 1
            self.show_image()

    def save_result(self):
        img = self.results_imgs[self.current_index]
        save_path, _ = QFileDialog.getSaveFileName(
            self, "保存图片", f"result_{self.current_index}.jpg",
            "JPEG (*.jpg);;PNG (*.png)"
        )
        if save_path:
            cv2.imwrite(save_path, img)
            QMessageBox.information(self, "成功", f"已保存到 {save_path}")
            
            
    def update_conf_label(self):
        """滑块变化时更新显示数值"""
        value = self.conf_slider.value() / 100
        self.conf_value_label.setText(f"{value:.2f}")
        

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = YOLOv8LeftImageRightInfo()
    window.show()
    sys.exit(app.exec_())