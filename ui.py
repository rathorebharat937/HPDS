import sys
import subprocess  # To run other pyhton commands from code
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QLabel

def run_program(filename): 
    subprocess.Popen(["python3", filename])

class Launcher(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Huamn Body Posture")
        self.setStyleSheet("background-color: grey; color: white; font-size: 18px;")
        self.setGeometry(100, 100, 400, 400)
        
        layout = QVBoxLayout()
        
        title = QLabel("Human Posture & Exercise Detection System")
        title.setStyleSheet("font-size: 24px; font-weight: bold;")
        layout.addWidget(title)

        programs = [
            ("Sitting", "sittingw.py"),
            ("Pushup", "pushupw.py"),
            ("Bicep", "bicepw.py"),
            ("Squat", "squatw.py"),
        ]
        
        for name, file in programs:
            btn = QPushButton(name)
            btn.setStyleSheet("padding: 10px;")
            btn.clicked.connect(lambda checked, f=file: run_program(f))
            layout.addWidget(btn)

        self.setLayout(layout)

app = QApplication(sys.argv)
window = Launcher()
window.show()
sys.exit(app.exec_())
