import sys, torch, psutil
from PySide6.QtWidgets import QApplication,QWidget,QVBoxLayout,QLabel,QPushButton,QFileDialog,QPlainTextEdit,QSpinBox
from PySide6.QtCore import QProcess
class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('AI Foundry 0.1')
        self.resize(800,550)
        l=QVBoxLayout(self)
        l.addWidget(QLabel('AI Foundry | Entrenamiento local'))
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
        l.addWidget(QLabel(f'{gpu} | RAM: {psutil.virtual_memory().total/2**30:.1f} GiB'))
        self.steps=QSpinBox(); self.steps.setRange(1,1000000); self.steps.setValue(100)
        l.addWidget(QLabel('Pasos de entrenamiento')); l.addWidget(self.steps)
        self.log=QPlainTextEdit(); self.log.setReadOnly(True)
        self.start=QPushButton('Seleccionar dataset y entrenar'); l.addWidget(self.start)
        l.addWidget(self.log)
        self.proc=QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(lambda:self.log.appendPlainText(bytes(self.proc.readAllStandardOutput()).decode('utf-8','replace')))
        self.proc.finished.connect(lambda code,status:(self.start.setEnabled(True),self.log.appendPlainText(f'Proceso terminado: {code}')))
        self.start.clicked.connect(self.run)
    def run(self):
        f,_=QFileDialog.getOpenFileName(self,'Dataset','','Texto (*.txt);;Todos (*)')
        if f:
            self.start.setEnabled(False)
            self.proc.start(sys.executable,['train.py',f,'--steps',str(self.steps.value())])
app=QApplication(sys.argv)
w=Window(); w.show()
sys.exit(app.exec())