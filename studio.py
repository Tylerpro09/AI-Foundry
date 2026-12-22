import sys, json
from pathlib import Path
from PySide6.QtWidgets import *
from PySide6.QtCore import QProcess
import torch

class Studio(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Foundry Studio")
        self.resize(1000,650)
        root=QHBoxLayout(self)
        nav=QListWidget()
        nav.addItems(["Crear IA","Monitor"])
        nav.setFixedWidth(170)
        root.addWidget(nav)
        pages=QStackedWidget()
        root.addWidget(pages)
        nav.currentRowChanged.connect(pages.setCurrentIndex)
        page=QWidget(); pages.addWidget(page)
        form=QFormLayout(page)
        form.addRow(QLabel("Crea tu modelo local"))
        form.addRow("Hardware",QLabel(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"))
        self.profile=QComboBox(); self.profile.addItems(["Ligero","Equilibrado","Personalizado"])
        form.addRow("Perfil",self.profile)
        self.fields={}
        for k,v,maximum in [("dim",128,4096),("heads",4,64),("layers",4,48),("context",128,8192),("batch",4,128),("steps",100,10000000)]:
            s=QSpinBox(); s.setRange(1,maximum); s.setValue(v); self.fields[k]=s; form.addRow(k,s)
        self.profile.currentIndexChanged.connect(self.preset)
        self.dataset=QLineEdit(); self.output=QLineEdit()
        for label,field,save in [("Dataset TXT",self.dataset,False),("Checkpoint",self.output,True)]:
            row=QHBoxLayout(); row.addWidget(field); b=QPushButton("Elegir"); row.addWidget(b)
            b.clicked.connect(lambda checked=False,f=field,s=save:self.choose(f,s)); form.addRow(label,row)
        self.prec=QComboBox(); self.prec.addItems(["auto","fp32","fp16","bf16"]); form.addRow("Precisión",self.prec)
        self.start=QPushButton("Entrenar"); self.resume=QPushButton("Reanudar"); self.pause=QPushButton("Pausar y guardar"); self.pause.setEnabled(False)
        for b in [self.start,self.resume,self.pause]: form.addRow(b)
        monitor=QWidget(); pages.addWidget(monitor); layout=QVBoxLayout(monitor)
        self.metrics=QLabel("Sin entrenamiento"); layout.addWidget(self.metrics)
        self.progress=QProgressBar(); layout.addWidget(self.progress)
        self.log=QPlainTextEdit(); self.log.setReadOnly(True); layout.addWidget(self.log)
        self.proc=QProcess(self); self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.read)
        self.proc.finished.connect(self.finished)
        self.proc.errorOccurred.connect(lambda _: self.finished(-1,None) if self.proc.state()==QProcess.NotRunning else None)
        self.start.clicked.connect(lambda:self.run(False)); self.resume.clicked.connect(lambda:self.run(True)); self.pause.clicked.connect(self.request_pause)
        self.nav=nav; nav.setCurrentRow(0)
        self.buffer=""
    def preset(self,i):
        if i<2:
            for k,v in zip(["dim","heads","layers","context","batch"],[(128,4,4,128,4),(256,8,6,256,4)][i]): self.fields[k].setValue(v)
    def choose(self,f,save):
        name,_=(QFileDialog.getSaveFileName(self,"Checkpoint","","Checkpoint (*.pt)") if save else QFileDialog.getOpenFileName(self,"Dataset","","Texto (*.txt)"))
        if name:f.setText(name)
    def run(self,resume):
        if not self.dataset.text() or not self.output.text() or not Path(self.dataset.text()).is_file():
            QMessageBox.warning(self,"Datos","Selecciona dataset y checkpoint"); return
        self.active_output=Path(self.output.text()).resolve()
        if self.active_output.exists()!=resume:
            QMessageBox.warning(self,"Checkpoint","Elige un checkpoint existente para reanudar o una ruta nueva para iniciar."); return
        if self.fields["dim"].value()%self.fields["heads"].value():
            QMessageBox.warning(self,"Modelo","La dimensión debe ser divisible por las cabezas."); return
        args=[str(Path(__file__).with_name("trainer_v2.py")),str(Path(self.dataset.text()).resolve()),"--output",str(self.active_output),"--precision",self.prec.currentText()]
        for k,s in self.fields.items():args.extend(["--"+k,str(s.value())])
        if resume:args.append("--resume")
        self.buffer=""; self.start.setEnabled(False); self.resume.setEnabled(False); self.pause.setEnabled(True); self.nav.setCurrentRow(1)
        self.proc.start(sys.executable,args)
    def request_pause(self):
        Path(str(self.active_output)+".pause").touch(); self.pause.setEnabled(False)
    def read(self):
        self.buffer+=bytes(self.proc.readAllStandardOutput()).decode("utf-8","replace")
        while "\n" in self.buffer:
            line,self.buffer=self.buffer.split("\n",1); self.log.appendPlainText(line)
            try:
                m=json.loads(line); self.progress.setMaximum(m["total"]); self.progress.setValue(m["step"])
                self.metrics.setText(f'Loss: {m["loss"]:.4f} | {m["tokens_per_second"]:.0f} tok/s | {m["precision"]} | VRAM: {m["vram"]/2**20:.0f} MiB')
            except (ValueError,KeyError):pass
    def finished(self,code,status):
        self.read(); self.log.appendPlainText(self.buffer+f"\nSalida: {code}"); self.start.setEnabled(True); self.resume.setEnabled(True); self.pause.setEnabled(False)
    def closeEvent(self,event):
        if self.proc.state()!=QProcess.NotRunning:
            QMessageBox.information(self,"Entrenamiento activo","Pausa y espera a que se guarde antes de cerrar."); event.ignore()
        else:event.accept()

if __name__=="__main__":
    app=QApplication(sys.argv); w=Studio(); w.show(); sys.exit(app.exec())
