# -*- coding: utf-8 -*-
"""
Created on Fri Jun 19 11:08:06 2026

@author: WoojaeButterworth
"""

from PySide6.QtWidgets import QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QPushButton, QListWidget, QApplication
from PySide6.QtWidgets import QFileDialog, QMessageBox, QMenuBar, QMenu, QScrollBar, QLabel
from PySide6.QtGui import QAction, QImage, QPixmap
from PySide6.QtCore import Qt
import pyqtgraph as pg
from readExtensions import readNsx, readRhs
import re, sys, os
import numpy as np

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("NimsNeuro")        
        self.ui_menubar()
        self.ui_mainWindow()
        
        self.t = []
        self.channels = []
        self.data = []
        self.sampling_rate = 0
        
        self.interval_chan2chan = 10000
        
    
    def ui_menubar(self):
        menubar = QMenuBar(self)
        #Menu "File"
        menu_file = QMenu(menubar)
        menu_file.setTitle("File")
        
        action_file_open = QAction(self)
        action_file_open.setText("Open")
        action_file_open.triggered.connect(self.action_file_open_triggered)
        action_file_open.setIconVisibleInMenu(False)
        menu_file.addAction(action_file_open)
        
        action_file_save = QAction(self)
        action_file_save.triggered.connect(self.action_file_save_triggered)
        action_file_save.setText("Save")
        action_file_save.setIconVisibleInMenu(False)
        menu_file.addAction(action_file_save)
        
        menubar.addMenu(menu_file)
        
        #Menu "Options"
        menu_options = QMenu(menubar)
        menu_options.setTitle("Options")
        
        menubar.addMenu(menu_options)
        
        #Menu "Tools"
        menu_tools = QMenu(menubar)
        menu_tools.setTitle("Tools")
        
        menubar.addMenu(menu_tools)
        
        self.setMenuBar(menubar)
    
    def ui_mainWindow(self):
        central = QWidget()
        self.setCentralWidget(central)
        
        self.plotWidget = nPlotWidget(self)
        
        self.scrollbar_v = QScrollBar(Qt.Orientation.Vertical,self)
        self.scrollbar_v.valueChanged.connect(self.scrollbar_v_valueChanged)
        
        self.scrollbar_h = QScrollBar(Qt.Orientation.Horizontal,self)
        self.scrollbar_h.valueChanged.connect(self.scrollbar_h_valueChanged)
        
        layout = QVBoxLayout()
        
        col1 = QHBoxLayout()
        col1.addWidget(self.plotWidget)
        col1.addWidget(self.scrollbar_v)
        
        layout.addLayout(col1)
        layout.addWidget(self.scrollbar_h)
        
        central.setLayout(layout)
    
    def action_file_open_triggered(self):
        file_name, isOpened = QFileDialog.getOpenFileName(
            self,           # parent
            "Load data",    # title
            "",             # content
            "All files (*.*)"
            )
        if isOpened:
            print(file_name)
            filetype = file_name.split('.')[-1]
            
            if re.compile('ns\\d').match(filetype):
                nsx = readNsx(file_name)
    
                self.channels = nsx['elec_ids']
                self.data = np.array(nsx['data'][0],dtype=np.float32)
                self.sampling_rate = nsx['samp_per_s']
                
                numpoints = nsx['data_headers'][0]['NumDataPoints']   
                tick = 1/self.sampling_rate
                self.t = np.linspace(0,tick*numpoints,numpoints)
                
                """
                print(self.channels)
                print(self.data)
                print(self.sampling_rate)
                print(self.t)
                """
                
                self.plotWidget.updatePlot()
            
            elif filetype == "rhs":
                rhs = readRhs(file_name)
                
                self.channels = [i+1 for i in range(len(rhs['amplifier_channels']))]
                print(self.channels)
                self.t = rhs['t']
                self.data = rhs['amplifier_data']
                self.sampling_rate = rhs['frequency_parameters']['amplifier_sample_rate']
                
                """
                print(self.channels)
                print(self.data)
                print(self.sampling_rate)
                print(self.t)
                """
                
                self.plotWidget.updatePlot()
                
            else: 
                QMessageBox.warning(self, "Unsupported datafile", "Failed to open file.")
                
        else:
            QMessageBox.warning(self, "Load failure", "Failed to open file.")
    
    def action_file_save_triggered(self):
        print("File save triggered")
    
    def scrollbar_h_valueChanged(self,value=0):
        print(f"h value changed: {value}")
    
    def scrollbar_v_valueChanged(self,value=0):
        print(f"v value changed: {value}")

class nPlotWidget(pg.PlotWidget):
    def __init__(self, parent=None):
        self.mainWindow = parent
        super().__init__(parent)
        self.plotItem.setDownsampling(ds=True, auto=True, mode='peak')
        self.plotItem.setClipToView(True)
        self.setXRange(0,10)
        
    def updatePlot(self):
        self.plotItem.clear()
        for channel in self.mainWindow.channels:
            self.plot(self.mainWindow.t,
                      self.mainWindow.data[channel-1] - self.mainWindow.interval_chan2chan*(channel-1), 
                      pen=(channel-1,len(self.mainWindow.channels))
                      )
    
        

app = QApplication.instance()
if not app:
    app = QApplication(sys.argv)

# 2. Initialize and display your GUI window
window = MainWindow()
window.show()

# 3. Only trigger sys.exit if you own the primary execution sequence
# (Avoid sys.exit inside environments like Jupyter Notebooks or plugin hosts)
app.exec()