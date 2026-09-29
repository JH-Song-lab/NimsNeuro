# -*- coding: utf-8 -*-
"""
Created on Fri Jun 19 11:08:06 2026

@author: WoojaeButterworth
"""

from PySide6.QtWidgets import QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QPushButton, QListWidget, QApplication, QSpacerItem
from PySide6.QtWidgets import QFileDialog, QMessageBox, QMenuBar, QMenu, QScrollBar, QLabel, QTabWidget, QFrame, QCheckBox, QLineEdit
from PySide6.QtWidgets import QScrollArea, QGridLayout, QComboBox, QGraphicsRectItem, QSizePolicy
from PySide6.QtGui import QAction, QImage, QPixmap, QIcon, QIntValidator, QDoubleValidator, QPen, QBrush, QColor, QSurfaceFormat, QKeyEvent
from PySide6.QtCore import Qt, Slot, Signal, QPoint, QEvent, QObject, QCoreApplication

import pyqtgraph as pg
import pyqtgraph.opengl as gl
from readExtensions import readNsx, readRhs, readSmr, readTDT, readCsv
import re, sys, os
import numpy as np
from scipy import signal, integrate
import matplotlib.pyplot as plt


# On Windows, Qt's default QOpenGLWidget backend is often ANGLE (GL ES), so
# request desktop GL as early as possible (only effective if no QApplication
# has been created yet).
QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL, True)

def _glCompatFormat():
    """Core-profile OpenGL 3.3 QSurfaceFormat for pyqtgraph.opengl.

    pyqtgraph's GLViewWidget only creates/binds the VAO its shader-based
    items (GLLinePlotItem, GLMeshItem, ...) need via glVertexAttribPointer
    when the negotiated profile is Core (see its initializeGL()). Requesting
    Compatibility profile skips that VAO setup and glVertexAttribPointer
    fails with GL_INVALID_OPERATION on drivers that don't provide a default
    VAO, which is what caused a fully black GLViewWidget here.
    """
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    return fmt

def _cluster_cov_inv(in_cluster):
    cov = np.atleast_2d(np.cov(in_cluster, rowvar=False))
    try:
        return np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(cov)

def _mahalanobis_sq(points, mean, inv_cov):
    diff = points - mean
    return np.einsum('ij,jk,ik->i', diff, inv_cov, diff)

def isolation_distance(features, labels, k):
    """Harris et al. 2001. D^2 of the n_c-th closest 'noise' spike to cluster k's centroid."""
    in_cluster = features[labels == k]
    out_cluster = features[labels != k]
    n_c = len(in_cluster)
    if n_c < 2 or len(out_cluster) < n_c:
        return float('nan')
    inv_cov = _cluster_cov_inv(in_cluster)
    d2 = _mahalanobis_sq(out_cluster, in_cluster.mean(axis=0), inv_cov)
    return float(np.sort(d2)[n_c - 1])

def l_ratio(features, labels, k):
    """Schmitzer-Torbert et al. 2005."""
    from scipy.stats import chi2
    in_cluster = features[labels == k]
    out_cluster = features[labels != k]
    n_c = len(in_cluster)
    if n_c < 2 or len(out_cluster) == 0:
        return float('nan')
    inv_cov = _cluster_cov_inv(in_cluster)
    d2 = _mahalanobis_sq(out_cluster, in_cluster.mean(axis=0), inv_cov)
    dof = features.shape[1]
    return float(np.sum(1 - chi2.cdf(d2, dof)) / n_c)

class NData:
    def __init__(self, name='', channels=[], data=[], t=[], sampling_rate=0):
        self.name = name
        self.channels = channels
        self.data = data
        self.t = t
        self.sampling_rate = sampling_rate
        
class nEventFilter(QObject):
    sigKeyPlusPressed = Signal()
    sigKeyMinusPressed = Signal()
    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.KeyPress:
            if event.key() == Qt.Key.Key_Minus:
                self.sigKeyMinusPressed.emit()
                return True
            elif event.key() == Qt.Key.Key_Plus:
                self.sigKeyPlusPressed.emit()
                return True
        
        return super().eventFilter(watched, event)

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("NimsNeuro")        

        self.tab_widget = QTabWidget()
        tabBar = self.tab_widget.tabBar()
        tabBar.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        tabBar.customContextMenuRequested.connect(self.show_tab_context_menu)
    
        self.ui_menubar()
        self.ui_mainWindow()
        self.tabs = []
        self.interval_chan2chan = 500
    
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
        self.setCentralWidget(self.tab_widget)
        self.setWindowIcon(QIcon("/assets/sig.png"))
    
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
    
                channels = nsx['elec_ids']
                channels = [i+1 for i in range(len(channels))]
                data = np.array(nsx['data'][0],dtype=np.float32)
                sampling_rate = nsx['samp_per_s']
                
                numpoints = nsx['data_headers'][0]['NumDataPoints']   
                tick = 1/sampling_rate
                t = np.linspace(0,tick*numpoints,numpoints)
                
                nData = NData(file_name.split('/')[-1], channels, data, t, sampling_rate)
                newWidget = nSignalWidget(self, nData, self.interval_chan2chan)
                self.tabs.append(newWidget)
                self.tab_widget.addTab(newWidget, QIcon("/assets/sig.png"), f"{file_name.split('/')[-1]}")
            
            elif filetype == "rhs":
                rhs = readRhs(file_name)
                
                channels = [i+1 for i in range(len(rhs['amplifier_channels']))]
                t = rhs['t']
                data = rhs['amplifier_data']
                sampling_rate = rhs['frequency_parameters']['amplifier_sample_rate']
                
                nData = NData(file_name.split('/')[-1], channels, data, t, sampling_rate)
                newWidget = nSignalWidget(self, nData, self.interval_chan2chan)
                self.tabs.append(newWidget)

                self.tab_widget.addTab(newWidget, QIcon("/assets/sig.png"), f"{file_name.split('/')[-1]}")

            elif filetype.lower() == "smr":
                smr = readSmr(file_name)

                channels = smr['channels']
                data = smr['data']
                t = smr['t']
                sampling_rate = smr['sampling_rate']

                nData = NData(file_name.split('/')[-1], channels, data, t, sampling_rate)
                newWidget = nSignalWidget(self, nData, self.interval_chan2chan)
                self.tabs.append(newWidget)
                self.tab_widget.addTab(newWidget, QIcon("/assets/sig.png"), f"{file_name.split('/')[-1]}")
            
            elif filetype in ['tsq','tev','Tbk']:
                block_folder = os.path.dirname(file_name)
                tdt = readTDT(block_folder)
                
                stream = tdt.streams['rawa']
                
                data = stream.data*1000000
                sampling_rate = stream.fs
                channels = [i+1 for i in range(len(data))]
                print(channels)
                print(f'data length: {len(data[0])}')
                print(f'sampling rate: {sampling_rate}')
                t = np.linspace(0, len(data[0]), len(data[0]))/sampling_rate
                
                nData = NData(file_name.split('/')[-1], channels, data, t, sampling_rate)
                newWidget = nSignalWidget(self, nData, self.interval_chan2chan)
                self.tabs.append(newWidget)
                self.tab_widget.addTab(newWidget, QIcon("/assets/sig.png"), f"{file_name.split('/')[-1]}")
            
            elif filetype == "csv":
                csvData = readCsv(file_name)
                channel_names = []
                for head in csvData.head(1):
                    if re.compile('ch\d*').match(str(head)):
                        channel_names.append(str(head))
            
                data = []
                for col_name in channel_names:
                    col = csvData[col_name]
                    col = col - col.mean()
                    data.append(np.array(col.tolist()))
                
                channels = [i+1 for i in range(len(channel_names))]
                
                numpoints = len(data[0])
                
                sampling_rate = 1000
                tick = 1/sampling_rate
                t = np.linspace(0,tick*numpoints,numpoints)
                
                nData = NData(file_name.split('/')[-1], channels, data, t, sampling_rate)
                
                newWidget = nSignalWidget(self, nData, self.interval_chan2chan)
                self.tabs.append(newWidget)
                self.tab_widget.addTab(newWidget, QIcon("/assets/sig.png"), f"{file_name.split('/')[-1]}")
                
            else:
                QMessageBox.warning(self, "Unsupported datafile", "Failed to open file.")
                
        else:
            QMessageBox.warning(self, "Load failure", "Failed to open file.")
    
    def show_tab_context_menu(self, point: QPoint):
        tab_bar = self.tab_widget.tabBar()
        
        tab_index = tab_bar.tabAt(point)

        # 탭 위가 아닌 빈 공간을 우클릭한 경우 메뉴를 띄우지 않음 (-1 반환됨)
        if tab_index == -1:
            return

        # QMenu 생성
        menu = QMenu(self)

        # Close 메뉴 액션 추가 (QAction)
        close_action = QAction("Close Tab", self)

        # 클릭 시 실행할 동작 연결 (해당 인덱스의 탭 삭제)
        close_action.triggered.connect(self.deleteTabWidget)
        menu.addAction(close_action)

        # 마우스 커서의 현재 글로벌 위치에 메뉴 표시
        menu.exec(tab_bar.mapToGlobal(point))
    
    def action_file_save_triggered(self):
        print("File save triggered")
    
    def deleteTabWidget(self, tab_index):
        widget_to_remove = self.tab_widget.widget(tab_index)
        self.tab_widget.removeTab(tab_index)
        if widget_to_remove is not None:
            widget_to_remove.deleteLater()
    
class nPlotWidget(QWidget):
    sigKeyPlusPressed = Signal()
    sigKeyMinusePressed = Signal()
    def __init__(self, parent=None, nData=NData(), interval_chan2chan=10000):
        super().__init__(parent)
        self.nData = nData
        self.interval_chan2chan = interval_chan2chan
    
        self.plotWidget = pg.PlotWidget()
        
        self.viewBox = self.plotWidget.plotItem.getViewBox()
        self.xMin = 0
        self.xMax = nData.t[-1]
        self.yMin = (-len(nData.channels)-2)*self.interval_chan2chan
        self.yMax = self.interval_chan2chan*3
        self.viewBox.setLimits(xMin=self.xMin,xMax=self.xMax, 
                               yMin=self.yMin, yMax=self.yMax)
        
        self.scroll_Scale = 1000
        
        self.scrollbar_v = QScrollBar(Qt.Orientation.Vertical,self)
        self.scrollbar_v.valueChanged.connect(self.scrollbar_v_valueChanged)
        self.scrollbar_v.setInvertedAppearance(True)
        
        self.scrollbar_h = QScrollBar(Qt.Orientation.Horizontal,self)
        self.scrollbar_h.valueChanged.connect(self.scrollbar_h_valueChanged)
        
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.setUI()
        
    
    def setUI(self):
        layout = QVBoxLayout()
        
        col1 = QHBoxLayout()
        col1.addWidget(self.plotWidget)
        col1.addWidget(self.scrollbar_v)
        
        layout.addLayout(col1)
        layout.addWidget(self.scrollbar_h)
        
        self.setLayout(layout)
        
        self.plotWidget.plotItem.setDownsampling(ds=True, auto=True, mode='peak')
        self.plotWidget.plotItem.setClipToView(True)
        self.scrollbar_h.setRange(0, self.nData.t[-1])
        
        self.plotWidget.plotItem.sigXRangeChanged.connect(self.xRangeChanged)
        self.plotWidget.plotItem.sigYRangeChanged.connect(self.yRangeChanged)
        
        self.plotWidget.setXRange(0,10)
    
    def adjustLimits(self):
        self.xMin = 0
        self.xMax = self.nData.t[-1]
        self.yMin = (-len(self.nData.channels)-2)*self.interval_chan2chan
        self.yMax = self.interval_chan2chan*3
        self.viewBox.setLimits(xMin=self.xMin,xMax=self.xMax, 
                               yMin=self.yMin, yMax=self.yMax)
            
    @Slot()
    def scrollbar_h_valueChanged(self,value):
        x_min = value/self.scroll_Scale
        view_span = self.scrollbar_h.pageStep()/self.scroll_Scale
        
        self.viewBox.setXRange(x_min, x_min+view_span, padding=0)
    
    @Slot()
    def scrollbar_v_valueChanged(self,value):
        y_min = value/self.scroll_Scale
        view_span = self.scrollbar_v.pageStep()/self.scroll_Scale
        
        self.viewBox.setYRange(y_min, y_min+view_span, padding=0)
    
    @Slot()
    def xRangeChanged(self, viewbox, range_x):
        x_min, x_max = range_x
        view_span = x_max - x_min
        
        self.scrollbar_h.blockSignals(True)
        self.scrollbar_h.setPageStep(int(view_span*self.scroll_Scale))
        self.scrollbar_h.setRange(self.xMin*self.scroll_Scale, (self.xMax - view_span)*self.scroll_Scale)
        self.scrollbar_h.setValue(x_min*self.scroll_Scale)
        self.scrollbar_h.blockSignals(False)
        
    @Slot()
    def yRangeChanged(self, viewbox, range_y):
        y_min, y_max = range_y
        view_span = y_max - y_min
        
        self.scrollbar_v.blockSignals(True)
        self.scrollbar_v.setPageStep(int(view_span*self.scroll_Scale))
        self.scrollbar_v.setRange(self.yMin*self.scroll_Scale, (self.yMax - view_span)*self.scroll_Scale)
        self.scrollbar_v.setValue(y_min*self.scroll_Scale)
        self.scrollbar_v.blockSignals(False)
               
def collapsibleSection(title, contentWidget, expanded=False):
    """Creates a header row with the title on the left (styled to match the
    plain QLabel + QHLine title used by nInspectorWidget's "Channel
    Information" panel) and a small triangle button on the right (▼ closed /
    ▲ open) that toggles contentWidget's visibility. A divider line (exposed
    as `.divider`) is shown below the header only while expanded, matching
    the always-visible QHLine under "Channel Information". The returned
    header also exposes `.toggleButton` so callers can drive it
    programmatically (e.g. to measure the fully-expanded size)."""
    header = QWidget()
    headerLayout = QHBoxLayout()
    headerLayout.setContentsMargins(0, 0, 0, 0)

    titleLabel = QLabel(title)

    toggleButton = QPushButton("▲" if expanded else "▼")
    toggleButton.setCheckable(True)
    toggleButton.setChecked(expanded)
    toggleButton.setFixedSize(16, 16)
    toggleButton.setStyleSheet("QPushButton { padding: 0px; font-size: 9px; }")

    headerLayout.addWidget(titleLabel)
    headerLayout.addStretch()
    headerLayout.addWidget(toggleButton)
    header.setLayout(headerLayout)

    divider = QHLine()
    divider.setVisible(expanded)

    contentWidget.setVisible(expanded)

    def _onToggled(checked):
        toggleButton.setText("▲" if checked else "▼")
        contentWidget.setVisible(checked)
        divider.setVisible(checked)
        # Force the enclosing frame to re-fit its height to the new state
        # (just the header when closed, full content when open) instead of
        # keeping a stale cached size from before the toggle.
        frame = contentWidget.parentWidget()
        if frame is not None and frame.layout() is not None:
            frame.layout().invalidate()
            frame.layout().activate()
            frame.updateGeometry()
            frame.adjustSize()
    toggleButton.toggled.connect(_onToggled)

    header.divider = divider

    header.toggleButton = toggleButton
    return header

class nFilterWidget(QFrame):
    def __init__(self, parent=None):
        super().__init__()
        self.setParent(parent)
        self.checkBox_notch = QCheckBox()
        self.checkBox_highpass = QCheckBox()
        self.checkBox_lowpass = QCheckBox()
        self.checkBox_car = QCheckBox()
        self.checkBox_cmr = QCheckBox()
        self.checkBox_smooth = QCheckBox()

        self.lineEdit_notch = QIntLineEdit("60")
        self.lineEdit_harmonics = QIntLineEdit("1", bottom=1, up=20)
        self.lineEdit_highpass = QIntLineEdit("200")
        self.lineEdit_lowpass = QIntLineEdit("2000")
        self.lineEdit_car = QIntLineEdit()
        self.lineEdit_cmr = QIntLineEdit()

        self.comboBox_highOrder = QComboBox()
        self.comboBox_highOrder.addItems(["1","2","3","4","5","6","7","8"])
        self.comboBox_lowOrder = QComboBox()
        self.comboBox_lowOrder.addItems(["1","2","3","4","5","6","7","8"])

        self.comboBox_smoothMethod = QComboBox()
        self.comboBox_smoothMethod.addItems(["Median", "Gaussian", "Savitzky-Golay"])
        self.comboBox_smoothMethod.currentTextChanged.connect(self.comboBox_smoothMethod_currentTextChanged)
        self.lineEdit_smoothWindow = QIntLineEdit("5", bottom=1, up=1001)
        self.lineEdit_smoothOrder = QIntLineEdit("3", bottom=0, up=10)
        self.lineEdit_smoothSigma = QIntLineEdit("2", bottom=1, up=1000)
        self.label_smoothWindow = QLabel("Window")
        self.label_smoothOrder = QLabel("Order")
        self.label_smoothSigma = QLabel("Sigma")

        self.pushButton_applyFilters = QPushButton()
        self.pushButton_applyFilters.setText("Apply Filter")

        self.setFrameShape(QFrame.Shape.Box)

        self.setUI()
        self.comboBox_smoothMethod_currentTextChanged(self.comboBox_smoothMethod.currentText())
        
    def setUI(self):
        layout = QVBoxLayout()

        content = QWidget()
        contentLayout = QVBoxLayout()
        contentLayout.setContentsMargins(0, 0, 0, 0)

        inputLayout = QGridLayout()

        inputLayout.addWidget(QLabel("Notch"), 0, 0,)
        inputLayout.addWidget(self.checkBox_notch, 0, 1)
        inputLayout.addWidget(self.lineEdit_notch, 0, 4)
        inputLayout.addWidget(QLabel("Hz"), 0, 5)

        inputLayout.addWidget(QLabel("Harmonics"), 1, 0)
        inputLayout.addWidget(self.lineEdit_harmonics, 1, 4)

        inputLayout.addWidget(QLabel("Highpass"), 2, 0)
        inputLayout.addWidget(self.checkBox_highpass, 2, 1)
        inputLayout.addWidget(QLabel("Order"), 2, 2)
        inputLayout.addWidget(self.comboBox_highOrder, 2, 3)
        inputLayout.addWidget(self.lineEdit_highpass, 2, 4)
        inputLayout.addWidget(QLabel("Hz"), 2, 5)

        inputLayout.addWidget(QLabel("Lowpass"), 3, 0)
        inputLayout.addWidget(self.checkBox_lowpass, 3, 1)
        inputLayout.addWidget(QLabel("Order"), 3, 2)
        inputLayout.addWidget(self.comboBox_lowOrder, 3, 3)
        inputLayout.addWidget(self.lineEdit_lowpass, 3, 4)
        inputLayout.addWidget(QLabel("Hz"), 3, 5)

        inputLayout.addWidget(QLabel("CAR"), 4, 0)
        inputLayout.addWidget(self.checkBox_car, 4, 1)
        inputLayout.addWidget(QLabel("Exclude"), 4, 3)
        inputLayout.addWidget(self.lineEdit_car, 4, 4)
        inputLayout.addWidget(QLabel("CH"), 4, 5)

        inputLayout.addWidget(QLabel("CMR"), 5, 0)
        inputLayout.addWidget(self.checkBox_cmr, 5, 1)
        inputLayout.addWidget(QLabel("Exclude"), 5, 3)
        inputLayout.addWidget(self.lineEdit_cmr, 5, 4)
        inputLayout.addWidget(QLabel("CH"), 5, 5)

        inputLayout.addWidget(QLabel("Smoothing"), 6, 0)
        inputLayout.addWidget(self.checkBox_smooth, 6, 1)
        inputLayout.addWidget(self.comboBox_smoothMethod, 6, 2, 1, 4)

        inputLayout.addWidget(self.label_smoothWindow, 7, 0)
        inputLayout.addWidget(self.lineEdit_smoothWindow, 7, 4)
        inputLayout.addWidget(QLabel("pts"), 7, 5)

        inputLayout.addWidget(self.label_smoothOrder, 8, 0)
        inputLayout.addWidget(self.lineEdit_smoothOrder, 8, 4)

        inputLayout.addWidget(self.label_smoothSigma, 9, 0)
        inputLayout.addWidget(self.lineEdit_smoothSigma, 9, 4)
        inputLayout.addWidget(QLabel("pts"), 9, 5)

        contentLayout.addLayout(inputLayout)
        contentLayout.addWidget(self.pushButton_applyFilters)
        content.setLayout(contentLayout)

        header = collapsibleSection("Filters", content)
        self.collapseButton = header.toggleButton
        layout.addWidget(header)
        layout.addWidget(header.divider)
        layout.addWidget(content)

        self.setLayout(layout)

    @Slot()
    def comboBox_smoothMethod_currentTextChanged(self, method):
        useWindow = method in ("Median", "Savitzky-Golay")
        useOrder = method == "Savitzky-Golay"
        useSigma = method == "Gaussian"

        self.label_smoothWindow.setEnabled(useWindow)
        self.lineEdit_smoothWindow.setEnabled(useWindow)
        self.label_smoothOrder.setEnabled(useOrder)
        self.lineEdit_smoothOrder.setEnabled(useOrder)
        self.label_smoothSigma.setEnabled(useSigma)
        self.lineEdit_smoothSigma.setEnabled(useSigma)

class nSpikeDetectWidget(QFrame):
    def __init__(self, parent=None):
        super().__init__()
        self.setParent(parent)
        self.setFrameShape(QFrame.Shape.Box)
        
        self.checkBox_upThreshold = QCheckBox()
        self.checkBox_dnThreshold = QCheckBox()
        self.checkBox_allChannels = QCheckBox()
        self.lineEdit_upThreshold = QIntLineEdit()

        self.lineEdit_dnThreshold = QIntLineEdit(bottom=-100000)
        self.lineEdit_mergeWindow = QIntLineEdit("3", bottom=0)
        self.lineEdit_preInterval = QIntLineEdit("2")
        self.lineEdit_postInterval = QIntLineEdit("2")

        self.pushButton_runDetection = QPushButton()
        self.pushButton_runDetection.setText("Run Detection")
        
        self.setUI()
        
    def setUI(self):
        layout = QVBoxLayout()

        content = QWidget()
        contentLayout = QVBoxLayout()
        contentLayout.setContentsMargins(0, 0, 0, 0)

        inputLayout = QGridLayout()

        inputLayout.addWidget(QLabel("High Threshold"), 0, 0, Qt.AlignmentFlag.AlignLeft)
        inputLayout.addWidget(self.checkBox_upThreshold, 0, 1, Qt.AlignmentFlag.AlignLeft)
        inputLayout.addWidget(QLabel("μV"), 0, 3, Qt.AlignmentFlag.AlignRight)
        inputLayout.addWidget(self.lineEdit_upThreshold, 0, 2, Qt.AlignmentFlag.AlignRight)

        inputLayout.addWidget(QLabel("Low Threshold"), 1, 0, Qt.AlignmentFlag.AlignLeft)
        inputLayout.addWidget(self.checkBox_dnThreshold, 1, 1, Qt.AlignmentFlag.AlignLeft)
        inputLayout.addWidget(self.lineEdit_dnThreshold, 1, 2, Qt.AlignmentFlag.AlignRight)
        inputLayout.addWidget(QLabel("μV"), 1, 3, Qt.AlignmentFlag.AlignRight)

        inputLayout.addWidget(QLabel("Merge Window"), 2, 0, Qt.AlignmentFlag.AlignLeft)
        inputLayout.addWidget(self.lineEdit_mergeWindow, 2, 2, Qt.AlignmentFlag.AlignRight)
        inputLayout.addWidget(QLabel("ms"), 2, 3, Qt.AlignmentFlag.AlignRight)

        inputLayout.addWidget(QLabel("Pre Interval"), 3, 0, Qt.AlignmentFlag.AlignLeft)
        inputLayout.addWidget(self.lineEdit_preInterval, 3, 2, Qt.AlignmentFlag.AlignRight)

        inputLayout.addWidget(QLabel("ms"), 3, 3, Qt.AlignmentFlag.AlignRight)

        inputLayout.addWidget(QLabel("Post Interval"), 4, 0, Qt.AlignmentFlag.AlignLeft)
        inputLayout.addWidget(self.lineEdit_postInterval, 4, 2, Qt.AlignmentFlag.AlignRight)
        inputLayout.addWidget(QLabel("ms"), 4, 3, Qt.AlignmentFlag.AlignRight)

        inputLayout.addWidget(QLabel("Apply to All Channels"), 5, 2, Qt.AlignmentFlag.AlignRight)
        inputLayout.addWidget(self.checkBox_allChannels, 5, 3, Qt.AlignmentFlag.AlignRight)
        
        contentLayout.addLayout(inputLayout)
        contentLayout.addWidget(self.pushButton_runDetection)
        content.setLayout(contentLayout)

        header = collapsibleSection("Spike Detection", content)
        self.collapseButton = header.toggleButton
        layout.addWidget(header)
        layout.addWidget(header.divider)
        layout.addWidget(content)

        self.setLayout(layout)

class nDisplayWidget(QFrame):
    def __init__(self, parent=None):
        super().__init__()
        self.setParent(parent)

class nInspectorWidget(QFrame):
    def __init__(self, parent=None, channels=[]):
        super().__init__()
        self.setParent(parent)
        
        self.comboBox_channelName = QComboBox()
        for channel in channels:
            self.comboBox_channelName.addItem(f"{channel}")
        
        self.lineEdit_impedance = QIntLineEdit()
        self.setFrameShape(QFrame.Shape.Box)
        self.currentChannel = None;
        self.setUI()
        
    def setUI(self):
        layout = QVBoxLayout()
        
        layout.addWidget(QLabel("Channel Information"))
        layout.addWidget(QHLine())
        
        row_1 = QHBoxLayout()
        row_1.addWidget(QLabel("Selected Channel:"))
        row_1.addWidget(self.comboBox_channelName)
        
        row_2 = QHBoxLayout()
        row_2.addWidget(QLabel("Impedance: "))
        row_2.addWidget(self.lineEdit_impedance)
        row_2.addWidget(QLabel("Ohm"))
        
        layout.addLayout(row_1)
        layout.addLayout(row_2)
        
        self.setLayout(layout)

class nFrequencyAnalysisPanel(QFrame):
    def __init__(self, parent=None):
        super().__init__()
        self.comboBox_psd_dataType = QComboBox()
        self.comboBox_psd_dataType.addItems(["Raw data","Filtered data"])
        self.comboBox_spectrogram_dataType = QComboBox()
        self.comboBox_spectrogram_dataType.addItems(["Raw data","Filtered data"])
        self.pushButton_runPSD = QPushButton("Run Power Spectrum Density")
        self.pushButton_runSpectrogram = QPushButton("Run Spectrogram")
        self.lineEdit_spectrogram_windowSize = QIntLineEdit("256")
        self.lineEdit_spectrogram_overlap = QIntLineEdit("50",0,100)
        self.checkbox_psd_averaging = QCheckBox()
    
        self.setFrameShape(QFrame.Shape.Box)
        
        self.setUI()
    
    def setUI(self):
        layout = QVBoxLayout()

        content = QWidget()
        contentLayout = QVBoxLayout()
        contentLayout.setContentsMargins(0, 0, 0, 0)

        inputLayout = QGridLayout()
        inputLayout.addWidget(QLabel("Power Spectrum Density"), 0, 0)
        inputLayout.addWidget(self.comboBox_psd_dataType, 0, 1, 1, 2)
        inputLayout.addWidget(self.pushButton_runPSD, 1, 0, 1, 3)

        inputLayout.addWidget(QLabel("Spectrogram"), 2, 0)
        inputLayout.addWidget(self.comboBox_spectrogram_dataType, 2, 1, 1, 2)
        inputLayout.addWidget(QLabel("Window size"), 3, 0)
        inputLayout.addWidget(self.lineEdit_spectrogram_windowSize, 3, 1, Qt.AlignmentFlag.AlignRight)
        inputLayout.addWidget(QLabel("Pts"), 3, 2, Qt.AlignmentFlag.AlignRight)

        inputLayout.addWidget(QLabel("Overlap"), 4, 0)
        inputLayout.addWidget(self.lineEdit_spectrogram_overlap, 4, 1, Qt.AlignmentFlag.AlignRight)
        inputLayout.addWidget(QLabel("%"), 4, 2, Qt.AlignmentFlag.AlignRight)

        inputLayout.addWidget(self.pushButton_runSpectrogram, 5, 0, 1, 3)

        contentLayout.addLayout(inputLayout)
        content.setLayout(contentLayout)

        header = collapsibleSection("Frequency Analysis", content)
        self.collapseButton = header.toggleButton
        layout.addWidget(header)
        layout.addWidget(header.divider)
        layout.addWidget(content)

        self.setLayout(layout)
        
class nSpatialSignalPanel(QFrame):
    def __init__(self, parent=None):
        super().__init__()
        self.setParent(parent)
        
        self.lineEdit_fps = QIntLineEdit()
        self.lineEdit_time_start = QDoubleLineEdit()
        self.lineEdit_time_end = QDoubleLineEdit()
        self.pushButton_runSpatialPlot = QPushButton("Run Spatial Plot")
        
        self.setFrameShape(QFrame.Shape.Box)
        
        self.setUI()
    
    def setUI(self):
        layout = QVBoxLayout()

        content = QWidget()
        contentLayout = QVBoxLayout()
        contentLayout.setContentsMargins(0, 0, 0, 0)

        inputLayout = QGridLayout()
        inputLayout.addWidget(QLabel("FPS"), 0, 0)
        inputLayout.addWidget(self.lineEdit_fps, 0, 3)
        inputLayout.addWidget(QLabel("Time range"), 1, 0)
        inputLayout.addWidget(self.lineEdit_time_start, 1, 1)
        inputLayout.addWidget(QLabel("-"), 1, 2)
        inputLayout.addWidget(self.lineEdit_time_end, 1, 3)
        inputLayout.addWidget(QLabel("s"),1, 4)

        contentLayout.addLayout(inputLayout)
        contentLayout.addWidget(self.pushButton_runSpatialPlot)
        content.setLayout(contentLayout)

        header = collapsibleSection("Spatial Signal Plotting", content)
        self.collapseButton = header.toggleButton
        layout.addWidget(header)
        layout.addWidget(header.divider)
        layout.addWidget(content)

        self.setLayout(layout)
    
class nIdvPlotWidget(QWidget):
    def __init__(self, parent=None, name = "Channel", channel_num=1, data=[], t=[], pen=QPen(QColor('k'))):
        super().__init__()        
        self.data = data 
        self.t = t
        self.pen = pen
        
        self.xMin = t[0]
        self.xMax = t[-1]
        
        self.plotWidget = pg.PlotWidget()
        self.plotWidget.setBackground('w')
        
        self.plotWidget.plotItem.setDownsampling(ds=True, auto=True, mode='peak')
        self.plotWidget.plotItem.setClipToView(True)
        
        self.plotWidget.plotItem.getAxis('bottom').setTextPen('k')
        self.plotWidget.plotItem.getAxis('left').setTextPen('k')
        
        self.viewBox = self.plotWidget.plotItem.getViewBox()
        
        self.scroll_Scale = 1000
        
        self.scrollbar_h = QScrollBar(Qt.Orientation.Horizontal,self)
        self.scrollbar_h.valueChanged.connect(self.scrollbar_h_valueChanged)

        self.setMinimumHeight(40)
        self.setFixedHeight(200) # 초기 높이
        
        # 마우스 트래킹 활성화 (하단 접근 시 커서 변경용)
        self.setMouseTracking(True)

        self.dragging = False
        self.drag_start_y = 0
        self.start_height = 80
        
        self.setUI()

    def setUI(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 6)
        
        col1 = QHBoxLayout()
        col1.addWidget(self.plotWidget)
        
        layout.addLayout(col1)
        layout.addWidget(self.scrollbar_h)
        
        self.setLayout(layout)
        
        self.plotWidget.plotItem.setDownsampling(ds=True, auto=True, mode='peak')
        self.plotWidget.plotItem.setClipToView(True)
        self.scrollbar_h.setRange(0, int(self.t[-1]))
        
        self.plotWidget.plotItem.sigXRangeChanged.connect(self.xRangeChanged)
        
        self.plotWidget.setXRange(0,10)

    def mousePressEvent(self, event):
        # 위젯의 맨 아래 10픽셀 영역을 클릭했을 때만 드래그 시작
        if event.button() == Qt.LeftButton and event.position().toPoint().y() >= self.height() - 10:
            self.dragging = True
            self.drag_start_y = event.globalPosition().toPoint().y()
            self.start_height = self.height()
            self.grabMouse()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.dragging:
            current_global_y = event.globalPosition().toPoint().y()
            diff = current_global_y - self.drag_start_y
            
            # 위로 끌면 줄어들고, 아래로 끌면 늘어남
            new_height = self.start_height + diff
            self.setFixedHeight(new_height)
            event.accept()
        else:
            # 하단 경계에 마우스가 올라가면 상하 크기 조절 커서로 변경
            if event.position().toPoint().y() >= self.height() - 10:
                self.setCursor(Qt.SizeVerCursor)
            else:
                self.setCursor(Qt.ArrowCursor)
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.dragging:
            self.dragging = False
            self.releaseMouse()
            event.accept()
        else:
            super().mouseReleaseEvent(event)        
            
    @Slot()
    def scrollbar_h_valueChanged(self,value):
        x_min = value/self.scroll_Scale
        view_span = self.scrollbar_h.pageStep()/self.scroll_Scale
        
        self.viewBox.setXRange(x_min, x_min+view_span, padding=0)
    
    @Slot()
    def xRangeChanged(self, viewbox, range_x):
        x_min, x_max = range_x
        view_span = x_max - x_min
        
        self.scrollbar_h.blockSignals(True)
        self.scrollbar_h.setPageStep(int(view_span*self.scroll_Scale))
        self.scrollbar_h.setRange(self.xMin*self.scroll_Scale, (self.xMax - view_span)*self.scroll_Scale)
        self.scrollbar_h.setValue(x_min*self.scroll_Scale)
        self.scrollbar_h.blockSignals(False)
        
class nIdvSignalWidget(QScrollArea):
    def __init__(self, parent):
        super().__init__()
        self.setParent(parent)
        self.setWidgetResizable(True)

        container = QWidget()
        self.setWidget(container)

        self.container_layout = QVBoxLayout(container)
        self.container_layout.setContentsMargins(5, 5, 5, 5)
        self.container_layout.setSpacing(10)

        self.container_layout.addStretch()
        
        self.idvPlots = []
    
    def addChannel(self, name, channel_num, data, t, pen):
        newChannel = nIdvPlotWidget(self, name, channel_num, data, t, pen)
        self.idvPlots.append(newChannel)
        self.container_layout.addWidget(newChannel)

class nSignalWidget(QWidget):
    def __init__(self, parent=None, nData=NData(), interval_chan2chan=12000):
        super().__init__()
        self.nData = nData

        self.interval_chan2chan = interval_chan2chan
        
        self.currentChannel = 1
        
        self.scrollArea_left = FixedWidthScrollArea()
        self.scrollWidget = QWidget()
        
        self.inspectorWidget = nInspectorWidget(self, nData.channels)
        self.inspectorWidget.comboBox_channelName.currentIndexChanged.connect(self.comboBox_channelName_currentIndexChanged)
        
        self.filterWidget = nFilterWidget(self)
        
        self.isNotch = False
        self.freqNotch = 60
        self.notchQfactor = 30
        self.numHarmonics = 1
        self.isLowPass = False
        self.ordLowPass = 1
        self.freqLowPass = 20
        self.isHighPass = False
        self.ordHighPass = 1
        self.freqHighPass = 250
        self.isCar = False
        self.exChannels_car = []
        self.isCmr = False
        self.exChannels_car = []
        self.isSmooth = False
        self.smoothMethod = "Median"
        self.smoothWindow = 5
        self.smoothOrder = 3
        self.smoothSigma = 2
        
        self.filterWidget.pushButton_applyFilters.pressed.connect(self.pushButton_applyFilter_pressed)
        
        self.spikeDetectWidget = nSpikeDetectWidget(self)
        self.spikeDetectWidget.lineEdit_upThreshold.editingFinished.connect(self.lineEdit_upThreshold_editingFinished)
        self.spikeDetectWidget.lineEdit_dnThreshold.editingFinished.connect(self.lineEdit_dnThreshold_editingFinished)
        self.isUpThreshold = False
        self.spikeDetectWidget.checkBox_upThreshold.checkStateChanged.connect(self.checkBox_upThreshold_checkStateChanged)
        self.isDnThreshold = False
        self.spikeDetectWidget.checkBox_dnThreshold.checkStateChanged.connect(self.checkBox_dnThreshold_checkStateChanged)
        self.isDetectAllChannels = False
        self.spikeDetectWidget.checkBox_allChannels.checkStateChanged.connect(self.checkBox_allChannels_checkStateChanged)
        self.upThresholdLine = ThresholdLine(self)
        self.upThresholdLine.sigPositionChanged.connect(self.upThresholdLine_positionChanged)
        self.dnThresholdLine = ThresholdLine(self)
        self.dnThresholdLine.sigPositionChanged.connect(self.dnThresholdLine_positionChanged)
        self.spikeDetectWidget.pushButton_runDetection.pressed.connect(self.pushButton_runDetection_pressed)
        self.spikeRegionItems1 = [[] for i in nData.channels]
        self.spikeRegionItems2 = [[] for i in nData.channels]
        self.spikeData = [[] for i in nData.channels]
        self.threshold_types = ['low' for i in nData.channels]
        self.upThresholdValues = [0 for i in nData.channels]
        self.dnThresholdValues = [0 for i in nData.channels]
        
        self.freqeuncyAnalysisPanel = nFrequencyAnalysisPanel()
        self.freqeuncyAnalysisPanel.pushButton_runPSD.pressed.connect(self.pushButton_runPSD_pressed)
        self.freqeuncyAnalysisPanel.pushButton_runSpectrogram.pressed.connect(self.pushButton_runSpectrogram_pressed)
        self.psdData = [[] for i in nData.channels]
        self.spectrogramData = [[] for i in nData.channels]
        
        self.tabWidget_right = QTabWidget()
        
        self.plottingWidget = nPlotWidget(self, nData, interval_chan2chan)
        
        self.minIntervalChange = 500
        self.evFilterAllChannels = nEventFilter()
        self.evFilterAllChannels.sigKeyPlusPressed.connect(self.keyPlusPressed)
        self.evFilterAllChannels.sigKeyMinusPressed.connect(self.keyMinusPressed)
        self.plottingWidget.plotWidget.installEventFilter(self.evFilterAllChannels)
        
        self.plotDataItems = []
        self.channelRegionItems = []
        for channel in self.nData.channels:
            centerline = self.interval_chan2chan*(channel-1)
            channelRegionItem = ChannelRegionItem(self, channel,-centerline-self.interval_chan2chan/2, -centerline+self.interval_chan2chan/2)
            self.channelRegionItems.append(channelRegionItem)
        for channelRegionItem in self.channelRegionItems:
            channelRegionItem.sigChannelSelected.connect(self.channelSelected)
        
        self.idvSignalWidget = nIdvSignalWidget(self)
        for i, data in enumerate(self.nData.data):
            self.idvSignalWidget.addChannel(f"Channel {i+1}", i, data, self.nData.t, pg.mkPen(i,len(self.nData.channels),width=2))
        
        self.spikeAnalysisWidget = nSpikeAnalysisWidget(self, nData)
        self.spikeAnalysisWidget.geometrySignalWidget.geometrySpikeWidget.sigChannelSelected.connect(self.channelSelected)
        self.spikeAnalysisWidget.geometrySignalWidget.clusteringWidget.pushButton_runClustering.pressed.connect(self.pushButton_runClustering_pressed)
        self.spikeAnalysisWidget.geometrySignalWidget.clusteringWidget.sigClusterToggled.connect(self.clusterToggled)
        self.clusterData = [None for i in nData.channels]
        self.clusterMeanItems = {}
        self.clusterScatterItems = {}
        
        self.upThresholdLine_single = ThresholdLine(self)
        self.upThresholdLine_single.sigPositionChanged.connect(self.upThresholdLine_single_positionChanged)
        self.dnThresholdLine_single = ThresholdLine(self)
        self.dnThresholdLine_single.sigPositionChanged.connect(self.dnThresholdLine_single_positionChanged)
        
        self.frequencyAnalysisWidget = nFrequencyAnalysisWidget(self, nData)
        
        self.spatialSignalWidget = nSpatialSignalPlaceholder(self)
        self.spatialSignalGLReady = False
        self.spatialSignalPanel = nSpatialSignalPanel(self)
        self.spatialSignalPanel.pushButton_runSpatialPlot.pressed.connect(self.pushButton_runSpatialPlot_pressed)
        #Geomtry 임시로 코드로 입력, 추후 GUI에서 수정 가능하도록 기능 추가 예정
        self.grid_map = np.array(
            [[26,24,23,21],
             [27,25,22,20],
             [29,28,19,18],
             [31,30,17,16],
             [6,7,8,9],
             [4,5,10,11],
             [2,3,12,13],
             [0,1,14,15]])
        
        self.setUI()
        
        self.updatePlots()
        
    def setUI(self):
        layout = QHBoxLayout()
        
        layout_scroll = QVBoxLayout()
        layout_scroll.addWidget(self.inspectorWidget)
        layout_scroll.addWidget(self.filterWidget)
        layout_scroll.addWidget(self.freqeuncyAnalysisPanel)
        layout_scroll.addWidget(self.spikeDetectWidget)
        layout_scroll.addWidget(self.spatialSignalPanel)
        layout_scroll.addStretch()

        self.scrollWidget.setLayout(layout_scroll)

        # Measure the sidebar's fixed width with every collapsible panel expanded
        # (hidden widgets contribute no width to layout size hints), then collapse
        # them back to the default closed state. This way the width never changes
        # again when a panel is opened later, and panel content isn't squeezed
        # into a too-narrow fixed width.
        collapsiblePanels = [self.filterWidget, self.freqeuncyAnalysisPanel, self.spikeDetectWidget, self.spatialSignalPanel]
        for panel in collapsiblePanels:
            panel.collapseButton.setChecked(True)

        self.scrollArea_left.setWidget(self.scrollWidget)
        self.scrollArea_left.adjustSize()

        for panel in collapsiblePanels:
            panel.collapseButton.setChecked(False)
        
        self.tabWidget_right.addTab(self.plottingWidget, QIcon("/assets/sig.png"), "All Channels")
        self.tabWidget_right.addTab(self.idvSignalWidget, QIcon("/assets/sig.png"), "Idv Channels")
        self.tabWidget_right.addTab(self.frequencyAnalysisWidget, QIcon("/assets/sig.png"), "Frequency analysis")
        self.tabWidget_right.addTab(self.spikeAnalysisWidget, QIcon("/assets/sig.png"), "Spike analysis")
        self.spatialSignalTabIndex = self.tabWidget_right.addTab(self.spatialSignalWidget, QIcon("/assets/sig.png"), "Spatial Signal")
        self.tabWidget_right.currentChanged.connect(self.tabWidget_right_currentChanged)
        
        layout.addWidget(self.scrollArea_left)
        layout.addWidget(QVLine())
        
        layout.addWidget(self.tabWidget_right)

        self.setLayout(layout)
    
    def adjustChan2Chan(self, value):
        interval_new = self.interval_chan2chan + value
        if interval_new > 0:
            for channel in self.nData.channels:
                d = self.getFilteredData(channel)
                centerline = interval_new*(channel-1)
                
                self.plotDataItems[channel-1].setData(self.nData.t,d-centerline)
                
                self.channelRegionItems[channel-1].setRegion([-centerline-interval_new/2, -centerline+interval_new/2])
            
            self.interval_chan2chan = interval_new
            self.plottingWidget.interval_chan2chan = interval_new
            self.plottingWidget.adjustLimits()
    
    def updatePlots(self):
        self.plottingWidget.plotWidget.plotItem.clear()
        self.plotDataItems = []
        
        ds = []
        for channel in self.nData.channels:
            d = self.nData.data[channel-1]
            if self.isNotch:
                d = self.notchFilter(d)
            if self.isHighPass:
                d = self.butter_highpass(d)
            if self.isLowPass:
                d = self.butter_lowpass(d)
            if self.isSmooth:
                d = self.smoothFilter(d)
            ds.append(d)
        
        ds = np.array(ds)
        if self.isCar:
            ds = self.carFilter(ds)
        elif self.isCmr:
            ds = self.cmrFilter(ds)
        
        for i, channel in enumerate(self.nData.channels):
            d = ds[channel-1]
    
            centerline = self.interval_chan2chan*(channel-1)
            
            self.plottingWidget.plotWidget.addItem(self.channelRegionItems[channel-1])
            pdi = self.plottingWidget.plotWidget.plot(self.nData.t, d - centerline, pen=(channel-1,len(self.nData.channels)))
            self.plotDataItems.append(pdi)
            
            self.idvSignalWidget.idvPlots[i].plotWidget.plotItem.clear()
            self.idvSignalWidget.idvPlots[i].plotWidget.plotItem.plot(self.nData.t, d, pen=pg.mkPen('k'))
        
        self.spikeAnalysisWidget.singleChannelWidget.plotWidget.plotItem.clear()
        xd, yd = self.plotDataItems[self.currentChannel-1].getOriginalDataset()
        centerline = self.interval_chan2chan*(self.currentChannel-1)
        yd = yd + centerline
        self.spikeAnalysisWidget.singleChannelWidget.plotWidget.plot(xd, yd, pen=(self.currentChannel-1,len(self.nData.channels)))
        
        if self.isUpThreshold:
            self.plottingWidget.plotWidget.addItem(self.upThresholdLine)
            self.spikeAnalysisWidget.singleChannelWidget.plotWidget.addItem(self.upThresholdLine_single)
        
        if self.isDnThreshold:
            self.plottingWidget.plotWidget.addItem(self.dnThresholdLine)
            self.spikeAnalysisWidget.singleChannelWidget.plotWidget.addItem(self.dnThresholdLine_single)
    
    def runSpikeDetection(self, channel):
        if channel != None:
            if self.clusterData[channel-1] is not None and self.clusterData[channel-1].get('channel') == channel:
                for item in self.clusterMeanItems.values():
                    self.spikeAnalysisWidget.spikeScopeWidget.removeItem(item)
                self.clusterMeanItems = {}
                self.clusterScatterItems = {}
                self.clusterData[channel-1] = None
                clusteringWidget = self.spikeAnalysisWidget.geometrySignalWidget.clusteringWidget
                clusteringWidget.plotWidget.plotItem.clear()
                clusteringWidget.setResults([])

            spikeRegions = []
            spikeTicks = []
            spikeData = []
            
            _, data = self.plotDataItems[channel-1].getOriginalDataset()
            centerline = self.interval_chan2chan*(channel-1)
            data = data + centerline
            
            if self.isUpThreshold and self.isDnThreshold:
                self.threshold_types[channel-1] = 'both'
                highThreshold = float(self.spikeDetectWidget.lineEdit_upThreshold.text())
                lowThreshold = float(self.spikeDetectWidget.lineEdit_dnThreshold.text())
                mergeWindow = int(self.spikeDetectWidget.lineEdit_mergeWindow.text())/1000
                preInterval = int(self.spikeDetectWidget.lineEdit_preInterval.text())/1000
                postInterval = int(self.spikeDetectWidget.lineEdit_postInterval.text())/1000
                spikeRegions, spikeTicks = self.spikeDetect_bothThreshold(highThreshold, lowThreshold, mergeWindow, data, self.nData.t, preInterval, postInterval, self.nData.sampling_rate)

            elif self.isUpThreshold and not self.isDnThreshold:
                self.threshold_types[channel-1] = 'high'
                threshold = float(self.spikeDetectWidget.lineEdit_upThreshold.text())
                preInterval = int(self.spikeDetectWidget.lineEdit_preInterval.text())/1000
                postInterval = int(self.spikeDetectWidget.lineEdit_postInterval.text())/1000
                spikeRegions, spikeTicks = self.spikeDetect_highThreshold(threshold, data, self.nData.t, preInterval, postInterval, self.nData.sampling_rate)
            
            elif self.isDnThreshold and not self.isUpThreshold:
                self.threshold_types[channel-1] = 'low'
                threshold = float(self.spikeDetectWidget.lineEdit_dnThreshold.text())
                preInterval = int(self.spikeDetectWidget.lineEdit_preInterval.text())/1000
                postInterval = int(self.spikeDetectWidget.lineEdit_postInterval.text())/1000
                spikeRegions, spikeTicks = self.spikeDetect_lowThreshold(threshold, data, self.nData.t, preInterval, postInterval, self.nData.sampling_rate)
            
            for item in self.spikeRegionItems1[channel-1]:
                self.plottingWidget.plotWidget.removeItem(item)
            
            if channel == self.currentChannel:
                for item in self.spikeRegionItems2[channel-1]:
                    self.spikeAnalysisWidget.singleChannelWidget.plotWidget.removeItem(item) 

            self.spikeRegionItems1[channel-1] = []
            self.spikeRegionItems2[channel-1] = []
            
            for region in spikeRegions:
                spikeRegionItem1 = SpikeRegionItem(self, channel, region[0], region[1], self.interval_chan2chan)
                spikeRegionItem2 = SpikeRegionItem(self, 1, region[0], region[1], self.interval_chan2chan)
                self.spikeRegionItems1[channel-1].append(spikeRegionItem1)
                self.spikeRegionItems2[channel-1].append(spikeRegionItem2)
                self.plottingWidget.plotWidget.addItem(spikeRegionItem1)
                
            for item in self.spikeRegionItems2[self.currentChannel-1]:
                self.spikeAnalysisWidget.singleChannelWidget.plotWidget.addItem(item)
            
            for ticks in spikeTicks:
                start, end = ticks
                y = data[start:end]
                spikeData.append(y)
                
            self.spikeData[channel-1] = spikeData
    
    def updateSpikeScope(self, channel):
        if len(self.spikeData[channel-1]) > 0:
            mainScope = self.spikeAnalysisWidget.spikeScopeWidget
            geometryScope = self.spikeAnalysisWidget.geometrySignalWidget.geometrySpikeWidget.scopes[channel-1].plotWidget
            
            mainScope.plotItem.clear()
            geometryScope.plotItem.clear()
            
            initial_spike = self.spikeData[channel-1][1]
            center = int(np.argmax(initial_spike)) if abs(max(initial_spike)) >= abs(min(initial_spike)) else int(np.argmin(initial_spike))

            t = [(i-center)*(1/self.nData.sampling_rate) for i in range(len(initial_spike))]
            
            #Spike 개별 Plotting
            for spike in self.spikeData[channel-1]:
                color = pg.intColor(channel-1, hues=len(self.nData.channels), alpha=60)
                nPen = pg.mkPen(color)
                mainScope.plot(t,spike,pen=nPen)
                geometryScope.plot(t,spike,pen=nPen)
            
            #Average Spike Plotting
            mean = np.mean(self.spikeData[channel-1], axis=0).tolist()
            mainScope.plot(t,mean,pen=(255,255,255))
            geometryScope.plot(t,mean,pen=(255,255,255))
            geometryScope.setYRange(-self.interval_chan2chan/2,self.interval_chan2chan*0.8)
    
            #Average Spike Peak to Peak 표시
            p2p = max(mean) - min(mean)
            p2p = round(p2p, 2)
            mainScope.setText(f"Peak to peak: {p2p} μV")
            geometryScope.setText(f"{p2p} μV")
            
    
    def updatePlot_single(self, channel):
        self.spikeAnalysisWidget.singleChannelWidget.plotWidget.plotItem.clear()
        xd, yd = self.plotDataItems[channel-1].getOriginalDataset()
        centerline = self.interval_chan2chan*(channel-1)
        yd = yd + centerline
        self.spikeAnalysisWidget.singleChannelWidget.plotWidget.plot(xd, yd, pen=(channel-1,len(self.nData.channels)))
        
        if self.isUpThreshold:
            self.spikeAnalysisWidget.singleChannelWidget.plotWidget.addItem(self.upThresholdLine_single)
        
        if self.isDnThreshold:
            self.spikeAnalysisWidget.singleChannelWidget.plotWidget.addItem(self.dnThresholdLine_single)
        
    def spikeDetect_highThreshold(self, threshold, data, t, preInterval, postInterval, sampling_rate):
        spikeRegions = []
        spikeTicks = []
        preTicks = round(preInterval*sampling_rate)
        postTicks = round(postInterval*sampling_rate)
        mergeTicks = round((preTicks+postTicks)/4)
        
        #Threshold scan
        ThresPoints = [] 
        for i, value in enumerate(data):
            if value > threshold:
                ThresPoints.append(i)
        
        if len(ThresPoints) > 0:
            #Group scanned points 
            grouped_list = []
            current_group = [ThresPoints[0]]
            for p in ThresPoints[1:]:
                if p - current_group[-1] <= mergeTicks:
                    current_group.append(p)
                else:
                    grouped_list.append(current_group)
                    current_group = [p]
                    
            grouped_list.append(current_group)
            
            #Positive peak detect
            peaks = []
            for group in grouped_list:
                list_val = [data[p] for p in group]
                idx_peak = list_val.index(max(list_val))
                peaks.append(group[idx_peak])
            
            for peak in peaks:
                if peak-preTicks > 0 and peak+postTicks < len(t)-1:
                    spikeRegions.append([(peak-preTicks)/sampling_rate, (peak+postTicks)/sampling_rate])
                    spikeTicks.append([peak-preTicks, peak+postTicks])
        
        return spikeRegions, spikeTicks

    def spikeDetect_lowThreshold(self, threshold, data, t, preInterval, postInterval, sampling_rate):
        spikeRegions = []
        spikeTicks = []
        preTicks = round(preInterval*sampling_rate)
        postTicks = round(postInterval*sampling_rate)
        mergeTicks = round((preTicks+postTicks)/4)
        
        #Threshold scan
        ThresPoints = [] 
        for i, value in enumerate(data):
            if value < threshold:
                ThresPoints.append(i)
        
        if len(ThresPoints) > 0:
            #Group scanned points
            grouped_list = []
            current_group = [ThresPoints[0]]
            for p in ThresPoints[1:]:
                if p - current_group[-1] <= mergeTicks:
                    current_group.append(p)
                else:
                    grouped_list.append(current_group)
                    current_group = [p]
                    
            grouped_list.append(current_group)
            
            #Positive peak detect
            peaks = []
            for group in grouped_list:
                list_val = [data[p] for p in group]
                idx_peak = list_val.index(min(list_val))
                peaks.append(group[idx_peak])
            
            for peak in peaks:
                if peak-preTicks > 0 and peak+postTicks < len(t)-1:
                    spikeRegions.append([(peak-preTicks)/sampling_rate, (peak+postTicks)/sampling_rate])
                    spikeTicks.append([peak-preTicks, peak+postTicks])

        return spikeRegions, spikeTicks

    def spikeDetect_bothThreshold(self, highThreshold, lowThreshold, mergeWindow, data, t, preInterval, postInterval, sampling_rate):
        spikeRegions = []
        spikeTicks = []
        preTicks = round(preInterval*sampling_rate)
        postTicks = round(postInterval*sampling_rate)
        mergeTicks = round(mergeWindow*sampling_rate)

        #Threshold scan (either direction)
        ThresPoints = []
        for i, value in enumerate(data):
            if value > highThreshold or value < lowThreshold:
                ThresPoints.append(i)

        if len(ThresPoints) > 0:
            #Group scanned points
            grouped_list = []
            current_group = [ThresPoints[0]]
            for p in ThresPoints[1:]:
                if p - current_group[-1] <= mergeTicks:
                    current_group.append(p)
                else:
                    grouped_list.append(current_group)
                    current_group = [p]

            grouped_list.append(current_group)

            #Most prominent deflection per group (peak or trough, whichever is larger in magnitude)
            peaks = []
            for group in grouped_list:
                idx_peak = max(group, key=lambda p: abs(data[p]))
                peaks.append(idx_peak)

            for peak in peaks:
                if peak-preTicks > 0 and peak+postTicks < len(t)-1:
                    spikeRegions.append([(peak-preTicks)/sampling_rate, (peak+postTicks)/sampling_rate])
                    spikeTicks.append([peak-preTicks, peak+postTicks])

        return spikeRegions, spikeTicks

    def plotPSD(self, channel=1, psdData=[], freqRange=[0,2000]):
        try:
            freqs, psd_result = psdData
            psd_result_db = 10*np.log10(psd_result)
            self.frequencyAnalysisWidget.plotWidget_psd.plotItem.clear()
            pen = pg.mkPen(channel,len(self.nData.channels), width=2)
            self.frequencyAnalysisWidget.plotWidget_psd.plot(freqs, psd_result_db, pen=pen)
            self.frequencyAnalysisWidget.plotWidget_psd.setXRange(freqRange[0],freqRange[1])
            
            delta_power = self.get_band_power(freqs, psd_result, 0.5, 4)
            theta_power = self.get_band_power(freqs, psd_result, 4, 8)
            alpha_power = self.get_band_power(freqs, psd_result, 8, 13)
            beta_power = self.get_band_power(freqs, psd_result, 13, 30)
            gamma_power = self.get_band_power(freqs, psd_result, 30, 80)
            highgamma_power = self.get_band_power(freqs, psd_result, 80, 150)
            
            win = self.frequencyAnalysisWidget.plotWidget_psdBand
            win.plotItem.clear()
            bands = ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma', 'High Gamma']
            powers = [delta_power, theta_power, alpha_power, beta_power, gamma_power, highgamma_power]
            
            win.setYRange(0, max(powers) * 1.2)
            
            x_indices = np.arange(len(bands))
            x_axis = win.getAxis('bottom')
            x_axis.setTicks([list(zip(x_indices, bands))])
        
            legend = win.addLegend(offset=(10, 10),)
        
            bar_width = 0.5
        
            for i, (band_name, power) in enumerate(zip(bands, powers)):
                bg_item = pg.BarGraphItem(
                    x=[x_indices[i]], 
                    height=[power], 
                    width=bar_width, 
                    brush=pg.mkBrush(i,len(bands)), 
                    pen=pg.mkPen('k', width=0.8) 
                )
                win.addItem(bg_item)
        
                sample = pg.ItemSample(bg_item)
                legend.addItem(sample, f"{band_name} ({power:.1f})")
                
        except Exception as e:
            self.frequencyAnalysisWidget.plotWidget_psd.plotItem.clear()
            self.frequencyAnalysisWidget.plotWidget_psdBand.plotItem.clear()    
            print(e)
    
    def plotSpectrogram(self, channel=1, freqRange=[0,2000]):
        win = self.frequencyAnalysisWidget.plotWidget_spectrogram.plotWidget
        win.plotItem.clear()
        try:
            img = self.frequencyAnalysisWidget.image_item
            colorbar = self.frequencyAnalysisWidget.colorbar
            
            f, times, Sxx = self.spectrogramData[channel-1]
            Sxx_db = 10*np.log10(Sxx + 1e-10)
            
            win.setYRange(freqRange[0],freqRange[1])
            
            img.setImage(Sxx_db.T)
            
            x_min, x_max = times[0], times[-1]
            y_min, y_max = f[0], f[-1]
            
            img.setRect(pg.QtCore.QRectF(x_min, y_min, x_max - x_min, y_max - y_min))
        
            # 'viridis', 'plasma', 'inferno', 'turbo' 등 다양한 컬러맵 선택 가능
            cmap = pg.colormap.get('viridis')
            img.setColorMap(cmap)
        
            colorbar.setLevels(values=(Sxx_db.min(), Sxx_db.max()))
            
            #colorbar = pg.ColorBarItem(values=(np.percentile(Sxx_db, 5), np.percentile(Sxx_db, 98)), colorMap=cmap)
            #colorbar.setImageItem(img, insert_in=self.frequencyAnalysisWidget.plotWidget_spectrogram.plotWidget.getPlotItem())
        except Exception as e:
            print(e)
        
    def spectrogram(self, data, windowSize, overlap):
        noverlap = int(windowSize*overlap)
        f, times, Sxx = signal.spectrogram(data, fs=self.nData.sampling_rate, nperseg=windowSize, noverlap=noverlap)
        return [f, times, Sxx]
    
    def psd(self, data):
        freqs, psd_result = signal.welch(data, fs=self.nData.sampling_rate, nperseg=int(self.nData.sampling_rate*10))
        return [freqs, psd_result]
    
    def get_band_power(self, freqs, psd, low_freq, high_freq):
        idx_band = np.logical_and(freqs >= low_freq, freqs <= high_freq)
        band_power = integrate.simpson(psd[idx_band], x=freqs[idx_band])
        return band_power
    
    def notchFilter(self, data):
        nyquist = self.nData.sampling_rate/2
        data_filtered = data
        for h in range(1, self.numHarmonics+1):
            freq = self.freqNotch*h
            if freq >= nyquist:
                break
            b, a = signal.iirnotch(freq, self.notchQfactor, self.nData.sampling_rate)
            data_filtered = signal.lfilter(b, a, data_filtered)
        return data_filtered

    def smoothFilter(self, data):
        if self.smoothMethod == "Median":
            window = self.smoothWindow
            if window % 2 == 0:
                window += 1
            window = min(window, len(data) if len(data) % 2 == 1 else len(data)-1)
            window = max(window, 1)
            return signal.medfilt(data, kernel_size=window)

        elif self.smoothMethod == "Gaussian":
            from scipy.ndimage import gaussian_filter1d
            return gaussian_filter1d(data, sigma=self.smoothSigma)

        elif self.smoothMethod == "Savitzky-Golay":
            window = self.smoothWindow
            if window % 2 == 0:
                window += 1
            window = min(window, len(data) if len(data) % 2 == 1 else len(data)-1)
            order = min(self.smoothOrder, window-1)
            return signal.savgol_filter(data, window_length=window, polyorder=order)

        return data

    def butter_highpass(self, data):
        b, a = signal.butter(self.ordHighPass, self.freqHighPass, 'high', fs = self.nData.sampling_rate)
        data_filtered = signal.lfilter(b, a, data)
        return data_filtered
    
    def butter_lowpass(self, data):
        b, a = signal.butter(self.ordLowPass, self.freqLowPass, 'low', fs = self.nData.sampling_rate)
        data_filtered = signal.lfilter(b, a, data)
        return data_filtered
    
    def carFilter(self, datas=[], exclude_channels=[]):
        if len(datas) > 0:
            good_channels = [ch for ch in range(len(datas)) if ch not in exclude_channels]
            common_avearge = np.mean(datas[good_channels, :], axis=0, keepdims=True)
            datas_filtered = datas - common_avearge
            return datas_filtered
        else: return []
    
    def cmrFilter(self, datas=[], exclude_channels=[]):
        if len(datas) > 0:
            good_channels = [ch for ch in range(len(datas)) if ch not in exclude_channels]
            common_avearge = np.median(datas[good_channels, :], axis=0, keepdims=True)
            datas_filtered = datas - common_avearge
            return datas_filtered
        else: return []
    
    def getFilteredData(self, channel):
        xd, yd = self.plotDataItems[channel-1].getOriginalDataset()
        centerline = self.interval_chan2chan*(channel-1)
        yd = yd + centerline
        return yd
    
    @Slot()
    def lineEdit_upThreshold_editingFinished(self):
        value = int(self.spikeDetectWidget.lineEdit_upThreshold.text())
        centerline = self.interval_chan2chan*(self.currentChannel-1)
        self.upThresholdLine.setValue(value - centerline)
        self.upThresholdLine_single.setValue(value)
    
    @Slot()
    def lineEdit_dnThreshold_editingFinished(self):
        value = int(self.spikeDetectWidget.lineEdit_dnThreshold.text())
        centerline = self.interval_chan2chan*(self.currentChannel-1)
        self.dnThresholdLine.setValue(value - centerline)
        self.dnThresholdLine_single.setValue(value)
    
    @Slot()
    def pushButton_applyFilter_pressed(self):
        self.isNotch = self.filterWidget.checkBox_notch.isChecked()
        self.isHighPass = self.filterWidget.checkBox_highpass.isChecked()
        self.isLowPass = self.filterWidget.checkBox_lowpass.isChecked()
        self.ordHighPass = int(self.filterWidget.comboBox_highOrder.currentText())
        self.ordLowPass = int(self.filterWidget.comboBox_lowOrder.currentText())
        self.freqNotch = int(self.filterWidget.lineEdit_notch.text())
        self.numHarmonics = int(self.filterWidget.lineEdit_harmonics.text())
        self.freqHighPass = int(self.filterWidget.lineEdit_highpass.text())
        self.freqLowPass = int(self.filterWidget.lineEdit_lowpass.text())
        self.isCar = self.filterWidget.checkBox_car.isChecked()
        self.isCmr = self.filterWidget.checkBox_cmr.isChecked()
        self.isSmooth = self.filterWidget.checkBox_smooth.isChecked()
        self.smoothMethod = self.filterWidget.comboBox_smoothMethod.currentText()
        self.smoothWindow = int(self.filterWidget.lineEdit_smoothWindow.text())
        self.smoothOrder = int(self.filterWidget.lineEdit_smoothOrder.text())
        self.smoothSigma = int(self.filterWidget.lineEdit_smoothSigma.text())

        self.updatePlots()
    
    @Slot()
    def pushButton_runPSD_pressed(self):
        if self.freqeuncyAnalysisPanel.checkbox_psd_averaging.isChecked() :
            for channel in self.nData.channels:
                if self.freqeuncyAnalysisPanel.comboBox_psd_dataType.currentText() == "Raw data":
                    self.psdData[channel-1] = self.psd(self.nData.data[channel-1])
                    
                elif self.freqeuncyAnalysisPanel.comboBox_psd_dataType.currentText() == "Filtered data":
                    data = self.getFilteredData(channel)
                    self.psdData[channel-1] = self.psd(data)
            avg_psd = np.mean(self.psdData, axis=0)
            self.plotPSD(1, avg_psd)
        
        else:
            if self.freqeuncyAnalysisPanel.comboBox_psd_dataType.currentText() == "Raw data":
                self.psdData[self.currentChannel-1] = self.psd(self.nData.data[self.currentChannel-1])
            elif self.freqeuncyAnalysisPanel.comboBox_psd_dataType.currentText() == "Filtered data":
                data = self.getFilteredData(self.currentChannel)
                self.psdData[self.currentChannel-1] = self.psd(data)
            self.plotPSD(self.currentChannel, self.psdData[self.currentChannel-1])
    
    @Slot()
    def pushButton_runSpectrogram_pressed(self):
        winSize = int(self.freqeuncyAnalysisPanel.lineEdit_spectrogram_windowSize.text())
        overlap = int(self.freqeuncyAnalysisPanel.lineEdit_spectrogram_overlap.text())*0.01
        if self.freqeuncyAnalysisPanel.comboBox_spectrogram_dataType.currentText() == "Raw data":
            self.spectrogramData[self.currentChannel-1] = self.spectrogram(self.nData.data[self.currentChannel-1],winSize,overlap)
        elif self.freqeuncyAnalysisPanel.comboBox_spectrogram_dataType.currentText() == "Filtered data":
            data = self.getFilteredData(self.currentChannel)
            self.spectrogramData[self.currentChannel-1] = self.spectrogram(data,winSize,overlap)
        self.plotSpectrogram(self.currentChannel)
    
    def ensureSpatialSignalWidget(self):
        """Lazily builds the real GLViewWidget-backed nSpatialSignalWidget on first
        use, instead of on every file open, so a broken OpenGL context can't corrupt
        the rest of the UI before the user ever visits this tab."""
        if self.spatialSignalGLReady:
            return
        self.spatialSignalGLReady = True
        realWidget = nSpatialSignalWidget(self)
        self.tabWidget_right.removeTab(self.spatialSignalTabIndex)
        self.tabWidget_right.insertTab(self.spatialSignalTabIndex, realWidget, QIcon("/assets/sig.png"), "Spatial Signal")
        self.spatialSignalWidget = realWidget

    @Slot(int)
    def tabWidget_right_currentChanged(self, index):
        if index == self.spatialSignalTabIndex:
            self.ensureSpatialSignalWidget()

    @Slot()
    def pushButton_runSpatialPlot_pressed(self):
        self.ensureSpatialSignalWidget()
        t_start = float(self.spatialSignalPanel.lineEdit_time_start.text())
        t_end = float(self.spatialSignalPanel.lineEdit_time_end.text())
        print(f"{t_start} - {t_end}")
        
        idx_start = int(t_start*self.nData.sampling_rate)
        idx_end = int(t_end*self.nData.sampling_rate)
        
        filtered_datas = [self.getFilteredData(ch) for ch in self.nData.channels]
        
        t_sliced = self.nData.t[idx_start:idx_end]
        data_sliced = [ch[idx_start:idx_end] for ch in filtered_datas]
        
        data_sliced = np.array(data_sliced)
        self.spatialSignalWidget.setView(self.grid_map, t_sliced, data_sliced, grid_size_x=8, grid_size_y=4)
    
    @Slot()
    def comboBox_channelName_currentIndexChanged(self, idx):
        self.channelSelected(idx+1)
    
    @Slot()
    def channelSelected(self, channel = None):
        if channel is None or channel < 1 or channel > len(self.nData.channels):
            return
        if self.currentChannel != None:
            self.channelRegionItems[self.currentChannel-1].unselect()
        self.currentChannel = channel
        self.channelRegionItems[channel-1].select()
        
        self.inspectorWidget.comboBox_channelName.blockSignals(True) 
        self.inspectorWidget.comboBox_channelName.setCurrentIndex(channel-1)
        self.inspectorWidget.comboBox_channelName.blockSignals(False)
        
        self.updatePlot_single(self.currentChannel)
        self.updateSpikeScope(self.currentChannel)
        
        self.plotPSD(channel,self.psdData[channel-1])
        self.plotSpectrogram(channel)
    
    @Slot()
    def checkBox_upThreshold_checkStateChanged(self, state):
        if state == Qt.Unchecked:
            self.isUpThreshold = False
            self.plottingWidget.plotWidget.removeItem(self.upThresholdLine)
            self.spikeAnalysisWidget.singleChannelWidget.plotWidget.removeItem(self.upThresholdLine_single)
        elif state == Qt.Checked:
            self.isUpThreshold = True
            self.plottingWidget.plotWidget.addItem(self.upThresholdLine)
            self.spikeAnalysisWidget.singleChannelWidget.plotWidget.addItem(self.upThresholdLine_single)

    @Slot()
    def checkBox_dnThreshold_checkStateChanged(self, state):
        if state == Qt.Unchecked:
            self.isDnThreshold = False
            self.plottingWidget.plotWidget.removeItem(self.dnThresholdLine)
            self.spikeAnalysisWidget.singleChannelWidget.plotWidget.removeItem(self.dnThresholdLine_single)
        elif state == Qt.Checked:
            self.isDnThreshold = True
            self.plottingWidget.plotWidget.addItem(self.dnThresholdLine)
            self.spikeAnalysisWidget.singleChannelWidget.plotWidget.addItem(self.dnThresholdLine_single)

    @Slot()
    def checkBox_allChannels_checkStateChanged(self, state):
        if state == Qt.Unchecked:
            self.isDetectAllChannels = False
        elif state == Qt.Checked:
            self.isDetectAllChannels = True
    
    @Slot()
    def upThresholdLine_positionChanged(self):
        if self.currentChannel != None:
            centerLine = -self.interval_chan2chan * (self.currentChannel-1)
            thresVal = self.upThresholdLine.value() - centerLine
            self.spikeDetectWidget.lineEdit_upThreshold.setText(f'{thresVal}')
            
    @Slot()
    def dnThresholdLine_positionChanged(self):
        if self.currentChannel != None:
            centerLine = -self.interval_chan2chan * (self.currentChannel-1)
            thresVal = self.dnThresholdLine.value() - centerLine
            self.spikeDetectWidget.lineEdit_dnThreshold.setText(f'{thresVal}')
    
    @Slot()
    def upThresholdLine_single_positionChanged(self):
        if self.currentChannel != None:
            thresVal = self.upThresholdLine_single.value()
            self.spikeDetectWidget.lineEdit_upThreshold.setText(f'{thresVal}')
    
    @Slot()
    def dnThresholdLine_single_positionChanged(self):
        if self.currentChannel != None:
            thresVal = self.dnThresholdLine_single.value()
            self.spikeDetectWidget.lineEdit_dnThreshold.setText(f'{thresVal}')
    
    @Slot()
    def pushButton_runDetection_pressed(self):
        if self.isDetectAllChannels:
            for channel in self.nData.channels:
                self.runSpikeDetection(channel)

                if self.isUpThreshold or self.isDnThreshold:
                    self.updateSpikeScope(channel)

        else:
            self.runSpikeDetection(self.currentChannel)

            if self.isUpThreshold or self.isDnThreshold:
                self.updateSpikeScope(self.currentChannel)
    
    @Slot()
    def pushButton_runClustering_pressed(self):
        clusteringWidget = self.spikeAnalysisWidget.geometrySignalWidget.clusteringWidget
        clusteringWidget.plotWidget.plotItem.clear()

        for item in self.clusterMeanItems.values():
            self.spikeAnalysisWidget.spikeScopeWidget.removeItem(item)
        self.clusterMeanItems = {}
        self.clusterScatterItems = {}
        self.clusterData[self.currentChannel-1] = None

        channel = self.currentChannel
        spikes = self.spikeData[channel-1]
        if len(spikes) < 2:
            clusteringWidget.setResults([])
            return

        X = np.array(spikes, dtype=np.float64)
        Xc = X - X.mean(axis=0, keepdims=True)
        U, S, _ = np.linalg.svd(Xc, full_matrices=False)
        pcs = U[:, :2] * S[:2]

        algorithm = clusteringWidget.comboBox_algorithm.currentText()

        if algorithm == "Isosplit":
            from isosplit6 import isosplit6
            labels = isosplit6(pcs)
            n_clusters = len(set(labels.tolist()))
        else:
            n_clusters = int(clusteringWidget.lineEdit_numClusters.text())
            n_clusters = max(1, min(n_clusters, len(spikes)))

            if algorithm == "GMM":
                from sklearn.mixture import GaussianMixture
                labels = GaussianMixture(n_components=n_clusters, random_state=0).fit_predict(pcs)
            else:
                from sklearn.cluster import KMeans
                labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit_predict(pcs)

        if n_clusters > 1:
            from sklearn.metrics import silhouette_samples
            silhouette = silhouette_samples(pcs, labels)
        else:
            silhouette = np.full(len(labels), float('nan'))

        center = int(np.argmax(spikes[0])) if abs(max(spikes[0])) >= abs(min(spikes[0])) else int(np.argmin(spikes[0]))
        t = [(i-center)*(1/self.nData.sampling_rate) for i in range(len(spikes[0]))]

        clustersInfo = []
        for k in sorted(set(labels.tolist())):
            mask = labels == k
            color = pg.intColor(k, hues=n_clusters)
            scatterItem = clusteringWidget.plotWidget.plot(pcs[mask, 0], pcs[mask, 1], pen=None,
                                             symbol='o', symbolBrush=color, symbolPen=None, symbolSize=7)
            meanWave = X[mask].mean(axis=0)
            self.clusterScatterItems[int(k)] = scatterItem
            clustersInfo.append(dict(
                label=int(k),
                n=int(mask.sum()),
                iso=isolation_distance(pcs, labels, k),
                lratio=l_ratio(pcs, labels, k),
                sil=float(silhouette[mask].mean()) if mask.any() else float('nan'),
                p2p=round(max(meanWave)-min(meanWave),2)
            ))

        for i, k in enumerate(labels):
            color = pg.intColor(int(k), hues=n_clusters)
            color.setAlpha(80)
            if i < len(self.spikeRegionItems1[channel-1]):
                self.spikeRegionItems1[channel-1][i].setBrush(color)
                self.spikeRegionItems1[channel-1][i].update()
            if i < len(self.spikeRegionItems2[channel-1]):
                self.spikeRegionItems2[channel-1][i].setBrush(color)
                self.spikeRegionItems2[channel-1][i].update()
        
        self.clusterData[self.currentChannel-1] = dict(channel=channel, labels=labels, waveforms=X, t=t, n_clusters=n_clusters)
        clusteringWidget.setResults(clustersInfo)

    @Slot()
    def clusterToggled(self, clusterLabel, checked):
        if self.clusterData[self.currentChannel-1] is None:
            return

        scatterItem = self.clusterScatterItems.get(clusterLabel)
        if scatterItem is not None:
            if checked:
                scatterItem.setSymbolPen(pg.mkPen('w', width=2))
                scatterItem.setSymbolSize(11)
            else:
                scatterItem.setSymbolPen(None)
                scatterItem.setSymbolSize(7)

        if checked:
            mask = self.clusterData[self.currentChannel-1]['labels'] == clusterLabel
            if not np.any(mask):
                return
            meanWave = self.clusterData[self.currentChannel-1]['waveforms'][mask].mean(axis=0)
            color = pg.intColor(clusterLabel, hues=self.clusterData[self.currentChannel-1]['n_clusters'])
            pen = pg.mkPen(color, width=3)
            item = self.spikeAnalysisWidget.spikeScopeWidget.plot(self.clusterData[self.currentChannel-1]['t'], meanWave, pen=pen)
            self.clusterMeanItems[clusterLabel] = item
        else:
            item = self.clusterMeanItems.pop(clusterLabel, None)
            if item is not None:
                self.spikeAnalysisWidget.spikeScopeWidget.removeItem(item)
        
    @Slot()
    def keyPlusPressed(self):
        self.adjustChan2Chan(self.minIntervalChange)
    
    @Slot()
    def keyMinusPressed(self):
        self.adjustChan2Chan(-self.minIntervalChange)

class nSpikeAnalysisWidget(QWidget):
    def __init__(self, parent=None, nData=NData()):
        super().__init__()
        self.setParent(parent)
        self.singleChannelWidget = nSingleChannelWidget(self, nData)
        self.singleChannelWidget.plotWidget.plotItem.setLabel('left', "Amplitude (μV)")
        self.spikeScopeWidget = nSpikeScopeWidget(self)
        self.geometrySignalWidget = nGeometrySignalWidget(self)
        
        self.setUI()
        
    def setUI(self):
        layout = QHBoxLayout()
        
        col_1 = QVBoxLayout()
        col_1.addWidget(self.singleChannelWidget)
        col_1.addWidget(self.spikeScopeWidget)
        
        layout.addLayout(col_1)
        layout.addWidget(self.geometrySignalWidget)
        
        self.setLayout(layout)
        
class nSingleChannelWidget(QWidget):
    def __init__(self, parent=None, nData=NData()):
        super().__init__()
        self.setParent(parent)
        self.nData = nData
        
        self.plotWidget = pg.PlotWidget()
        self.plotWidget.plotItem.setDownsampling(ds=True, auto=True, mode='peak')
        self.plotWidget.plotItem.setClipToView(True)
        self.viewBox = self.plotWidget.plotItem.getViewBox()
        self.plotWidget.plotItem.sigXRangeChanged.connect(self.xRangeChanged)
        
        self.scrollbar_h = QScrollBar(Qt.Orientation.Horizontal,self)
        self.scrollbar_h.valueChanged.connect(self.scrollbar_h_valueChanged)
        self.scroll_Scale = 1000
        
        self.xMin = 0
        self.xMax = nData.t[-1]
        
        self.viewBox.setXRange(0,10)
        
        self.setUI()
        
    def setUI(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        
        layout.addWidget(self.plotWidget)
        layout.addWidget(self.scrollbar_h)
        
        self.setLayout(layout)    
    
    @Slot()
    def xRangeChanged(self, viewbox, range_x):
        x_min, x_max = range_x
        view_span = x_max - x_min
        
        self.scrollbar_h.blockSignals(True)
        self.scrollbar_h.setPageStep(int(view_span*self.scroll_Scale))
        self.scrollbar_h.setRange(self.xMin*self.scroll_Scale, (self.xMax - view_span)*self.scroll_Scale)
        self.scrollbar_h.setValue(x_min*self.scroll_Scale)
        self.scrollbar_h.blockSignals(False)
    
    @Slot()
    def scrollbar_h_valueChanged(self,value):
        x_min = value/self.scroll_Scale
        view_span = self.scrollbar_h.pageStep()/self.scroll_Scale
        
        self.viewBox.setXRange(x_min, x_min+view_span, padding=0)

class nSpikeScopeWidget(pg.PlotWidget):
    def __init__(self, parent=None):
        super().__init__()
        self.setParent(parent)
        self.plotItem.setDownsampling(ds=True, auto=True, mode='peak')
        self.plotItem.setClipToView(True)
        
        self.textItem = pg.TextItem("0 μV", color=(255,255,255), anchor=(1,1))
        self.textItem.setParentItem(self.plotItem.getViewBox())
        
        self.plotItem.getViewBox().sigResized.connect(self.update_text_position)
        
        self.textMargin = [10, 10]
        
        self.update_text_position()
    
    def update_text_position(self):
        view_rect = self.plotItem.getViewBox().rect()
        self.textItem.setPos(view_rect.width() - self.textMargin[0], view_rect.height() - self.textMargin[1])
    
    def setText(self, text):
        self.textItem.setText(text)
    
    def setTextMargin(self, margin):
        self.textMargin = margin
        self.update_text_position()

class nGeometrySignalWidget(QTabWidget):
    def __init__(self, parent=None, nData=NData()):
        super().__init__()
        self.setParent(parent)
        self.nData = nData
        self.geometrySpikeWidget = nGeometrySpikeWidget(self, nData.channels)
        self.clusteringWidget = nClusteringWidget(self)

        self.setUI()
        self.setMaximumWidth(800)

    def setUI(self):
        self.addTab(self.geometrySpikeWidget, QIcon("/assets/sig.png"), "Geometric Spikes")
        self.addTab(self.clusteringWidget, QIcon("/assets/sig.png"), "Clustering")

class nGeometrySpikeWidget(QWidget):
    sigChannelSelected = Signal(int)
    def __init__(self, parent=None, channels=[], rows=8, columns=4):
        super().__init__()
        self.setParent(parent)
        self.channels = channels
        self.rows = rows
        self.columns = columns
        self.scopes = []
    
        self.geometry = [26,24,23,21,
                        27,25,22,20,
                        29,28,19,18,
                        31,30,17,16,
                        6,7,8,9,
                        4,5,10,11,
                        2,3,12,13,
                        0,1,14,15]
        self.setUI()
    
    def setUI(self):
        layout = QGridLayout() 
        layout.setSpacing(0)
        
        count = 1
        for row in range(self.rows):
            for col in range(self.columns):
                newScope = nComboScope(self,self.channels)
                newScope.currentChannel = count
                newScope.sigSelected.connect(self.scopeSelected)
                self.scopes.append(newScope)
                count = count+1
        
        ordered_list = []
        for order in self.geometry:
            ordered_list.append(self.scopes[order])
        
        count = 0
        for row in range(self.rows):
            for col in range(self.columns):
                layout.addWidget(ordered_list[count], row, col)
                count = count+1
        
        self.setLayout(layout)
    
    @Slot()
    def scopeSelected(self, channel):
        self.sigChannelSelected.emit(channel)

class nComboScope(QWidget):
    sigSelected = Signal(int)
    def __init__(self, parent=None, channels=[]):
        super().__init__()
        self.setParent(parent)           
        
        self.comboBox_channelName = QComboBox()
        self.comboBox_channelName.addItems(channels)
        self.comboBox_channelName.currentIndexChanged.connect(self.comboBox_channelName_currentIndexChanged)
        
        self.plotWidget = nSpikeScopeWidget()
        
        self.currentChannel = 1
        
        self.setUI()
    
    def setUI(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        #layout.addWidget(self.comboBox_channelName)
        layout.addWidget(self.plotWidget)
        
        self.setLayout(layout)
    
    # Mouse press event override
    def mousePressEvent(self, event):
        if event.button() == event.button().LeftButton:
            self.sigSelected.emit(self.currentChannel)
        
        super().mousePressEvent(event)
    
    @Slot()
    def comboBox_channelName_currentIndexChanged(self, idx):
        self.currentChannel = idx+1

class nFrequencyAnalysisWidget(QWidget):
    def __init__(self, parent, nData = NData()):
        super().__init__()
        self.setParent(parent)
        self.nData = nData
        
        self.plotWidget_psd = pg.PlotWidget()
        self.plotWidget_psd.getPlotItem().setLabel('left', 'Power', units='dB/Hz')
        self.plotWidget_psd.plotItem.setDownsampling(ds=True, auto=True, mode='peak')
        self.plotWidget_psd.plotItem.setClipToView(True)
        
        self.plotWidget_psdBand = pg.PlotWidget()
        
        self.plotWidget_spectrogram = nSingleChannelWidget(self, nData)
        self.image_item = pg.ImageItem()
        self.plotWidget_spectrogram.plotWidget.addItem(self.image_item)
        
        self.colorbar = pg.ColorBarItem(colorMap='viridis')
        self.colorbar.setImageItem(self.image_item)
        self.plotWidget_spectrogram.plotWidget.plotItem.layout.addItem(self.colorbar, 2, 2)
        
        self.setUI()
    
    def setUI(self):
        layout = QVBoxLayout()
        
        row_1 = QHBoxLayout()
        row_1.addWidget(self.plotWidget_psd)
        row_1.addWidget(self.plotWidget_psdBand)
        
        layout.addLayout(row_1)
        layout.addWidget(QHLine())
        layout.addWidget(self.plotWidget_spectrogram)
        
        self.setLayout(layout)

class nClusteringWidget(QWidget):
    sigClusterToggled = Signal(int, bool)

    def __init__(self, parent=None):
        super().__init__()
        self.setParent(parent)

        self.comboBox_algorithm = QComboBox()
        self.comboBox_algorithm.addItems(["KMeans", "GMM", "Isosplit"])
        self.comboBox_algorithm.currentTextChanged.connect(self.comboBox_algorithm_currentTextChanged)

        self.lineEdit_numClusters = QIntLineEdit("3", bottom=1, up=20)

        self.pushButton_runClustering = QPushButton()
        self.pushButton_runClustering.setText("Run Clustering")

        self.plotWidget = pg.PlotWidget()
        self.plotWidget.setLabel('bottom', "PC1")
        self.plotWidget.setLabel('left', "PC2")

        self.resultsLayout = QGridLayout()
        self.checkBoxes = []

        self.setUI()

    def setUI(self):
        layout = QVBoxLayout()

        layout.addWidget(QLabel("Spike Clustering"))
        layout.addWidget(QHLine())

        controlLayout = QGridLayout()
        controlLayout.addWidget(QLabel("Algorithm"), 0, 0)
        controlLayout.addWidget(self.comboBox_algorithm, 0, 1)
        controlLayout.addWidget(QLabel("Clusters"), 1, 0)
        controlLayout.addWidget(self.lineEdit_numClusters, 1, 1)

        layout.addLayout(controlLayout)
        layout.addWidget(self.pushButton_runClustering)
        layout.addWidget(self.plotWidget)

        layout.addWidget(QHLine())
        layout.addWidget(QLabel("Cluster Quality"))
        layout.addLayout(self.resultsLayout)
        layout.addWidget(QLabel("Recommended: Isolation Distance > 20, L-ratio < 0.05, Silhouette > 0.7"))

        self.setLayout(layout)

    @Slot(str)
    def comboBox_algorithm_currentTextChanged(self, text):
        # Isosplit determines the number of clusters automatically
        self.lineEdit_numClusters.setEnabled(text != "Isosplit")

    def setResults(self, clusters):
        self.checkBoxes = []

        while self.resultsLayout.count():
            item = self.resultsLayout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        self.resultsLayout.addWidget(QLabel("Cluster"), 0, 0)
        self.resultsLayout.addWidget(QLabel("Peak to peak"), 0, 1)
        self.resultsLayout.addWidget(QLabel("Isolation Dist."), 0, 2)
        self.resultsLayout.addWidget(QLabel("L-ratio"), 0, 3)
        self.resultsLayout.addWidget(QLabel("Silhouette"), 0, 4)

        for row, c in enumerate(clusters, start=1):
            checkBox = QCheckBox(f"Cluster {c['label']} (n={c['n']})")
            checkBox.toggled.connect(lambda checked, k=c['label']: self.sigClusterToggled.emit(k, checked))
            self.checkBoxes.append(checkBox)

            self.resultsLayout.addWidget(checkBox, row, 0)
            self.resultsLayout.addWidget(QLabel(self._fmt(c['p2p'])), row, 1)
            self.resultsLayout.addWidget(QLabel(self._fmt(c['iso'])), row, 2)
            self.resultsLayout.addWidget(QLabel(self._fmt(c['lratio'])), row, 3)
            self.resultsLayout.addWidget(QLabel(self._fmt(c['sil'])), row, 4)

    @staticmethod
    def _fmt(value):
        return "n/a" if value is None or np.isnan(value) else f"{value:.2f}"

class nSpatialSignalPlaceholder(QWidget):
    """Shown in the Spatial Signal tab until it's first opened, so the
    GLViewWidget/OpenGL context isn't created for every file that's loaded."""
    def __init__(self, parent=None):
        super().__init__()
        self.setParent(parent)
        layout = QVBoxLayout()
        layout.addWidget(QLabel("Loading..."))
        self.setLayout(layout)

    def setView(self, *args, **kwargs):
        pass

class nSpatialSignalWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__()
        self.setParent(parent)
        self.glViewWidget = gl.GLViewWidget()
        self.glViewWidget.setFormat(_glCompatFormat())

        self.gridItem = gl.GLGridItem()
        self.gridItem.setSize(x=10, y= 10, z=0)
        self.glViewWidget.addItem(self.gridItem)
        
        self.scrollbar_h = QScrollBar(Qt.Orientation.Horizontal,self)
        self.scrollbar_h.valueChanged.connect(self.scrollbar_h_valueChanged)
        
        self.viewData = None    
        self.surface = None
        self.grid_size_x = 4
        self.grid_size_y = 8
        
        self.currentFrame = 0
        
        self.downScale = 30
        
        self.setUI()
        
    
    def setUI(self):
        layout = QVBoxLayout()
        
        layout.addWidget(self.glViewWidget)
        layout.addWidget(self.scrollbar_h)
        
        self.setLayout(layout)
    
    def setView(self, grid_map, t, data, grid_size_x, grid_size_y):
        self.grid_map = grid_map
        #Surface 초기화
        if self.surface != None:
            self.glViewWidget.removeItem(self.surface)
        
        self.grid_size_x = grid_size_x
        self.grid_size_y = grid_size_y
        
        data = data/self.downScale
        self.viewData = data
        
        self.max_data = data.max()
        self.min_data = data.min()
        
        self.GLOBAL_MIN = np.percentile(data, 5)
        self.GLOBAL_MAX = np.percentile(data, 95)
        
        self.cmap = plt.get_cmap('jet')
        
        grid_data = data[grid_map,0]
        
        x = np.linspace(-grid_size_x, grid_size_x, grid_size_x)
        y = np.linspace(-grid_size_y, grid_size_y, grid_size_y)
        X, Y = np.meshgrid(x, y)
        
        #Surface 생성
        surface = gl.GLSurfacePlotItem(
                x=x, y=y, 
                z=grid_data,
                colors=self.get_colors(grid_data),
                shader=None,
                smooth=True
                )
        
        self.surface = surface
        
        self.glViewWidget.addItem(surface)
        
        self.currentFrame = 0
        
        self.scrollbar_h.setRange(0, len(t))
    
    def update_frame(self, frame):
        self.currentFrame = frame
        
        z_frame = self.viewData[self.grid_map, frame]/self.downScale
        self.surface.setData(z=z_frame, colors=self.get_colors(z_frame))
        
    def get_colors(self, z_data):
        # 정규화 (0.0 ~ 1.0)
        norm_z = (z_data - self.GLOBAL_MIN) / (self.GLOBAL_MAX - self.GLOBAL_MIN)
        #norm_z = (z_data - self.min_data) / (self.max_data - self.min_data)
        norm_z = np.clip(norm_z, 0.0, 1.0)
        
        # Matplotlib Colormap을 통과시켜 RGBA 값(0~1) 추출
        # cmap(norm_z) 결과 shape -> (grid_x, grid_y, 4)
        colors = self.cmap(norm_z)
        
        # 투명도(Alpha) 약간 조절 (필요시)
        colors[..., 3] = 0.9
        
        return colors
    
    @Slot()
    def scrollbar_h_valueChanged(self, value):
        if type(self.viewData) != type(None):
            self.update_frame(value)

class QHLine(QFrame):
    def __init__(self):
        super(QHLine, self).__init__()
        self.setFrameShape(QFrame.HLine)
        self.setFrameShadow(QFrame.Sunken)

class QVLine(QFrame):
    def __init__(self):
        super(QVLine, self).__init__()
        self.setFrameShape(QFrame.VLine)
        self.setFrameShadow(QFrame.Sunken)

class FixedWidthScrollArea(QScrollArea):
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        # Without this, QScrollArea only ever sizes its widget once (when
        # setWidget() is called) and never again, so collapsing/expanding a
        # panel afterward wouldn't shrink or grow the visible area.
        self.setWidgetResizable(True)

    def setWidget(self, widget):
        super().setWidget(widget)
        if widget:
            self.update_minimum_width()

    def update_minimum_width(self):
        if self.widget():
            content_width = self.widget().sizeHint().width()
            
            scrollbar_width = self.verticalScrollBar().sizeHint().width()
            
            total_width = content_width + scrollbar_width + (self.frameWidth() * 2)
            
            self.setMinimumWidth(total_width)
            self.setMaximumWidth(total_width)
        
class QIntLineEdit(QLineEdit):
    def __init__(self, text="0", bottom=0, up=100000):
        super().__init__()
        self.setText(text)
        intValidator = QIntValidator(bottom, up)
        self.setValidator(intValidator)    
        self.setCursorPosition(0)
        self.setAlignment(Qt.AlignRight)
        self.setMaximumWidth(self.fontMetrics().horizontalAdvance("0" * 8))
        self.setSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Fixed)

class QDoubleLineEdit(QLineEdit):
    def __init__(self, text="0", bottom=0, up=100000):
        super().__init__()
        self.setText(text)
        doubleValidator = QDoubleValidator(bottom, up, 2)
        self.setValidator(doubleValidator)    
        self.setCursorPosition(0)
        self.setAlignment(Qt.AlignRight)
        self.setMaximumWidth(self.fontMetrics().horizontalAdvance("0" * 8))
        self.setSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Fixed)


class ChannelRegionItem (pg.LinearRegionItem):
    sigChannelSelected = Signal(int)
    def __init__(self, parent = None, channelNumber = 1, minimum = 0, maximum = 1000):
        super().__init__()
        self.setParent(parent)
        self.setMovable(True)
        self.channelNumber = channelNumber
        self.orientation = 'horizontal'
        self.setRegion([minimum, maximum])
        
        self.setHoverBrush(QColor(128,128,128,50))
        self.setBrush(QColor(0,0,0,1))
    
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.sigChannelSelected.emit(self.channelNumber)
        
        super().mousePressEvent(event)
    
    def select(self):
        self.setBrush(QColor(128,128,128,50))
        self.update()
    
    def unselect(self):
        self.setBrush(QColor(0,0,0,1))
        self.update()

class ThresholdLine(pg.InfiniteLine):
    def __init__(self, parent):
        super().__init__()
        self.setParent(parent)
        self.setAngle(0)
        self.setPen(QColor(255,255,255,70))
        self.setHoverPen(QColor(255,255,255))
        self.setMovable(True)

class SpikeRegionItem(QGraphicsRectItem):
    def __init__(self, parent, channel, start, end, interval_chan2chan):
        self.setParent = parent
        y = -interval_chan2chan*(channel-1)-interval_chan2chan/2
        super().__init__(start, y, end-start, interval_chan2chan)
        self.setBrush(QColor(0,100,255,80))
        self.setPen(QColor(0,0,0,1))


QSurfaceFormat.setDefaultFormat(_glCompatFormat())

app = QApplication.instance()
if not app:
    app = QApplication(sys.argv)

# 2. Initialize and display your GUI window
window = MainWindow()
window.show()

# 3. Only trigger sys.exit if you own the primary execution sequence
# (Avoid sys.exit inside environments like Jupyter Notebooks or plugin hosts)
sys.exit(app.exec())