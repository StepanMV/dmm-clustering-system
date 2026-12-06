# This Python file uses the following encoding: utf-8
import time
import copy

from typing import Any, Dict, List

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import matplotlib.colors as mcolors

from ui.main_window.ui_main_window import Ui_MainWindow
from resources import rc_resource

from PIL import Image   # pip install Pillow(PIL)
from PySide6.QtCore import (
    Qt,
    QCoreApplication,
    QSettings,
    QMargins,
    QSize,
    QPoint,
    qDebug,
    QTimer,
    QThread,
    Signal
)
from PySide6.QtGui import (
    QAction,
    QIcon,
    QMouseEvent,
    QCursor,
    QIntValidator,
    QDoubleValidator,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QErrorMessage,
    QLabel,
    QMainWindow,
    QStatusBar,
    QGridLayout,
    QHBoxLayout,
    QWidget,
    QPushButton,
    QMenuBar,
    QSpacerItem,
    QSizePolicy,
    QFrame,
    QMdiArea,
    QMdiSubWindow,
    QGraphicsDropShadowEffect,
    QButtonGroup,
    QRadioButton,
    QFileDialog,
    QDockWidget,
    QComboBox,
    QScrollArea,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView
)

from src.ui.strategy_options_dialog import StrategyOptionsDialog
from ..widgets.qspliter.qspliter import QSpliter

from sklearn.datasets import make_moons, make_blobs, make_circles

from src.generation.make_dna import make_dna
from src.generation.make_spheres import make_spheres
from util.strategy_manager import (
    Context,
    StrategiesManager,
    StrategyRunConfig
)
from src.util.analysis_algorithms import dunn_index, dunn_index_mean, compute_pairwise_davies_bouldin , converter_to_c

import qstylizer.parser     # pip install qstylizer
import cv2                  # pip install opencv-python
import numpy as np          # pip install numpy
import csv                  # pip install csv
import os

# Установить в зависимости от количества ядер[5] на вашем компьютере.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(5))

# [1.1]
ORGANIZATION_NAME = 'RTU MIREA'
ORGANIZATION_DOMAIN = 'mirea.ru'
APPLICATION_NAME = 'ClustSystem'
APPLICATION_VERSION = '0.1.2'

# Яркая палитра цветов для кластеризации
BRIGHT_COLORS = [
    '#00FF00',  # Яркий зеленый
    '#0000FF',  # Яркий синий
    '#FF0000',  # Яркий красный
    '#00FFFF',  # Cyan
    '#FFA500',  # Оранжевый
    '#FF00FF',  # Magenta
    '#FFFF00',  # Желтый
    '#FF1493',  # Deep Pink
    '#00CED1',  # Dark Turquoise
    '#32CD32',  # Lime Green
    '#FF4500',  # Orange Red
    '#8A2BE2',  # Blue Violet
    '#FFD700',  # Gold
    '#DC143C',  # Crimson
    '#00FA9A',  # Medium Spring Green
    '#1E90FF',  # Dodger Blue
    '#FF69B4',  # Hot Pink
    '#7FFF00',  # Chartreuse
    '#FF6347',  # Tomato
    '#40E0D0',  # Turquoise
]

def get_cluster_colors(labels):
    """
    Получить яркие цвета для кластеров
    
    Parameters:
    -----------
    labels : ndarray
        Метки кластеров
        
    Returns:
    --------
    colors : list
        Список цветов для каждой точки
    """
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    # Создаем словарь соответствия меток и цветов
    label_to_color = {}
    for i, label in enumerate(unique_labels):
        if label == -1 or label == 0:  # Шум
            label_to_color[label] = '#000000'  # Черный для шума
        else:
            # Используем яркие цвета по кругу
            color_idx = (i - 1) % len(BRIGHT_COLORS)
            label_to_color[label] = BRIGHT_COLORS[color_idx]
    
    # Создаем массив цветов для каждой точки
    colors = [label_to_color[label] for label in labels]
    return colors

LIST_TYPE_DISTRIBUTION = ['Нормальное', 'Показательное', 'Биноминальное']

DEFAULT_VALUE = [100,  # n_sample
                 2,  # n_features
                 None,  # centers
                 1.0,  # cluster_std
                 (-0.1, 0.1),  # center_box
                 None,  # random_state(seed)
                 0.8,  # factor
                 None,  # noise
                 1.0,  # norm
                 0.0,  # y
                 0.0,  # z
                 False,  # shuffle
                 False  # return_centers
                 ]

switch_tootip_tw2_fr1 = [
    f"Количество точек [uint, (default: {DEFAULT_VALUE[0]})]",
    f"Количество фитчей [uint, (default: {DEFAULT_VALUE[1]})]",
    f"Количество центров [uint, (default: {DEFAULT_VALUE[2]})]",
    f"Стандартное отклонение кластеров [float, (default: {DEFAULT_VALUE[3]})]",
    f"Ограничивающая рамка для каждого центра кластера [tuple(float, float), (default: {DEFAULT_VALUE[4]})]",
    f"random_state (seed) [int, (default: {DEFAULT_VALUE[5]})]",
    f"коэффициент масштабирования [int, (default: {DEFAULT_VALUE[6]})]",
    f"noise [float, (default: {DEFAULT_VALUE[7]})]",
    f"Коэффициент нормировки [float: (default: {DEFAULT_VALUE[8]})]",
    f"Смещение по оси y для одномерных данных [float: (default: {DEFAULT_VALUE[9]})]",
    f"смещение по оси z для двумерных данных [float: (default: {DEFAULT_VALUE[10]})]",
    f"Следует ли перетасовывать точки? [bool, (default: {DEFAULT_VALUE[11]})]",
    f"Возвращать ли центры? [bool, (default: {DEFAULT_VALUE[12]})]"
    ]

# [1.2]
'''
    @brief  Инициализатор метаданных приложения для последующей их регистрации в реестре ОС.
'''


def init_config_app():
    QCoreApplication.setOrganizationName(ORGANIZATION_NAME)
    QCoreApplication.setOrganizationDomain(ORGANIZATION_DOMAIN)
    QCoreApplication.setApplicationName(APPLICATION_NAME)
    QCoreApplication.setApplicationVersion(APPLICATION_VERSION)

'''
    @brief  Worker класс для выполнения кластеризации в отдельном потоке.
'''


class ClusteringWorker(QThread):
    # Сигналы для передачи результатов в главный поток
    finished = Signal(str, dict)  # stratId, результаты
    error = Signal(str, str)  # stratId, сообщение об ошибке
    progress = Signal(str)  # сообщение о прогрессе

    def __init__(self, stratId: str, strategy, config: StrategyRunConfig,
                 clustering_type: str, data=None, pixels=None, image=None, imgType: int = 0):
        super().__init__()
        self.stratId = stratId
        self.strategy = strategy
        self.config = config
        self.clustering_type = clustering_type  # 'points' или 'image'
        # Копируем данные для thread-safety
        if data is not None:
            self.data = copy.deepcopy(data) if isinstance(data, list) else data.copy() if hasattr(data, 'copy') else data
        else:
            self.data = None
        if pixels is not None:
            self.pixels = pixels.copy() if hasattr(pixels, 'copy') else pixels
        else:
            self.pixels = None
        if image is not None:
            self.image = image.copy() if hasattr(image, 'copy') else image
        else:
            self.image = None
        self.imgType = imgType

    def run(self):
        """Выполнение кластеризации в отдельном потоке"""
        try:
            self.progress.emit(f'Обработка: {StrategiesManager.strategies()[self.stratId].name}...')
            
            # Создаем новый контекст для этого потока (thread-safe)
            context = Context(self.strategy)

            results = {}
            
            if self.clustering_type == 'points':
                # Кластеризация точек
                tic = time.process_time()
                labels = context.do_some_clustering_points(self.data, self.config)
                toc = time.process_time()
                elapsed = toc - tic
                
                results = {
                    'type': 'points',
                    'labels': labels,
                    'elapsed': elapsed,
                    'data': self.data
                }
            else:
                # Кластеризация изображений
                tic = time.process_time()
                labels = context.do_some_clustering_image(
                    self.pixels, self.config, self.imgType)
                toc = time.process_time()
                elapsed = toc - tic
                
                clustered_image = labels.reshape(self.image.shape[:2])
                
                results = {
                    'type': 'image',
                    'labels': labels,
                    'elapsed': elapsed,
                    'image': self.image,
                    'clustered_image': clustered_image
                }

            # Отправляем результаты в главный поток
            self.finished.emit(self.stratId, results)
            
        except Exception as e:
            # Отправляем ошибку в главный поток
            self.error.emit(self.stratId, str(e))


'''
    @brief  Основной класс приложения.
'''


class MainWindow(QMainWindow):
    '''
        @brief  Инициализация приложения.
    '''

    def __init__(self, parent=None):
        super().__init__(parent)
        # Инициализация gui окна.
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        # Хранилище опций стратегий
        self.__strategiesConfigs: Dict[str, StrategyRunConfig] = dict()
        # Позиция перемещения курсора мышки при изменении размеров окна.
        self.setProperty('dragPos', None)
        # Флаг переключения подокон в левом окне.
        self.setProperty('fl', True)
        # Границы отключены
        # Отключение класической рамки обрамления.
        self.setWindowFlag(Qt.FramelessWindowHint)
        # Отслеживание мышки
        # Включение для отслеживания курсора мышки с последующим изменением размеров окна.
        self.setMouseTracking(True)
        # Инициализация базового gridlayout и возвращение вложенного основного gridlayout
        # для настройки пользовательских компонентов
        self.init_gridBase()  # Инициализация базового GridLayout
        # Инициализация компонентов на левой нижней панели
        self.init_grid_subWinLeft()
        # Инициализация компонентов на правой нижней панели
        self.init_grid_subWinRight()
        # Создания явного QStatusBar т. к. default не так работает как нужно.
        self.setStatusBar(QStatusBar())
        # Создания явного QCursor т. к. default не так работает как нужно.
        self.cursor1 = QCursor()
        self.setCursor(self.cursor1)
        # Переменные для асинхронной обработки кластеризации
        self.__clustering_queue: List[Dict] = []
        self.__current_worker: ClusteringWorker | None = None

    '''
        @brief  Инициализация базового GridLayout.
    '''

    def init_gridBase(self) -> None:  # QGridLayout()
        grid = QGridLayout(objectName='gridBasis')
        grid.addWidget(QPushButton(icon=QIcon(':/icons/icon.ico')), 0, 0, 1, 1,
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.label = QLabel(APPLICATION_NAME, self, objectName='labelClassA')
        grid.addWidget(self.label, 0, 1, 1, 1,
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        hlayout = QHBoxLayout(contentsMargins=QMargins(0, 0, 0, 0))
        grid.addWidget(QWidget(layout=hlayout), 0, 2, 1,
                       1, Qt.AlignmentFlag.AlignRight)
        hlayout.addWidget(QPushButton("-", statusTip="Свернуть",
                                      clicked=lambda: self.setWindowState(
                                          self.windowState() ^ Qt.WindowState.WindowMinimized)),
                          1, Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignTop)
        hlayout.addWidget(QPushButton("+", statusTip="Развернуть/Восстановить",
                                      clicked=lambda: self.setWindowState(
                                          self.windowState() ^ Qt.WindowState.WindowFullScreen)),
                          2, Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignTop)
        hlayout.addWidget(QPushButton("☼", statusTip="Закрыть", clicked=lambda: self.close()),
                          3, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        self.setCentralWidget(QWidget(layout=grid))
        # ------------------------------------------------------------------------------------------------- #
        self.widget1 = QWidget(objectName='widgetElem',
                               fixedWidth=0.5 * self.width())
        self.widget1.setLayout(QGridLayout(objectName='gridBase'))
        dropShawdowEffect1 = QGraphicsDropShadowEffect(self.widget1, color=Qt.GlobalColor.gray, blurRadius=25,
                                                       # Обеспечивает размытие по контору.
                                                       offset=QPoint(5, 5))
        self.widget1.setGraphicsEffect(dropShawdowEffect1)
        grid.addWidget(self.widget1, 2, 0, 1, 1)
        # ------------------------------------------------------------------------------------------------- #
        self._mdiarea = QMdiArea()
        grid.addWidget(self._mdiarea, 2, 1, 1, 2)
        dropShawdowEffect3 = QGraphicsDropShadowEffect(self._mdiarea, color=Qt.GlobalColor.gray, blurRadius=25,
                                                       # Обеспечивает размытие по контору.
                                                       offset=QPoint(5, 5))
        self._mdiarea.setGraphicsEffect(dropShawdowEffect3)
        # Подключаем обработчик для обновления заголовка при активации подокна
        self._mdiarea.subWindowActivated.connect(self._onSubWindowActivated)
        self._mdiarea.tileSubWindows()

    '''
        @brief  Инициализация компонентов правого подокна.
    '''

    def init_grid_subWinRight(self):  # Основной grid для добавления элементов
        def genDockWidget(layout, row, column, rowSpace, colSpace, n, obj):
            qmw = QMainWindow(windowFlags=Qt.WindowType.Widget, objectName='qmw' + str(n))
            if type == 'FG':
                qmw.setMaximumHeight(400)
            qmw.setSizePolicy(QSizePolicy.Policy.Expanding,
                              QSizePolicy.Policy.Expanding)
            gl = QGridLayout()
            dw = QDockWidget(widget=QWidget(layout=gl), objectName='dw' + str(n),
                              features=QDockWidget.DockWidgetFeature.DockWidgetFloatable |
                              QDockWidget.DockWidgetFeature.DockWidgetMovable)
            dw.setSizePolicy(QSizePolicy.Policy.Expanding,
                             QSizePolicy.Policy.Expanding)
            gl.addWidget(obj, 0, 0)
            qmw.addDockWidget(Qt.DockWidgetArea.TopDockWidgetArea, dw)
            layout.addWidget(qmw, row, column, rowSpace, colSpace)

        def genSubWin(subwin_id: str, win_title: str):
            cnv1_name = subwin_id + "_cnv"

            # Подокно
            subwin = QMdiSubWindow(objectName=subwin_id,
                                    windowTitle=win_title, visible=True, layout=QGridLayout())

            # Тело окна
            cnv11_wg = QWidget(subwin, objectName=cnv1_name, layout=QGridLayout(), minimumSize=QSize(150, 150))
            cnv11_wg.layout().addWidget(QLabel("Результат кластеризации: "), 0, 0)

            # "Холсты" с результатами
            fg1 = FigureCanvasQTAgg(Figure(figsize=(5, 5), dpi=60))
            fg2 = FigureCanvasQTAgg(Figure(figsize=(5, 5), dpi=60))
            genDockWidget(cnv11_wg.layout(), 1, 0, 1, 1, 1, fg1)
            genDockWidget(cnv11_wg.layout(), 1, 1, 1, 1, 2, fg2)

            # Кнопки под результатами
            label = QLabel('Ок', styleSheet='QLabel {color: green; }', visible=False)
            spl1 = QSpliter('Параметры', subwin)
            grid = QGridLayout()
            table = QTableWidget(rowCount=4, columnCount=2, objectName='stw',
                                  minimumSize=QSize(250, 50), horizontalHeaderLabels=["Параметр", "Значение"])
            table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            table.setItem(0, 0, QTableWidgetItem('Время работы алгоритма'))
            table.setCellWidget(1, 0, QLabel("Показатель dunn_index",
                                             toolTip='Минимальное расстояние между кластерами'))
            table.setCellWidget(2, 0, QLabel('Показатель dunn_index_mean',
                                             toolTip='Минимальное среднее расстояние между кластерами'))
            table.setCellWidget(3, 0, QLabel('Показатель compute_pairwise_davies_bouldin ', toolTip='...'))
            table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            genDockWidget(grid, 0, 0, 5, 1, 3, table)
            spl1.setContentLayout(grid)
            grid.addWidget(QPushButton('Сохранить снимки', clicked=lambda status: [
                fg1.figure.savefig(subwin_id + '_image2D.png'),
                fg2.figure.savefig(subwin_id + '_image3D.png'),
                label.setVisible(True),
            ]), 0, 1)
            grid.addWidget(QPushButton('Сохранить таблицу', clicked=lambda status: [
                label.setVisible(True),
                self.table_to_csv(table, subwin_id),
            ]), 1, 1)
            grid.addWidget(label, 2, 1, Qt.AlignmentFlag.AlignCenter)
            subwin.layout().addWidget(cnv11_wg, 0)
            subwin.layout().addWidget(spl1, 1, Qt.AlignmentFlag.AlignVertical_Mask |
                                      Qt.AlignmentFlag.AlignBottom)
            subwin.layout().setStretch(0, 12)
            subwin.layout().setStretch(1, 1)
            self._mdiarea.addSubWindow(subwin)

        for strategyId, strategyDescription in StrategiesManager.strategies().items():
            genSubWin("sub_" + strategyId, strategyDescription.name)

        # Создаем отдельное подокно для исходного изображения
        def genImageSubWin():
            subwin_id = "sub_original_image"
            cnv1_name = subwin_id + "_cnv"
            
            # Подокно для исходного изображения
            subwin = QMdiSubWindow(objectName=subwin_id,
                                    windowTitle="Исходное изображение", visible=False, layout=QGridLayout())
            
            # Тело окна
            cnv11_wg = QWidget(subwin, objectName=cnv1_name, layout=QGridLayout(), minimumSize=QSize(150, 150))
            cnv11_wg.layout().addWidget(QLabel("Исходное изображение: "), 0, 0)
            
            # Холст для исходного изображения
            fg_original = FigureCanvasQTAgg(Figure(figsize=(5, 5), dpi=60))
            genDockWidget(cnv11_wg.layout(), 1, 0, 1, 1, 1, fg_original)
            
            subwin.layout().addWidget(cnv11_wg, 0)
            subwin.layout().setStretch(0, 1)
            self._mdiarea.addSubWindow(subwin)
            
            return subwin
        
        self._original_image_subwin = genImageSubWin()
        self._mdiarea.tileSubWindows()

    '''
        @brief  Экспорт данных из таблицы в csv-файл.
    '''

    def table_to_csv(self, table, subwin_name):
        with open(subwin_name + '_DataTable.csv', 'w', newline='', encoding='utf-8') as myfile:
            writer = csv.writer(myfile, dialect='excel',
                                delimiter=";", quoting=csv.QUOTE_ALL)
            for row in range(table.rowCount()):
                rowData = []
                for column in range(table.columnCount()):
                    item = table.item(row, column)
                    if item == None:
                        item = table.cellWidget(row, column)
                    # encode('utf8')
                    rowData.append(((item is not None) and item.text() or ''))
                writer.writerow(rowData)


    '''
        @brief  Инициализация левого подокна.
    '''

    def init_grid_subWinLeft(self):
        self.init_frame(1, True)
        self.init_frame(2, True)
        self.init_frame(3, True)
        self.button_start = QPushButton("Провести кластеризацию",
                                        statusTip="Проведение кластеризации", enabled=False,
                                        clicked=self.clickStartClustering)
        self.widget1.layout().addWidget(self.button_start, 6, 0, 1, 1, Qt.AlignmentFlag.AlignCenter)
        self.widget1.layout().addWidget(self.button_start, 6, 0,
                                        1, 1, Qt.AlignmentFlag.AlignCenter)
        self.widget1.layout().addWidget(QPushButton('Перестроить подокна',
                                                    clicked=lambda status: [
                                                        (self.property('fl')) and [self._mdiarea.cascadeSubWindows(),
                                                                                   [sub.resize(QSize(1440, 920)) for sub
                                                                                    in self._mdiarea.subWindowList()]]
                                                        or self._mdiarea.tileSubWindows(),
                                                        self.fun(not self.property('fl'))]),
                                        6, 1, 1, 1, Qt.AlignmentFlag.AlignCenter)

    '''
        @brief  Переключение флага между способами отображения подокон: `cascadeSubWindows` (True) и `tileSubWindows`(False).
    '''

    def fun(self, status):
        self.setProperty('fl', status)

    '''
        @brief  Обработчик для frame4 переключение между виджетами `widget_image` и `widget_table`.
    '''

    def handler_fr3(self):
        frame3: QFrame = self.widget1.findChild(QFrame, 'frame3')
        frame3.setEnabled(True)
        match self.property('format_file'):
            case 'jpg' | 'png' | 'bmp':
                frame3.findChild(QWidget, 'widget_image').setVisible(True)
                self.button_start.setEnabled(True)
                # frame4.findChild(QWidget, 'widget_table').setVisible(False)
            # [В версии v1.0 загрузка данных из csv не предусмотрена]
            case 'csv' | 'xlsx':
                '''frame4.findChild(QWidget, 'widget_image').setVisible(False)
                frame4.findChild(QWidget, 'widget_table').setVisible(True)'''
                pass
            case _:
                pass

    '''
        @brief  Инициализация кнопок переключения между вводом(изображений) и генерацией данных.
    '''

    def init_groupButton(self, grid):
        self.radio_button_1 = QRadioButton(
            "1. Ввод данных", objectName="radioButton1", checked=True)
        grid.addWidget(self.radio_button_1, 0, 0, 1,
                       1, Qt.AlignmentFlag.AlignLeft)
        self.radio_button_2 = QRadioButton(
            "2. Генерация данных", objectName="radioButton2")
        grid.addWidget(self.radio_button_2, 1, 0, 1,
                       1, Qt.AlignmentFlag.AlignLeft)
        self.button_group = QButtonGroup()
        self.button_group.addButton(self.radio_button_1)
        self.button_group.addButton(self.radio_button_2)
        self.button_group.buttonClicked.connect(self.switch_frame1_frame2)

    '''
        @brief  Инициализация frame(s).
    '''

    def init_frame(self, index_frame, status):
        grid: QGridLayout = self.widget1.findChild(
            QGridLayout, 'gridBase')  # Получение базового грида
        frame = QFrame(self, frameStyle=QFrame.Shape.StyledPanel | QFrame.Shadow.Sunken,
                       objectName="frame" + str(index_frame), visible=status, minimumWidth=self.widget1.width() - 25,
                       layout=QGridLayout(objectName='gridLayout1'), contentsMargins=QMargins(0, 0, 0, 0))
        grid.addWidget(frame, index_frame + 1, 0, 1,
                       1, Qt.AlignmentFlag.AlignLeft)
        qmw = QMainWindow(frame, windowFlags=Qt.WindowType.Widget)
        frame.layout().addWidget(qmw)
        match index_frame:
            case 1:
                frame.setEnabled(False)
                gl1_fr1 = QGridLayout()
                dockWidget = QDockWidget('Генерация данных', objectName='DW' + str(index_frame),
                                         widget=QScrollArea(widget=QWidget(
                                             layout=gl1_fr1), widgetResizable=True),
                                         features=QDockWidget.DockWidgetFeature.DockWidgetFloatable | QDockWidget.DockWidgetFeature.DockWidgetMovable,
                                         dockLocationChanged=lambda status: (
                    status == Qt.DockWidgetArea.NoDockWidgetArea) and (
                    dockWidget.setMinimumWidth(
                        300) or dockWidget.setMinimumHeight(
                        500)) or
                    dockWidget.setMinimumWidth(
                    100) or dockWidget.setMinimumHeight(100)
                )
                # -----------------------------------------------------------------------------------------------------#
                sgl1_fr1 = QGridLayout()
                gl1_fr1.addWidget(QWidget(layout=sgl1_fr1), 3,
                                  0, 1, 1, Qt.AlignmentFlag.AlignCenter)
                alabel_gen = QLabel(
                    "Данные успешно сгенерированны!", objectName='labelClassC', visible=False)
                sgl1_fr1.addWidget(alabel_gen, 4, 0, 1, 2,
                                   Qt.AlignmentFlag.AlignCenter)
                sgl1_fr1.addWidget(QRadioButton("1. Генерация распределений", objectName="srb1_fr1", checked=False,
                                                toggled=lambda state: wg1_fr1.setVisible(True) or [
                                                    wg2_fr1.setVisible(False), alabel_gen.setVisible(False)]),
                                   0, 0, 1, 1, Qt.AlignmentFlag.AlignLeft)
                sgl1_fr1.addWidget(QRadioButton("2. Генерация изображений", objectName="srb2_fr1",
                                                toggled=lambda state: wg1_fr1.setVisible(False) or [
                                                    wg2_fr1.setVisible(True), alabel_gen.setVisible(False)]),
                                   1, 0, 1, 1, Qt.AlignmentFlag.AlignLeft)
                # -----------------------------------------------------------------------------------------------------#
                wg1_fr1 = QWidget(objectName='wg1_fr1',
                                  visible=False, layout=QGridLayout())
                sgl1_fr1.addWidget(wg1_fr1, 2, 0, 2, 1,
                                   Qt.AlignmentFlag.AlignCenter)
                wg1_fr1.layout().addWidget(QLabel("Введите количество точек для генерации: "),
                                           0, 0, 1, 2, Qt.AlignmentFlag.AlignLeft)
                wg1_fr1.layout().addWidget(QLineEdit(objectName='le1_fr1', validator=QIntValidator(bottom=0)),
                                           1, 0, 1, 1, Qt.AlignmentFlag.AlignCenter)

                def FIG(layout, row, column, rowSpan, colSpan):
                    cnv_fr = FigureCanvasQTAgg(Figure(figsize=(5, 5), dpi=60))
                    cnv = QWidget(layout=QGridLayout(),
                                  fixedSize=QSize(250, 250))
                    cnv.layout().addWidget(cnv_fr)
                    layout.addWidget(cnv, row, column, rowSpan,
                                     colSpan, Qt.AlignmentFlag.AlignCenter)
                    return cnv_fr
                cnv1_fr1 = FIG(sgl1_fr1, 5, 0, 1, 4)
                cnv2_fr1 = FIG(sgl1_fr1, 6, 0, 1, 4)
                switch = ['le1_fr1', 'le2_fr1', 'le3_fr1']
                wg1_fr1.layout().addWidget(QPushButton("Сгенерировать набор данных", objectName='pb6_fr1',
                                                       visible=False, clicked=lambda status:
                                                       [le1 := wg1_fr1.findChild(QLineEdit, switch[0]), le2 := wg1_fr1.findChild(QLineEdit, switch[1]),
                                                        self.handler_pb6_fr1(int((0, le1.text())[le1.text() != '']),
                                                                             int((0, le2.text())[
                                                                                 le2.text() != '']), tw1_fr1, alabel_gen, cnv1_fr1,
                                                                             cnv2_fr1,
                                                                             grid.parentWidget().findChild(QFrame, 'frame2').findChild(QRadioButton,
                                                                                                                                       'rb1_fr2'),
                                                                             grid.parentWidget().findChild(QFrame, 'frame3'))]),
                                           12, 0, 1, 2, Qt.AlignmentFlag.AlignCenter)
                agrid_add = QGridLayout()
                wg_add = QWidget(wg1_fr1, objectName='wg_add',
                                 visible=True, layout=agrid_add)
                wg1_fr1.layout().addWidget(wg_add, 11, 0, 1, 2, Qt.AlignmentFlag.AlignCenter)
                agrid_add.addWidget(
                    QLabel("Начало", objectName='lb_add1'), 0, 0, 1, 1)
                agrid_add.addWidget(
                    QLabel("Шаг", objectName='lb_add2'), 0, 1, 1, 1)
                agrid_add.addWidget(
                    QLabel("Конец", objectName='lb_add3'), 0, 2, 1, 1)
                agrid_add.addWidget(
                    QLabel("Тип распределения фитчей", objectName='lb_add4'), 0, 3, 1, 1)
                agrid_add.addWidget(
                    QLineEdit(objectName='le_add1'), 1, 0, 1, 1)
                agrid_add.addWidget(
                    QLineEdit(objectName='le_add2'), 1, 1, 1, 1)
                agrid_add.addWidget(
                    QLineEdit(objectName='le_add3'), 1, 2, 1, 1)
                alb3_fr1 = QLabel("Укажите seed: ", enabled=False)
                agrid_add.addWidget(QCheckBox(clicked=lambda status: [
                    alb3_fr1.setEnabled(status), le3_ptd.clear(), le3_ptd.setEnabled(status)]),
                    2, 0, 1, 1, Qt.AlignmentFlag.AlignLeft)
                agrid_add.addWidget(alb3_fr1, 2, 1, 1, 2,
                                    Qt.AlignmentFlag.AlignLeft)
                le3_ptd = QLineEdit(
                    objectName='le3_ptd', enabled=False, validator=QIntValidator(bottom=0))
                agrid_add.addWidget(le3_ptd, 2, 3, 1, 1,
                                    Qt.AlignmentFlag.AlignCenter)
                agrid_add.addWidget(QPushButton("Далее", objectName='pb5_fr1', visible=True,
                                                clicked=lambda state: agrid_add.parentWidget().findChild(QWidget, 'wg_ptd').setVisible(True) or
                                                self.handler_pb5_fr1(acb_add1.currentText(), [
                                                    wg_ptd.findChild(QLabel, 'lb1_ptd'), wg_ptd.findChild(QLabel, 'lb2_ptd')], [
                                                    wg_ptd.findChild(QLineEdit, 'le1_ptd'), wg_ptd.findChild(QLineEdit, 'le2_ptd')])),
                                    3, 0, 1, 4, Qt.AlignmentFlag.AlignCenter)
                acb_add1 = QComboBox(objectName='cb_add1')
                acb_add1.addItems(LIST_TYPE_DISTRIBUTION)
                agrid_add.addWidget(acb_add1, 1, 3, 1, 1)
                agrid_ptd = QGridLayout()
                wg_ptd = QWidget(wg1_fr1, objectName='wg_ptd', visible=False,
                                 layout=agrid_ptd)  # ptd - param_type_distribution
                agrid_add.addWidget(wg_ptd, 4, 0, 1, 4,
                                    Qt.AlignmentFlag.AlignCenter)
                agrid_ptd.addWidget(
                    QLabel("n", objectName='lb1_ptd', toolTip="Количество испытаний"), 0, 0, 1, 1)
                agrid_ptd.addWidget(QLineEdit(objectName='le1_ptd', validator=QDoubleValidator(
                    bottom=0.0)), 0, 1, 1, 1)  # param1
                agrid_ptd.addWidget(
                    QLabel("p", objectName='lb2_ptd', toolTip="Параметр распределения"), 1, 0, 1, 1)
                agrid_ptd.addWidget(QLineEdit(objectName='le2_ptd', validator=QDoubleValidator(
                    bottom=0.0, top=1.0)), 1, 1, 1, 1)  # param2
                agrid_ptd.addWidget(QPushButton("Добавить запись", objectName='pb7_fr1', clicked=lambda state:
                                                [le2_fr1_text := wg1_fr1.findChild(QLineEdit, 'le2_fr1').text(),
                                                 tw1_fr1.setRowCount(
                                                     int((0, le2_fr1_text)[le2_fr1_text != ''])),
                                                    le_add1_text := wg_add.findChild(QLineEdit, 'le_add1').text(),
                                                    le_add2_text := wg_add.findChild(QLineEdit, 'le_add2').text(),
                                                    le_add3_text := wg_add.findChild(QLineEdit, 'le_add3').text(),
                                                    le3_ptd_text := wg_add.findChild(QLineEdit, 'le3_ptd').text(),
                                                    self.handler_tw1_fr1(
                                                    int((0, le_add1_text)[le_add1_text != '']), int(
                                                        (0, le_add2_text)[le_add2_text != '']),
                                                    int((0, le_add3_text)[le_add3_text != '']
                                                        ), acb_add1.currentText(), tw1_fr1,
                                                    wg1_fr1.findChild(
                                                        QPushButton, 'pb6_fr1'),
                                                    [wg_add.findChild(QLabel, 'lb1_ptd'),
                                                     wg_add.findChild(QLabel, 'lb2_ptd')],
                                                    [wg_add.findChild(QLineEdit, 'le1_ptd'),
                                                     wg_add.findChild(QLineEdit, 'le2_ptd')],
                                                    grid.parentWidget().findChild(QFrame, 'frame3'),
                                                    int((-1, le3_ptd_text)[le3_ptd_text != '']))]),
                                    3, 0, 1, 4, Qt.AlignmentFlag.AlignCenter)
                tw1_fr1 = QTableWidget(visible=True, objectName='tw1_fr1', columnCount=2, minimumSize=QSize(295, 250),
                                       horizontalHeaderLabels=["Тип распределения", "Параметры распределения"])
                tw1_fr1.horizontalHeader().setSectionResizeMode(
                    QHeaderView.ResizeMode.ResizeToContents)
                wg1_fr1.layout().addWidget(tw1_fr1, 10, 0, 1, 2, Qt.AlignmentFlag.AlignLeft)
                wg1_fr1.layout().addWidget(
                    QLabel("Укажите размерность пространства фитч: ",
                           objectName='lb2_fr1', visible=True),
                    2, 0, 1, 2, Qt.AlignmentFlag.AlignLeft)
                wg1_fr1.layout().addWidget(
                    QLineEdit(visible=True, objectName='le2_fr1',
                              validator=QIntValidator(bottom=0)),
                    3, 0, 1, 1, Qt.AlignmentFlag.AlignCenter)
                # -----------------------------------------------------------------------------------------------------#
                wg2_fr1 = QWidget(objectName='wg2_fr1',
                                  visible=False, layout=QGridLayout())
                sgl1_fr1.addWidget(wg2_fr1, 3, 0, 1, 1,
                                   Qt.AlignmentFlag.AlignCenter)
                tw2_fr1 = QTableWidget(visible=True, objectName='tw2_fr1', columnCount=14, minimumSize=QSize(290, 250),
                                       horizontalHeaderLabels=["method", "n_samples", "n_features", "centers",
                                                               "cluster_std", "center_box",
                                                               "random_state(seed)", "factor", "noise", "norm", "y",
                                                               "z", "shuffle", "return_centers"])
                tw2_fr1.horizontalHeader().setSectionResizeMode(
                    QHeaderView.ResizeMode.Interactive)
                tw2_fr1.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
                wg2_fr1.layout().addWidget(tw2_fr1, 0, 0, 1, 3, Qt.AlignmentFlag.AlignCenter)
                gl = QGridLayout()
                wg2_fr1.layout().addWidget(QWidget(layout=gl), 1,
                                           1, 1, 1, Qt.AlignmentFlag.AlignLeft)
                FLAG_not_enabled = ~Qt.ItemFlag.ItemIsEnabled,
                FLAG_enabled = Qt.ItemFlag.ItemIsEnabled
                ALL = [
                    (str(DEFAULT_VALUE[0]), FLAG_enabled), (str(
                        '-'), FLAG_not_enabled),
                    (str('-'), FLAG_not_enabled), (str('-'), FLAG_not_enabled),
                    (str('-'),
                     FLAG_not_enabled), (str(DEFAULT_VALUE[5]), FLAG_not_enabled),
                    (str('-'),
                     FLAG_not_enabled), (str(DEFAULT_VALUE[7]), FLAG_enabled),
                    (str(DEFAULT_VALUE[8]), FLAG_enabled), (str(
                        DEFAULT_VALUE[9]), FLAG_enabled),
                    (str(DEFAULT_VALUE[10]), FLAG_enabled)
                ]
                gl.addWidget(QPushButton("Добавить запись", clicked=lambda status: [
                    tw2_fr1.setRowCount(tw2_fr1.rowCount() + 1),
                    cb := QComboBox(),
                    cb.setProperty('rowtable', tw2_fr1.rowCount() - 1),
                    cb.currentTextChanged.connect(lambda status: [
                        row := cb.property('rowtable'),
                        inr := lambda item, val: (FLAG_enabled == val) and
                                                 (not item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEnabled)) or
                                                 (item.setFlags(item.flags() &
                                                  ~Qt.ItemFlag.ItemIsEnabled)),
                        [[tw2_fr1.item(row, index + 1).setText(val[0]), inr(tw2_fr1.item(row, index + 1), val[1])] for
                         index, val in enumerate(ALL)],
                        tw2_fr1.cellWidget(row, 12).setEnabled(
                            DEFAULT_VALUE[11]),
                        tw2_fr1.cellWidget(row, 13).setEnabled(
                            DEFAULT_VALUE[12]),
                        (status == 'make_blobs') and ([
                            tw2_fr1.item(row, 2).setText(
                                str(DEFAULT_VALUE[1])),
                            inr(tw2_fr1.item(row, 2), FLAG_enabled),
                            tw2_fr1.item(row, 3).setText(
                                str(DEFAULT_VALUE[2])),
                            inr(tw2_fr1.item(row, 3), FLAG_enabled),
                            tw2_fr1.item(row, 4).setText(
                                str(DEFAULT_VALUE[3])),
                            inr(tw2_fr1.item(row, 4), FLAG_enabled),
                            tw2_fr1.item(row, 5).setText(
                                str(DEFAULT_VALUE[4])),
                            inr(tw2_fr1.item(row, 5), FLAG_enabled),
                            tw2_fr1.item(row, 8).setText(
                                '-'), inr(tw2_fr1.item(row, 8), FLAG_not_enabled),
                            tw2_fr1.cellWidget(row, 13).setEnabled(True),
                        ]) or (status == 'make_dna') and ([
                            tw2_fr1.item(row, 5).setText(
                                str(DEFAULT_VALUE[4])),
                            tw2_fr1.item(row, 2).setText('3'),  # n_features
                            tw2_fr1.item(row, 6).setText(
                                '-'), inr(tw2_fr1.item(row, 6), FLAG_not_enabled),
                            tw2_fr1.item(row, 8).setText(
                                '-'), inr(tw2_fr1.item(row, 8), FLAG_not_enabled),
                            tw2_fr1.item(row, 9).setText(
                                '-'), inr(tw2_fr1.item(row, 9), FLAG_not_enabled),
                            tw2_fr1.item(row, 10).setText(
                                '-'), inr(tw2_fr1.item(row, 10), FLAG_not_enabled),
                            tw2_fr1.item(row, 11).setText(
                                '-'), inr(tw2_fr1.item(row, 11), FLAG_not_enabled),
                            tw2_fr1.cellWidget(row, 12).setEnabled(False),
                        ]) or (status == 'make_circle') and ([
                            tw2_fr1.item(row, 7).setText(
                                str(DEFAULT_VALUE[6])),
                        ]) or (status == 'make_spheres') and ([
                            tw2_fr1.item(row, 7).setText(
                                str(DEFAULT_VALUE[6])),
                            tw2_fr1.item(row, 2).setText('3'),  # n_features
                            tw2_fr1.item(row, 9).setText(
                                '-'), inr(tw2_fr1.item(row, 9), FLAG_not_enabled),
                            tw2_fr1.item(row, 10).setText(
                                '-'), inr(tw2_fr1.item(row, 10), FLAG_not_enabled),
                            tw2_fr1.item(row, 11).setText(
                                '-'), inr(tw2_fr1.item(row, 11), FLAG_not_enabled)
                        ])
                    ]),
                    tw2_fr1.setCellWidget(tw2_fr1.rowCount() - 1, 0, cb),
                    [[twi := QTableWidgetItem(), twi.setToolTip(switch_tootip_tw2_fr1[i - 1]),
                      tw2_fr1.setItem(tw2_fr1.rowCount() - 1, i, twi)] for i in range(1, 12)],
                    tw2_fr1.setCellWidget(
                        tw2_fr1.rowCount() - 1, 12, QCheckBox(toolTip=switch_tootip_tw2_fr1[11])),
                    tw2_fr1.setCellWidget(
                        tw2_fr1.rowCount() - 1, 13, QCheckBox(toolTip=switch_tootip_tw2_fr1[12])),
                    cb.addItems(['make_blobs', 'make_circles',
                                'make_moons', 'make_dna', 'make_spheres']),
                    pb4_fr1.setVisible(True),
                    pb3_fr1.setVisible(True)
                ]), 1, 0, 1, 1, Qt.AlignmentFlag.AlignLeft)

                pb4_fr1 = QPushButton("Удалить запись", objectName='pb4_fr1', visible=False,
                                      clicked=lambda state: (tw2_fr1.rowCount() > 0 and tw2_fr1.currentRow() > -1) and
                                      [tw2_fr1.removeRow(tw2_fr1.currentRow()),
                                       (tw2_fr1.rowCount() == 0) and [pb4_fr1.setVisible(False),
                                                                      pb3_fr1.setVisible(False)]])
                gl.addWidget(pb4_fr1, 1, 1, 1, 1, Qt.AlignmentFlag.AlignRight)

                pb3_fr1 = QPushButton("Сгенерировать набор данных", objectName='pb3_fr1', visible=False,
                                      clicked=lambda state: self.handler_tw2_fr1(tw2_fr1, cnv1_fr1, cnv2_fr1,
                                                                                 grid.parentWidget().findChild(QFrame,
                                                                                                               'frame2').findChild(
                                                                                     QRadioButton, 'rb1_fr2'),
                                                                                 alabel_gen,
                                                                                 grid.parentWidget().findChild(QFrame,
                                                                                                               'frame3')))
                gl.addWidget(pb3_fr1, 18, 0, 1, 2,
                             Qt.AlignmentFlag.AlignCenter)
                # -----------------------------------------------------------------------------------------------------#
                dockWidget.widget().widget().layout().addItem(
                    QSpacerItem(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding))
            case 2:
                frame.setFixedHeight(155)
                gl1_fr2 = QGridLayout()
                dockWidget = QDockWidget('Загрузка данных', objectName='DW' + str(index_frame),
                                         features=QDockWidget.DockWidgetFeature.DockWidgetFloatable |
                                         QDockWidget.DockWidgetFeature.DockWidgetMovable,
                                         widget=QScrollArea(widgetResizable=True, widget=QWidget(layout=gl1_fr2)))
                gl1_fr2.addWidget(QRadioButton("1. Сгенерировать и кластеризовать данные",
                                               objectName='rb1_fr2', checked=False, toggled=lambda state: [
                                                   gl11_fr2.parentWidget().setVisible(False),
                                                   grid.parentWidget().findChild(QWidget, 'widget_image').setVisible(False),
                                                   grid.parentWidget().findChild(QFrame, 'frame1').setEnabled(True),
                                                   # grid.itemAtPosition(2 + 1, 0).widget().setEnabled(True)
                                               ]), 0, 0, 1, 1, Qt.AlignmentFlag.AlignLeft)
                gl1_fr2.addWidget(QRadioButton("2. Загрузить данные", objectName='rb2_fr2', checked=True,
                                               toggled=lambda state: gl11_fr2.parentWidget().setVisible(True)),
                                  1, 0, 1, 1, Qt.AlignmentFlag.AlignLeft)
                gl11_fr2 = QGridLayout()
                gl1_fr2.addWidget(QWidget(layout=gl11_fr2, objectName='wg1_fr2'),
                                  2, 0, 1, 1, Qt.AlignmentFlag.AlignLeft)
                gl11_fr2.addWidget(QLabel("Набор данных: ", objectName='lb1_fr2'),
                                   0, 0, 1, 1, Qt.AlignmentFlag.AlignLeft)
                gl11_fr2.addWidget(QLineEdit(dockWidget.widget().widget(), objectName='le1_fr2'),
                                   0, 1, 1, 1, Qt.AlignmentFlag.AlignCenter)
                gl11_fr2.addWidget(
                    QPushButton("Выбрать", objectName='pb1_fr2',
                                statusTip="Выбор", clicked=self.clickSelectData),
                    0, 2, 1, 1, Qt.AlignmentFlag.AlignCenter)
            case 3: # Создание таблицы настроек кластеризации
                frame.setEnabled(False)
                grid_frame4 = QGridLayout()
                dockWidget = QDockWidget('Кластеризация данных', frame, objectName='DW' + str(index_frame),
                                         baseSize=QSize(100, 300),
                                         features=QDockWidget.DockWidgetFeature.DockWidgetFloatable |
                                         QDockWidget.DockWidgetFeature.DockWidgetMovable,
                                         widget=QScrollArea(widgetResizable=True, widget=QWidget(layout=grid_frame4)))
                dockWidget.dockLocationChanged.connect(lambda status: (status == Qt.DockWidgetArea.NoDockWidgetArea)
                                                       and (dockWidget.setMinimumWidth(
                                                           200) or dockWidget.setMinimumHeight(500)) or
                                                       dockWidget.setMinimumWidth(
                    100) or dockWidget.setMinimumHeight(100))
                # -----------------------------------------------------------------------------------------------------#
                gl1_fr3 = QGridLayout()
                grid_frame4.addWidget(QWidget(layout=gl1_fr3, objectName='wg1_fr3'),
                                      0, 0, 1, 2, Qt.AlignmentFlag.AlignLeft)
                gl1_fr3.addWidget(QLabel("Выберите алгоритмы кластеризации: ", objectName='lb1_fr3'),
                                  0, 0, 1, 2, Qt.AlignmentFlag.AlignLeft)
                tw3_fr3 = self.__create_algorithm_parameters_table()
                gl1_fr3.addWidget(tw3_fr3, 1, 0, 1, 2,
                                  Qt.AlignmentFlag.AlignCenter)
                # -----------------------------------------------------------------------------------------------------#
                # Виджет установки параметров кластеризации изображения
                asubgrid2 = QGridLayout()
                grid_frame4.addWidget(QWidget(visible=False, objectName='widget_image', layout=asubgrid2), 1, 0, 1, 2,
                                      Qt.AlignmentFlag.AlignLeft)
                # По этому имени потом находится объект и делается видимым в функции handler_frame.
                asubgrid2.addWidget(QLabel("Выберите тип конвертации изображения: ", objectName='alb2_fr3'), 1, 0,
                                    1, 1, Qt.AlignmentFlag.AlignLeft)
                acb1 = QComboBox(objectName='acb1_fr3')
                acb1.addItems(['None(used rashape)', 'HSV', 'HLS', 'YUV'])
                asubgrid2.addWidget(
                    acb1, 1, 1, 1, 1, Qt.AlignmentFlag.AlignCenter)
                # -----------------------------------------------------------------------------------------------------#
                spacer = QSpacerItem(
                    0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
                grid_frame4.addItem(spacer)
                # -----------------------------------------------------------------------------------------------------#
        qmw.addDockWidget(Qt.DockWidgetArea.TopDockWidgetArea, dockWidget)

    """
        @brief  Настраивает таблицу выбора и настройки алгоритмов кластеризации
    """

    def __create_algorithm_parameters_table(self) -> QTableWidget:
        # Создаём таблицу
        tw3_fr3 = QTableWidget(visible=True, objectName='tw3_fr3', columnCount=3, rowCount=StrategiesManager.strategiesCount(),
                               minimumSize=QSize(300, 350),
                               horizontalHeaderLabels=["", "Название алгоритма", "Параметры"])
        tw3_fr3.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        # tw3_fr3.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        tw3_fr3.verticalHeader().setVisible(False)

        # Создаём окно опций
        self.__strategyOptionsDialog = StrategyOptionsDialog(parent=self)

        # Наполняем таблицу
        idx = 0
        for strategyId, strategyDescription in StrategiesManager.strategies().items():
            stratConfig = StrategiesManager.getStrategyRunConfigById(strategyId)
            if stratConfig is None:
                continue

            self.__strategiesConfigs[strategyId] = stratConfig

            # CheckBox для включения кластеризации
            checkBox = QCheckBox()
            checkBox.setProperty("__stratId", strategyId)
            tw3_fr3.setCellWidget(idx, 0, checkBox)

            # Человеко-читаемое название метода
            nameItem = QTableWidgetItem(strategyDescription.name)
            nameItem.setToolTip(strategyDescription.description)
            nameItem.setFlags(Qt.ItemFlag.NoItemFlags)
            tw3_fr3.setItem(idx, 1, nameItem)

            # Кнопка настроек
            optionsButton = QPushButton("Настройки")

            def openStratOptionsCreator(stratId: str):
                def inner():
                    self.__open_strategy_options_window(stratId)
                return inner

            optionsButton.clicked.connect(openStratOptionsCreator(strategyId))
            tw3_fr3.setCellWidget(idx, 2, optionsButton)
            idx += 1

        self.__algorithm_parameters_table = tw3_fr3

        return tw3_fr3

    def __open_strategy_options_window(self, stratId: str):
        stratConfig = self.__strategiesConfigs[stratId]
        if stratConfig is None:
            return

        self.__strategyOptionsDialog.setRunConfig(stratId, copy.copy(stratConfig))

        self.__strategyOptionsDialog.optionsApplied.connect(lambda options: self.__strategiesConfigs.__setitem__(stratId, options), Qt.ConnectionType.SingleShotConnection)
        self.__strategyOptionsDialog.show()

    '''
        @brief  Проверка возможности преобразования типа к float.
    '''

    @staticmethod
    def is_float(element: Any) -> bool:
        # If you expect None to be passed:
        if element is None:
            return False
        try:
            float(element)
            return True
        except ValueError:
            return False

    '''
        @brief  Обработчик таблицы tw2_fr1 (Задание параметров генерации данных make_* функций).
    '''

    def handler_tw2_fr1(self, table: QTableWidget, cnv1_ax: FigureCanvasQTAgg,
                        cnv2_ax: FigureCanvasQTAgg, rb13: QRadioButton, lb_res: QLabel, wg: QWidget):
        print(table.rowCount())
        cnv1_ax.figure.clear()
        cnv2_ax.figure.clear()
        cnv1_ax.figure.add_subplot(1, 1, 1)
        cnv2_ax.figure.add_subplot(projection="3d")
        Data = [[], [], []]
        for row in range(table.rowCount()):
            param = table.cellWidget(row, 0).currentText()
            n_samples = int((table.item(row, 1).text().isdigit()) and (
                table.item(row, 1).text()) or DEFAULT_VALUE[0])
            n_features = int((table.item(row, 2).text().isdigit()) and (
                table.item(row, 2).text()) or DEFAULT_VALUE[1])
            centers = (table.item(row, 3).text().isdigit()) and int(
                table.item(row, 3).text()) or DEFAULT_VALUE[2]
            cluster_std = (self.is_float(table.item(row, 4).text())) and float(table.item(row, 4).text()) or \
                DEFAULT_VALUE[3]
            center_box = (float(self.is_float(table.item(row, 5).text()) and table.item(row, 5).text().split(',')[0] or
                                DEFAULT_VALUE[4][0]),)
            center_box += (float(self.is_float(table.item(row, 5).text()) and
                                 (len(table.item(row, 5).text().split(',')) > 1) and (
                                 table.item(row, 5).text().split(',')[1]) or DEFAULT_VALUE[4][1]),)
            random_state = (table.item(row, 6).text().isdigit()) and int(
                table.item(row, 7).text()) or DEFAULT_VALUE[5]
            rep1 = table.item(row, 7).text().replace(',', '.')
            factor = self.is_float(rep1) and float(rep1) or DEFAULT_VALUE[6]
            rep2 = table.item(row, 8).text().replace(',', '.')
            noise = (self.is_float(rep2)) and float(rep2) or DEFAULT_VALUE[7]
            rep3 = table.item(row, 9).text().replace(',', '.')
            norm = (self.is_float(rep3)) and float(rep3) or DEFAULT_VALUE[8]
            rep4 = table.item(row, 10).text().replace(',', '.')
            y_step = (self.is_float(rep4)) and float(rep4) or DEFAULT_VALUE[9]
            rep5 = table.item(row, 11).text().replace(',', '.')
            z_step = (self.is_float(rep5)) and float(rep5) or DEFAULT_VALUE[10]
            shuffle = table.cellWidget(row, 12).isChecked()
            return_centers = table.cellWidget(row, 13).isChecked()
            match param:
                case 'make_blobs':
                    data, labels = make_blobs(n_samples=n_samples, n_features=n_features, centers=centers,
                                              cluster_std=cluster_std, center_box=center_box, shuffle=shuffle,
                                              random_state=random_state, return_centers=return_centers)
                case 'make_circles':
                    data, labels = make_circles(n_samples=n_samples, factor=factor, noise=noise,
                                                shuffle=shuffle, random_state=random_state)
                case 'make_moons':
                    data, labels = make_moons(n_samples=n_samples, noise=noise, shuffle=shuffle,
                                              random_state=random_state)
                case 'make_dna':
                    Data, labels = make_dna(
                        n_samples=n_samples, center_box=center_box)
                    data = np.array(Data[0]).transpose()
                    # Data[0] - points, Data[1] - lines;
                case 'make_spheres':
                    Data, labels = make_spheres(n_samples=n_samples, factor=factor, noise=noise,
                                                shuffle=shuffle, random_state=random_state)
                    data = np.array(Data).transpose()
                case _:
                    msg = QErrorMessage
                    msg.showMessage(message="Unknown param requested")
                    return

            data /= norm
            match data.shape[1]:
                case 0:
                    pass
                case 1:
                    data_image1 = [x[0] for x in data]
                    data_image2 = [y_step for _ in data]
                    data_image3 = [z_step for _ in data]
                    colors = get_cluster_colors(labels)
                    cnv1_ax.figure.axes[0].scatter(
                        data_image1, data_image2, c=colors, s=20, alpha=0.7)
                    cnv2_ax.figure.axes[0].scatter(
                        data_image1, data_image2, data_image3, c=colors, s=20, alpha=0.7)
                case 2:
                    data_image1 = [x[0] for x in data]
                    data_image2 = [y[1] for y in data]
                    data_image3 = [z_step for _ in data]
                    colors = get_cluster_colors(labels)
                    cnv1_ax.figure.axes[0].scatter(
                        data_image1, data_image2, c=colors, s=20, alpha=0.7)
                    cnv2_ax.figure.axes[0].scatter(
                        data_image1, data_image2, data_image3, c=colors, s=20, alpha=0.7)
                case 3 | _:
                    data_image1 = [x[0] for x in data]
                    data_image2 = [y[1] for y in data]
                    data_image3 = [z[2] for z in data]
                    colors = get_cluster_colors(labels)
                    cnv1_ax.figure.axes[0].scatter(
                        data_image1, data_image2, c=colors, s=20, alpha=0.7)
                    cnv2_ax.figure.axes[0].scatter(
                        data_image1, data_image2, data_image3, c=colors, s=20, alpha=0.7)
            cnv1_ax.draw()
            cnv2_ax.draw()
            rb13.setChecked(True)
            if data.shape[1] > 3:
                s = len(Data[0])
                Data[0] = data_image1
                Data[1] = data_image2
                Data[2] = data_image3
                for j in range(3, len(data[0])):
                    Data.append([])
                    Data[j] += [0.0 for _ in range(s)]
                    Data[j] += [x[j] for x in data]
            elif param in ['make_blobs', 'make_circles', 'make_moons']:
                Data[0] += data_image1
                Data[1] += data_image2
                Data[2] += data_image3
            else:
                Data[0] = data_image1
                Data[1] = data_image2
                Data[2] = data_image3
        self.setProperty('Data', Data)
        cnv1_ax.figure.savefig('image2D.png')
        cnv2_ax.figure.savefig('image3D.png')
        with open('dataPoints.csv', 'w', newline='', encoding='utf-8') as myfile:
            writer = csv.writer(myfile, dialect='excel', delimiter=";",
                                quoting=csv.QUOTE_ALL)  # quoting=csv.QUOTE_ALL
            writer.writerows(Data)  # writer.writerows(data)
        with open('dataLabels.csv', 'w', newline='', encoding='utf-8') as myfile:
            writer = csv.writer(myfile, dialect='excel', delimiter=";",
                                quoting=csv.QUOTE_ALL)  # quoting=csv.QUOTE_ALL
            writer.writerow(labels)  # writer.writerows(data)
            lb_res.setVisible(True)
            wg.setEnabled(True)
            self.button_start.setEnabled(True)

    '''
        @brief  Обработчик кнопки pb5_fr1 (-).
    '''

    def handler_pb5_fr1(self, current_type_dist, labels, lines) -> None:
        labels[0].setText("loc: ")
        labels[0].setToolTip("Среднее (центр) распределения")
        labels[1].setText("scale: ")
        labels[1].setToolTip("Стандартное отклонение")
        labels[1].setVisible(True)
        lines[1].setVisible(True)
        match current_type_dist:
            case 'Нормальное' | 'Биноминальное':
                labels[0].setVisible(True)
                lines[0].setVisible(True)
                if current_type_dist == 'Биноминальное':
                    labels[0].setText("n: ")
                    labels[0].setToolTip("Количество испытаний")
                    labels[1].setText("p: ")
                    labels[1].setToolTip(
                        "Вероятность успеха при проведении одного испытания")
            case 'Показательное':
                labels[0].setVisible(False)
                lines[0].setVisible(False)
            case _:
                pass

    '''
        @brief  Обработчик таблицы tw1_fr1 (Задание параметров генерации данных по распределениям).
    '''

    def handler_tw1_fr1(self, start, step, end, type_distribution, table: QTableWidget, pb, labels_ptd,
                        lines_ptd, wg: QWidget, seed = -1):
        pos = start - 1
        param1 = labels_ptd[0].text()
        param2 = labels_ptd[1].text() + lines_ptd[1].text()
        match type_distribution:
            case 'Нормальное' | 'Биноминальное':
                param1 += lines_ptd[0].text()
            case 'Показательное':  # Экспоненциальное/Гамма
                param1 += '-'
            case _:
                pass

        if seed < 0:
            seed = 'None'
        if end > 0:
            while pos < end:
                table.setItem(pos, 0, QTableWidgetItem(type_distribution))
                if seed is not None:
                    table.setItem(pos, 1, QTableWidgetItem(
                        param1 + "; " + param2 + "; seed: " + str(seed)))
                else:
                    table.setItem(pos, 1, QTableWidgetItem(
                        param1 + "; " + param2))
                pos += step
            count = 0
        if table.rowCount() > 0:
            for i in range(table.rowCount()):
                if table.item(i, 0) is None:
                    continue
                else:
                    count += 1
            if count == table.rowCount():
                pb.setVisible(True)
        wg.setEnabled(True)
        self.button_start.setEnabled(True)

    '''
        @brief  Обработчик кнопки pb6_fr1 (Генерация набора данных).
    '''

    def handler_pb6_fr1(self, count_point, dim_space, table, label_gen, cnv1_ax: FigureCanvasQTAgg,
                        cnv2_ax: FigureCanvasQTAgg, rb13: QRadioButton, wg: QWidget):
        # LIST_TYPE_DISTRIBUTION
        if count_point == 0 or dim_space == 0 or table is None:
            return
        # TODO; Код для генерациии распределения;
        data_image1 = []
        data_image2 = []
        Data = [[], [], []]
        try:
            for i in range(dim_space):
                val = table.item(i, 1).text().split(';')
                param1 = val[0].split(':')[1]
                param1 = param1.replace(',', '.')
                if param1 == ' -':
                    param1 = 0
                param1 = float(param1)
                param2 = float(val[1].split(':')[1].replace(',', '.'))
                seed = (val[2].split(':')[1] != ' None') and (
                    int(val[2].split(':')[1])) or None
                rand = np.random.RandomState(seed)
                rand.seed(seed)
                switch_case = {
                    'Нормальное': rand.normal(param1, param2, size=(count_point, 1)),
                    'Биноминальное': rand.binomial(param1, param2, size=(count_point, 1)),
                    'Показательное': rand.exponential(param2, size=(count_point, 1)),
                }
                data = switch_case[table.item(i, 0).text()].tolist()
                if i < 1:
                    data_image1 = [x[0] for x in data]
                    data_image2 = [0.0 for _ in data]
                    data_image3 = [0.0 for _ in data]
                    cnv1_ax.figure.clear()
                    cnv1_ax.figure.add_subplot(1, 1, 1)
                    cnv1_ax.figure.axes[0].scatter(
                        data_image1, data_image2, c='r')
                    cnv1_ax.draw()
                elif i == 1:
                    data_image2 = [x[0] for x in data]
                    data_image3 = [0.0 for _ in data]
                    cnv1_ax.figure.clear()
                    cnv1_ax.figure.add_subplot(1, 1, 1)
                    cnv1_ax.figure.axes[0].scatter(
                        data_image1, data_image2, c='r')
                    cnv1_ax.draw()
                elif i == 2:
                    data_image3 = [x[0] for x in data]
                    cnv2_ax.figure.clear()
                    cnv2_ax.figure.add_subplot(projection="3d")
                    cnv2_ax.figure.axes[0].scatter(
                        data_image1, data_image2, data_image3, c='r')
                    cnv2_ax.draw()
            label_gen.setVisible(True)
            rb13.setChecked(True)
            wg.setEnabled(True)
            self.button_start.setEnabled(True)
            if i > 3:
                s = len(Data[0])
                Data[0] += data_image1
                Data[1] += data_image2
                Data[2] += data_image3
                for j in range(3, len(data[0])):
                    Data.append([])
                    Data[j] += [0.0 for _ in range(s)]
                    Data[j] += [x[j] for x in data]
            else:
                Data[0] += data_image1
                Data[1] += data_image2
                Data[2] += data_image3
            if dim_space < 3:
                cnv2_ax.figure.clear()
                cnv2_ax.figure.add_subplot(projection="3d")
                cnv2_ax.figure.axes[0].scatter(
                    data_image1, data_image2, data_image3, c='r')
                cnv2_ax.draw()
            self.setProperty('Data', Data)
            with open('dataPoints.csv', 'w', newline='', encoding='utf-8') as myfile:
                writer = csv.writer(myfile, dialect='excel', delimiter=";",
                                    quoting=csv.QUOTE_ALL)  # quoting=csv.QUOTE_ALL
                writer.writerow(Data)  # writer.writerows(data)
            with open('dataLabels.csv', 'w', newline='', encoding='utf-8') as myfile:
                writer = csv.writer(myfile, dialect='excel', delimiter=";",
                                    quoting=csv.QUOTE_ALL)  # quoting=csv.QUOTE_ALL
                writer.writerow(Data)  # writer.writerows(data)
                label_gen.setVisible(True)
        except:
            self.statusBar().showMessage(
                f'При данных параметрах кластеризация не возможна. Попробуйте уменьшить размерность или количество фитч!')

    '''
        @brief  Кластеризация данных.
    '''

    def clickStartClustering(self):
        rowCount = self.__algorithm_parameters_table.rowCount()

        # Находим нужные виджеты для определения типа кластеризации
        # TODO: Найти где они создаются и добавить как переменную у класса окна, чтобы вот так не
        #       искать
        grid: QGridLayout = self.widget1.findChild(QGridLayout, 'gridBase')

        frame1: QFrame = grid.parentWidget().findChild(
            QFrame, 'frame1')
        srb1_fr1: QRadioButton = frame1.findChild(QRadioButton, 'srb1_fr1')
        srb2_fr1: QRadioButton = frame1.findChild(QRadioButton, 'srb2_fr1')

        frame2: QFrame = grid.parentWidget().findChild(
            QFrame, 'frame2')
        rb1_fr2: QRadioButton = frame2.findChild(QRadioButton, 'rb1_fr2')

        frame3: QFrame = grid.parentWidget().findChild(
            QFrame, 'frame3')

        # Останавливаем предыдущий worker, если он запущен
        if self.__current_worker is not None:
            self.__current_worker.terminate()
            self.__current_worker.wait()
            self.__current_worker = None

        # Формируем очередь методов для обработки
        self.__clustering_queue = []
        for idx in range(rowCount):
            checkBox: QCheckBox = self.__algorithm_parameters_table.cellWidget(idx, 0)
            stratId: str = checkBox.property("__stratId")
            if not checkBox.isChecked():
                self._mdiarea.findChild(
                        QMdiSubWindow, "sub_" + stratId).setVisible(False)
                continue

            self._mdiarea.findChild(
                QMdiSubWindow, "sub_" + stratId).setVisible(True)

            strat = StrategiesManager.createStrategyById(stratId)
            if strat is None:
                qDebug(f"Tried to make strategy {stratId}, but it does not exist")
                continue

            # Сохраняем информацию о методе для обработки
            self.__clustering_queue.append({
                'stratId': stratId,
                'strategy': strat,
                'frame1': frame1,
                'srb1_fr1': srb1_fr1,
                'srb2_fr1': srb2_fr1,
                'frame2': frame2,
                'rb1_fr2': rb1_fr2,
                'frame3': frame3
            })

        # Если очередь пуста, выходим
        if not self.__clustering_queue:
            return

        # Перестраиваем подокна сразу, чтобы они красиво выглядели
        self._mdiarea.tileSubWindows()

        # Запускаем обработку первого метода
        self.statusBar().showMessage('Начало кластеризации...')
        self.button_start.setEnabled(False)  # Блокируем кнопку во время обработки

        # Запускаем обработку первого метода
        self.__processNextClusteringMethod()

    '''
        @brief  Обработка следующего метода кластеризации из очереди.
    '''

    def __processNextClusteringMethod(self):
        if not self.__clustering_queue:
            # Очередь пуста, завершаем обработку
            self.__current_worker = None
            self.button_start.setEnabled(True)
            self.statusBar().showMessage('Кластеризация успешно завершена!')
            self._mdiarea.tileSubWindows()
            return

        # Берем первый метод из очереди
        method_info = self.__clustering_queue.pop(0)
        stratId = method_info['stratId']
        strat = method_info['strategy']
        rb1_fr2 = method_info['rb1_fr2']
        srb1_fr1 = method_info['srb1_fr1']
        srb2_fr1 = method_info['srb2_fr1']
        frame3 = method_info['frame3']

        # Обновляем статус
        strategy_name = StrategiesManager.strategies()[stratId].name
        self.statusBar().showMessage(f'Обработка: {strategy_name}...')

        # Подготавливаем данные для worker'а
        try:
            if rb1_fr2.isChecked():  # Кластеризация точек
                if srb2_fr1.isChecked() or srb1_fr1.isChecked():
                    Data: List[List[float]] | List[float] = self.property('Data')

                    # Создаем worker для кластеризации точек
                    worker = ClusteringWorker(
                        stratId=stratId,
                        strategy=strat,
                        config=self.__strategiesConfigs[stratId],
                        clustering_type='points',
                        data=Data
                    )
                else:
                    # Пропускаем этот метод
                    QTimer.singleShot(10, self.__processNextClusteringMethod)
                    return
            else:  # Кластеризация изображений
                acb1_fr3: QComboBox = frame3.findChild(QComboBox, 'acb1_fr3')
                le1_fr2: QLineEdit = self.widget1.findChild(QLineEdit, 'le1_fr2')
                image_path = le1_fr2.text()

                if not image_path:
                    # Пропускаем этот метод, если путь к изображению не указан
                    QTimer.singleShot(10, self.__processNextClusteringMethod)
                    return

                imgType = acb1_fr3.currentIndex()
                if imgType > 0:
                    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
                else:
                    image = None

                match imgType:
                    case 0:  # None
                        if image is None:
                            try:
                                image = Image.open(image_path)
                                image = np.array(image)
                            except Exception:
                                # Пропускаем этот метод при ошибке загрузки
                                QTimer.singleShot(10, self.__processNextClusteringMethod)
                                return
                        pixels = image.reshape((-1, 3))
                    case 1:  # HSV
                        if image is None:
                            QTimer.singleShot(10, self.__processNextClusteringMethod)
                            return
                        pixels = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
                    case 2:  # HLS
                        if image is None:
                            QTimer.singleShot(10, self.__processNextClusteringMethod)
                            return
                        pixels = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)
                    case 3:  # YUV
                        if image is None:
                            QTimer.singleShot(10, self.__processNextClusteringMethod)
                            return
                        pixels = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
                    case _:
                        # Пропускаем этот метод
                        QTimer.singleShot(10, self.__processNextClusteringMethod)
                        return

                # ОПТИМИЗАЦИЯ: Уменьшаем разрешение изображения для ускорения кластеризации
                # Сохраняем оригинальный размер для восстановления результата
                original_shape = image.shape[:2]
                original_pixels_count = len(pixels)

                # Максимальное количество пикселей для быстрой обработки
                MAX_PIXELS_FOR_CLUSTERING = 50000  # ~224x224 пикселей

                if original_pixels_count > MAX_PIXELS_FOR_CLUSTERING:
                    # Вычисляем коэффициент масштабирования
                    scale_factor = np.sqrt(MAX_PIXELS_FOR_CLUSTERING / original_pixels_count)
                    new_height = int(image.shape[0] * scale_factor)
                    new_width = int(image.shape[1] * scale_factor)

                    # Уменьшаем изображение
                    if imgType > 0:
                        # Для OpenCV изображений
                        resized_image = cv2.resize(image, (new_width, new_height),
                                                  interpolation=cv2.INTER_AREA)
                        # Пересчитываем пиксели для уменьшенного изображения
                        match imgType:
                            case 1:  # HSV
                                pixels = cv2.cvtColor(resized_image, cv2.COLOR_BGR2HSV)
                            case 2:  # HLS
                                pixels = cv2.cvtColor(resized_image, cv2.COLOR_BGR2HLS)
                            case 3:  # YUV
                                pixels = cv2.cvtColor(resized_image, cv2.COLOR_BGR2YUV)
                        image = resized_image  # Обновляем image для отображения
                    else:
                        # Для PIL изображений
                        resized_image = Image.fromarray(image).resize(
                            (new_width, new_height), Image.Resampling.LANCZOS)
                        resized_image = np.array(resized_image)
                        pixels = resized_image.reshape((-1, 3))
                        image = resized_image  # Обновляем image для отображения

                    print(f"⚡ Изображение уменьшено: {original_shape} → {image.shape[:2]} "
                          f"({original_pixels_count} → {len(pixels)} пикселей)")

                # Создаем worker для кластеризации изображений
                worker = ClusteringWorker(
                    stratId=stratId,
                    strategy=strat,
                    config=self.__strategiesConfigs[stratId],
                    clustering_type='image',
                    pixels=pixels,
                    image=image,
                    imgType=imgType
                )

            # Подключаем сигналы worker'а
            worker.finished.connect(self.__onClusteringFinished)
            worker.error.connect(self.__onClusteringError)
            worker.progress.connect(lambda msg: self.statusBar().showMessage(msg))

            # Сохраняем ссылку на worker и запускаем его
            self.__current_worker = worker
            worker.start()

        except Exception as e:
            self.statusBar().showMessage(
                f'Ошибка при подготовке {strategy_name}: {str(e)}')
            # Переходим к следующему методу
            QTimer.singleShot(10, self.__processNextClusteringMethod)

    '''
        @brief  Обработчик завершения кластеризации (сигнал от worker'а).
    '''

    def __onClusteringFinished(self, stratId: str, results: dict):
        try:
            if results['type'] == 'points':
                # Скрываем подокно с исходным изображением для точек
                original_subwin: QMdiSubWindow = self._mdiarea.findChild(
                    QMdiSubWindow, "sub_original_image")
                if original_subwin:
                    original_subwin.setVisible(False)
                
                # Отображаем результаты кластеризации точек
                Data = results['data']
                labels = results['labels']
                elapsed = results['elapsed']

                # Подокно с результатами
                qmv: QMdiSubWindow = self._mdiarea.findChild(QMdiSubWindow, "sub_" + stratId)
                qmv.setVisible(True)

                # Обновляем таблицу
                spl: QSpliter = qmv.layout().itemAt(1).widget()
                qmvv: QMainWindow = spl.layoutContentArea().itemAt(0).widget()
                tw: QTableWidget = qmvv.findChild(QTableWidget, 'stw')
                tw.setItem(0, 1, QTableWidgetItem(str(elapsed)))
                C = converter_to_c(
                    np.array(Data).transpose().tolist(), labels)
                dunn = dunn_index(C)
                tw.setItem(1, 1, QTableWidgetItem(str(dunn)))
                dunnMean = dunn_index_mean(C)
                tw.setItem(2, 1, QTableWidgetItem(str(dunnMean)))

                # Обновляем графики
                subWinBody: QWidget = self._mdiarea.findChild(QWidget, 'sub_' + stratId + '_cnv')
                layout = subWinBody.layout()
                
                # Для точек: находим оба окна и возвращаем их в правильное состояние
                # Ищем окна по их DockWidget
                qmv1 = None
                qmv2 = None
                
                # Проходим по всем элементам layout и ищем окна
                for i in range(layout.count()):
                    item = layout.itemAt(i)
                    if item and item.widget():
                        widget = item.widget()
                        # Проверяем наличие DockWidget для идентификации
                        if widget.findChild(QDockWidget, 'dw1'):
                            qmv1 = widget
                        elif widget.findChild(QDockWidget, 'dw2'):
                            qmv2 = widget
                
                # Если не нашли, пробуем стандартные позиции
                if not qmv1:
                    item = layout.itemAtPosition(1, 0)
                    if item:
                        qmv1 = item.widget()
                if not qmv2:
                    item = layout.itemAtPosition(1, 1)
                    if item:
                        qmv2 = item.widget()
                
                if qmv1 and qmv2:
                    # Удаляем оба окна из layout
                    layout.removeWidget(qmv1)
                    layout.removeWidget(qmv2)
                    
                    # Возвращаем их в правильные позиции (каждое в свою колонку)
                    layout.addWidget(qmv1, 1, 0, 1, 1)
                    layout.addWidget(qmv2, 1, 1, 1, 1)
                    
                    # Убеждаемся, что оба окна видны
                    qmv1.setVisible(True)
                    qmv2.setVisible(True)
                    
                    # Устанавливаем равные пропорции колонок
                    layout.setColumnStretch(0, 1)
                    layout.setColumnStretch(1, 1)
                    
                    # Получаем canvas для отображения графиков
                    cnv11: FigureCanvasQTAgg = qmv1.findChild(QDockWidget, 'dw1') \
                        .widget().layout().itemAtPosition(0, 0).widget()
                    cnv12: FigureCanvasQTAgg = qmv2.findChild(QDockWidget, 'dw2') \
                        .widget().layout().itemAtPosition(0, 0).widget()
                    
                    # Очищаем и отображаем 2D график точек
                    cnv11.figure.clear()
                    ax1 = cnv11.figure.add_subplot(1, 1, 1)
                    colors = get_cluster_colors(labels)
                    ax1.scatter(Data[0], Data[1], c=colors, s=20, alpha=0.7)
                    ax1.set_title(f'{StrategiesManager.strategies()[stratId].name}')
                    cnv11.draw()
                    
                    # Очищаем и отображаем 3D график точек
                    cnv12.figure.clear()
                    ax2 = cnv12.figure.add_subplot(projection="3d")
                    ax2.scatter(Data[0], Data[1], Data[2], c=colors, s=20, alpha=0.7)
                    ax2.set_title(f'{StrategiesManager.strategies()[stratId].name}')
                    cnv12.draw()
                    
                    # Обновляем заголовок главного окна с названием метода
                    strategy_name = StrategiesManager.strategies()[stratId].name
                    self.label.setText(f"{APPLICATION_NAME} - {strategy_name}")

            else:  # image
                # Отображаем результаты кластеризации изображений
                image = results['image']
                clustered_image = results['clustered_image']
                elapsed = results['elapsed']

                # Показываем и обновляем подокно с исходным изображением
                original_subwin: QMdiSubWindow = self._mdiarea.findChild(
                    QMdiSubWindow, "sub_original_image")
                if original_subwin:
                    original_subwin.setVisible(True)
                    original_subwin_body = self._mdiarea.findChild(QWidget, "sub_original_image_cnv")
                    if original_subwin_body:
                        qmv_original = original_subwin_body.layout().itemAtPosition(1, 0).widget()
                        cnv_original: FigureCanvasQTAgg = qmv_original.findChild(QDockWidget, 'dw1') \
                            .widget().layout().itemAtPosition(0, 0).widget()
                        cnv_original.figure.clear()
                        cnv_original.figure.add_subplot(1, 1, 1)
                        cnv_original.figure.axes[0].imshow(image)
                        cnv_original.figure.axes[0].set_title("Исходное изображение")
                        cnv_original.draw()

                # Подокно с результатами
                qmv: QMdiSubWindow = self._mdiarea.findChild(
                    QMdiSubWindow, "sub_" + stratId)
                spl: QSpliter = qmv.layout().itemAt(1).widget()
                qmvv: QMainWindow = spl.layoutContentArea().itemAt(0).widget()
                tw: QTableWidget = qmvv.findChild(QTableWidget, 'stw')
                tw.setItem(0, 1, QTableWidgetItem(str(elapsed)))

                subWinBody = self._mdiarea.findChild(QWidget, "sub_" + stratId + "_cnv")
                
                # Для изображений: результат кластеризации занимает всю площадь
                qmv1 = subWinBody.layout().itemAtPosition(1, 0).widget()
                qmv2 = subWinBody.layout().itemAtPosition(1, 1).widget()
                
                # Скрываем левое окно (исходное изображение)
                qmv1.setVisible(False)
                # Показываем правое окно (результат кластеризации)
                qmv2.setVisible(True)
                
                # Перемещаем правое окно так, чтобы оно занимало обе колонки (всю площадь)
                subWinBody.layout().removeWidget(qmv2)
                subWinBody.layout().addWidget(qmv2, 1, 0, 1, 2)
                
                # Устанавливаем растяжение колонок
                subWinBody.layout().setColumnStretch(0, 1)
                subWinBody.layout().setColumnStretch(1, 0)
                
                # Отображаем результат кластеризации в правом окне (занимает всю площадь)
                cnv12: FigureCanvasQTAgg = qmv2.findChild(QDockWidget, 'dw2') \
                    .widget().layout().itemAtPosition(0, 0).widget()
                cnv12.figure.clear()
                ax = cnv12.figure.add_subplot(1, 1, 1)
                ax.imshow(clustered_image)
                ax.set_title("Результат кластеризации")
                cnv12.draw()
                
                # Перестраиваем все окна вместе (включая подокно с исходным изображением)
                self._mdiarea.tileSubWindows()

            strategy_name = StrategiesManager.strategies()[stratId].name
            self.statusBar().showMessage(f'{strategy_name} завершен!')

        except Exception as e:
            self.statusBar().showMessage(
                f'Ошибка при отображении результатов: {str(e)}')
        finally:
            # Очищаем worker и переходим к следующему методу
            if self.__current_worker is not None:
                self.__current_worker.deleteLater()
                self.__current_worker = None
            QTimer.singleShot(10, self.__processNextClusteringMethod)

    '''
        @brief  Обработчик ошибки кластеризации (сигнал от worker'а).
    '''

    def __onClusteringError(self, stratId: str, error_msg: str):
        strategy_name = StrategiesManager.strategies()[stratId].name
        self.statusBar().showMessage(
            f'Ошибка при обработке {strategy_name}: {error_msg}')

        # Очищаем worker и переходим к следующему методу
        if self.__current_worker is not None:
            self.__current_worker.deleteLater()
            self.__current_worker = None
        QTimer.singleShot(10, self.__processNextClusteringMethod)

    '''
        @brief  Загрузка изображений.
    '''

    def clickSelectData(self):
        str = "Image (*.png *.jpg *jpeg)"  # ;; Excel (*.csv *.xlsx)
        file, filter = QFileDialog.getOpenFileName(
            self, 'Open file', None, str)
        le1_fr2 = self.widget1.findChild(QLineEdit, 'le1_fr2')
        le1_fr2.setText(file)
        arr1 = file.split('/')
        format_file = arr1[-1].split('.')[-1]
        self.setProperty('format_file', format_file)
        self.handler_fr3()

    '''
        @brief  Переключение между frame1 и frame2.
    '''

    def switch_frame1_frame2(self, button_id):
        frame1 = self.widget1.findChild(QFrame, 'frame1')
        frame2 = self.widget1.findChild(QFrame, 'frame2')
        match button_id.objectName():
            case 'radioButton1':
                frame1.setVisible(True)
                frame2.setVisible(False)
            case 'radioButton2':
                frame1.setVisible(False)
                frame2.setVisible(True)
            case _:
                pass

    '''
        @brief  Захват левой кнопкой мыши нижнего правого уголка/рамки окна для последующего изменения его размеров.
    '''

    def mousePressEvent(self, event: QMouseEvent):
        self.setProperty('dragPos', event.globalPosition().toPoint())
        self.cursor1.setShape(Qt.CursorShape.ClosedHandCursor)

    '''
        @brief  Изменение размеров окна в захваченом состоянии нижнего правого уголка/рамки окна.
    '''

    def mouseMoveEvent(self, event: QMouseEvent):
        if self.cursor1.shape() == Qt.CursorShape.ClosedHandCursor:
            self.move(self.pos() + event.globalPosition().toPoint() -
                      self.property('dragPos'))
            self.setProperty('dragPos', event.globalPosition().toPoint())
            event.accept()

    '''
        @brief  Завершение изменения размеров окна(Отпускание левой кнопки мыши при захвате нижнего правого уголка/рамки окна приложения).
    '''

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self.cursor1.setShape(Qt.CursorShape.OpenHandCursor)

    '''
        @brief  Обработчик изменения размера окна для перестройки подокон.
    '''

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Перестраиваем подокна при изменении размера главного окна
        QTimer.singleShot(100, lambda: self._mdiarea.tileSubWindows())
    
    '''
        @brief  Обработчик активации подокна для обновления заголовка главного окна.
    '''
    
    def _onSubWindowActivated(self, subWindow: QMdiSubWindow):
        """
        Обновляет заголовок главного окна при активации подокна
        
        Parameters:
        -----------
        subWindow : QMdiSubWindow
            Активированное подокно
        """
        if subWindow is None:
            # Если подокно закрыто, проверяем есть ли другие открытые подокна
            active_subwindow = self._mdiarea.activeSubWindow()
            if active_subwindow is None:
                # Если нет активных подокон, возвращаем стандартный заголовок
                self.label.setText(APPLICATION_NAME)
            else:
                # Если есть другое активное подокно, обновляем заголовок для него
                window_title = active_subwindow.windowTitle()
                if window_title and window_title != "Исходное изображение":
                    self.label.setText(f"{APPLICATION_NAME} - {window_title}")
                else:
                    self.label.setText(APPLICATION_NAME)
            return
        
        # Получаем название метода из windowTitle подокна
        window_title = subWindow.windowTitle()
        if window_title and window_title != "Исходное изображение":
            # Обновляем заголовок главного окна с названием метода кластеризации
            self.label.setText(f"{APPLICATION_NAME} - {window_title}")
        else:
            # Для исходного изображения или если нет названия - стандартный заголовок
            self.label.setText(APPLICATION_NAME)

    '''
        @brief  Закрытие окна настроек с последующим его удалением.
    '''

    def closedDialog(self):
        del self.dialog
        self.dialog = None