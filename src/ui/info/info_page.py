from __future__ import annotations

from PySide6.QtCore import QFile, QIODevice, QSettings, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QHBoxLayout,
    QPushButton,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QLineEdit,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import QUrl


import resources.icons_resource  # noqa: F401


class InfoPage(QWidget):
    navigateRequested = Signal(str)

    PAGES = (
        ("quickstart", "Быстрый старт", "quickstart.md"),
        ("datasets", "Генерация и загрузка наборов данных", "datasets.md"),
        ("algorithms", "Выбор алгоритма", "algorithms.md"),
        ("clustering", "Кластеризация", "clustering.md"),
        ("results", "Результаты", "results.md"),
        ("logs", "Журнал", "logs.md"),
        ("configurations", "Параметры и конфигурации", "configurations.md"),
        ("troubleshooting", "Устранение неполадок", "troubleshooting.md"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self._history = []
        self._history_index = -1
        self._restoring_history = False
        self._pages = {page_id: (title, filename)
                       for page_id, title, filename in self.PAGES}

        self.search = QLineEdit(self)
        self.search.setPlaceholderText("Поиск в справке...")
        self.search.textChanged.connect(self._filter_pages)
        self.list = QListWidget(self)
        self.list.setObjectName("info_navigation")
        self.list.setWordWrap(True)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.currentItemChanged.connect(self._page_changed)
        self.browser = QTextBrowser(self)
        self.browser.setObjectName("info_browser")
        self.browser.setOpenLinks(False)
        self.browser.anchorClicked.connect(self._link_clicked)
        self.browser.setOpenExternalLinks(False)

        navigation = QWidget(self)
        navigation_layout = QVBoxLayout(navigation)
        navigation_layout.addWidget(QLabel("Содержание", navigation))
        navigation_layout.addWidget(self.search)
        navigation_layout.addWidget(self.list)
        navigation.setMinimumWidth(220)

        self.back_button = QPushButton("Назад", self)
        self.forward_button = QPushButton("Вперёд", self)
        self.back_button.clicked.connect(lambda: self._move_history(-1))
        self.forward_button.clicked.connect(lambda: self._move_history(1))
        article = QWidget(self)
        article_layout = QVBoxLayout(article)
        controls = QHBoxLayout()
        controls.addWidget(self.back_button)
        controls.addWidget(self.forward_button)
        controls.addStretch()
        article_layout.addLayout(controls)
        article_layout.addWidget(self.browser)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(navigation)
        splitter.addWidget(article)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([260, 700])
        state = QSettings("ClustSystem", "Help").value("splitter")
        if state is not None:
            splitter.restoreState(state)
        splitter.splitterMoved.connect(
            lambda *_: QSettings("ClustSystem", "Help").setValue("splitter", splitter.saveState()))

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(splitter)
        self._populate()

    def _populate(self):
        for page_id, (title, _) in self._pages.items():
            item = QListWidgetItem(title, self.list)
            item.setData(Qt.ItemDataRole.UserRole, page_id)
        if self.list.count():
            self.list.setCurrentRow(0)

    def _filter_pages(self, query: str):
        query = query.casefold().strip()
        for row in range(self.list.count()):
            item = self.list.item(row)
            item.setHidden(bool(query) and query not in item.text().casefold())

    def _page_changed(self, current, _previous):
        if current is None:
            return
        page_id = current.data(Qt.ItemDataRole.UserRole)
        if not self._restoring_history:
            self._history = self._history[:self._history_index + 1] + [page_id]
            self._history_index += 1
        self.back_button.setEnabled(self._history_index > 0)
        self.forward_button.setEnabled(self._history_index < len(self._history) - 1)
        _, filename = self._pages[page_id]
        try:
            resource = QFile(f":/docs/{filename}")
            if not resource.open(QIODevice.OpenModeFlag.ReadOnly):
                raise OSError(resource.errorString())
            try:
                markdown = bytes(resource.readAll()).decode("utf-8")
            finally:
                resource.close()
        except OSError as error:
            markdown = f"# Ошибка загрузки\n\nНе удалось открыть страницу справки: `{error}`"
        self.browser.setMarkdown(markdown)
        self.browser.verticalScrollBar().setValue(0)

    def _move_history(self, step):
        index = self._history_index + step
        if 0 <= index < len(self._history):
            self._history_index = index
            self._restoring_history = True
            try:
                self.open_page(self._history[index])
            finally:
                self._restoring_history = False

    def open_page(self, page_id: str):
        for row in range(self.list.count()):
            item = self.list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == page_id:
                self.search.clear()
                self.list.setCurrentItem(item)
                return

    def _link_clicked(self, url: QUrl):
        if url.scheme() == "app":
            self.navigateRequested.emit(f"{url.host()}{url.path()}".strip("/"))
        elif not url.scheme() and url.fragment():
            self.browser.scrollToAnchor(url.fragment())
        elif url.scheme() in {"http", "https"}:
            QDesktopServices.openUrl(url)
