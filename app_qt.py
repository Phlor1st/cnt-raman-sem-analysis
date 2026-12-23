"""Интерфейс ВКР на PySide6: КР-спектры и СЭМ-снимки МУНТ -> сводка по
образцам -> зависимость от режима синтеза.

Запуск из папки diplom:
    .venv/bin/pip install PySide6      # один раз
    .venv/bin/python app_qt.py
Те же вкладки и расчёты, что в app.py (Streamlit), только окно
обычное. Слева - папки с данными, параметры обработки и выбор
образцов; кнопка «Пересчитать» запускает расчёт в фоне. Вкладки:
    Сводка - диаметр (СЭМ), I_D/I_G и др. (КР) и режим по образцам,
        график «метрика от параметра режима»;
    КР-спектры - по образцам и по спектрам, подгонка любого спектра;
    СЭМ-снимки - диаметры по образцам и кадрам, сравнение образцов,
        снимок с найденными сечениями;
    Образцы и режимы - какой файл к какому образцу и параметры режимов.
Интерфейс только вызывает пакет cnt, код алгоритмов не меняется.
"""
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cnt.raman import analyze_spectrum, get_fit_curves, load_spectrum
from cnt.samples import (
    find_raman_files,
    find_sem_files,
    load_regimes,
    load_samples,
    save_regimes,
    save_samples,
)
from cnt.sem import read_sem
from cnt.sem_checks import process_image
from cnt.stats import get_boot_medians, get_mean_sd, summarize_by_sample
from sem_clf.apply import classify_table

ROOT = os.path.dirname(os.path.abspath(__file__))
LASERS = {'532 нм': 532.0, '514.5 нм': 514.5, '488 нм': 488.0,
          '633 нм': 633.0, '785 нм': 785.0, 'не указана': None}
ZERO_SHAPES = {'лоренциан': 'lorentz', 'гаусс': 'gauss',
               'не корректировать': None}
BACKGROUNDS = {'линейный': 'lin', 'квадратичный': 'quad'}
# Метрика КР -> подпись и формат.
METRICS = {
    'ID_IG': ('I_D/I_G (высоты)', '%.2f'),
    'AD_AG': ('A_D/A_G (площади)', '%.2f'),
    'AD3_AG': ('A_D3/A_G (аморфный C)', '%.3f'),
    'I2D_IG': ('I_2D/I_G', '%.2f'),
    'I2D_ID': ('I_2D/I_D', '%.2f'),
    'G_pos': ('G, см⁻¹', '%.1f'),
    'D_pos': ('D, см⁻¹', '%.1f'),
    '2D_pos': ('2D, см⁻¹', '%.1f'),
    'G_fwhm': ('FWHM G, см⁻¹', '%.1f'),
    'D_fwhm': ('FWHM D, см⁻¹', '%.1f'),
    'zero_shift': ('сдвиг нуля, см⁻¹', '%.2f'),
}
REGIME_LABELS = {'sample': 'образец', 'temp_c': 'T, °C',
                 'time_h': 'время, ч', 'c2h2_g_h': 'C2H2, г/ч',
                 'ferrocene_g_h': 'ферроцен, г/ч', 'note': 'примечание'}
PEAK_LABELS = {'Dp': 'D′', 'DDpp': 'D+D″', 'DDp': 'D+D′',
               'Fe2O3': 'гематит 1320', 'aD': 'аморфный D',
               'aG': 'аморфный G'}
SUMMARY_METRICS = ['ID_IG', 'AD_AG', 'AD3_AG', 'I2D_IG']
GREY = '#9aa0a6'
ACCENT = '#1f6feb'
CURVE_COLORS = ['#1f6feb', '#f29900', '#188038', '#a142f4', '#e8710a',
                '#12b5cb', '#e52592']
BASE_COLORS = {'спектр': '#5f6368', 'сумма': '#d93025', 'фон': '#bdc1c6'}
N_BOOT = 2000

# Кэш расчётов на время работы программы (как st.cache_data):
# ключ - путь, время изменения файла и параметры.
SPECTRUM_CACHE = {}
FRAME_CACHE = {}


def get_path(path):
    """Путь относительно папки diplom, если он не абсолютный."""
    if os.path.isabs(path):
        return path
    return os.path.join(ROOT, path)


def format_mean_sd(values, fmt='%.2f'):
    """Строка «среднее ± SD» для таблицы."""
    mean, sd = get_mean_sd(values)
    if np.isnan(mean):
        return '—'
    if np.isnan(sd):
        return fmt % mean
    return fmt % mean + ' ± ' + fmt % sd


def process_spectrum(path, laser, zero, bg, try_d4):
    """Результат подгонки спектра и кривые для графика (с кэшем)."""
    key = (path, os.path.getmtime(path), laser, zero, bg, try_d4)
    if key in SPECTRUM_CACHE:
        return SPECTRUM_CACHE[key]
    x, y = load_spectrum(path)
    result, fits = analyze_spectrum(x, y, laser, try_d4=try_d4, zero=zero,
                                    bg=bg, return_fits=True)
    parts = []
    for curve in get_fit_curves(fits, y):
        order, xs, ys, total, background, peaks, _ = curve
        lines = {'спектр': ys, 'сумма': total, 'фон': background}
        for name, values in peaks.items():
            lines[PEAK_LABELS.get(name, name)] = values + background
        for name, values in lines.items():
            parts.append(pd.DataFrame({'x': xs, 'y': values, 'curve': name,
                                       'order': order}))
    SPECTRUM_CACHE[key] = (result, pd.concat(parts, ignore_index=True))
    return SPECTRUM_CACHE[key]


def process_frame(path, elong_min, use_clf=False):
    """Таблица сечений одного снимка и масштаб (с кэшем).

    use_clf - классификатор sem_clf: кромки толстых трубок заменяются
    сечениями самих толстых трубок, мусор отбраковывается.
    """
    key = (path, os.path.getmtime(path), elong_min, use_clf)
    if key not in FRAME_CACHE:
        img, px, _ = read_sem(path)
        table = process_image(img, px, elong_min=elong_min,
                              classify=classify_table if use_clf else None)
        FRAME_CACHE[key] = (table, px)
    return FRAME_CACHE[key]


def run_raman(folder, rules, laser, zero, bg, try_d4):
    """Все спектры папки: таблица результатов и кривые."""
    rows = []
    curves = {}
    for path, name, sample in find_raman_files(get_path(folder), rules):
        row = {'name': name, 'sample': sample}
        try:
            result, curve = process_spectrum(path, laser, zero, bg, try_d4)
        except (RuntimeError, ValueError) as error:
            row['warnings'] = 'ОШИБКА: ' + str(error)
            rows.append(row)
            continue
        row.update(result)
        rows.append(row)
        curves[name] = curve
    return pd.DataFrame(rows), curves


def list_frames(folder, rules, mag):
    """Снимки папки: файл, кадр, образец, путь."""
    rows = []
    for path, frame, sample in find_sem_files(get_path(folder), rules, mag):
        rows.append({'file': os.path.basename(path), 'frame': frame,
                     'sample': sample, 'path': path})
    return pd.DataFrame(rows, columns=['file', 'frame', 'sample', 'path'])


def run_sem(frames, elong_min, use_clf=False, report=None, errors=None,
            stopped=None):
    """Сечения со всех кадров с известным образцом.

    errors - словарь, куда пишутся необработанные снимки (путь: ошибка);
    stopped - функция, True - прервать расчёт (окно закрывают).
    """
    parts = []
    for i, row in enumerate(frames.to_dict('records')):
        if report is not None:
            report('СЭМ: кадр %d из %d (%s)' % (i + 1, len(frames),
                                                row['file']))
        if stopped is not None and stopped():
            break
        try:
            table, px = process_frame(row['path'], float(elong_min), use_clf)
        except Exception as error:   # один битый снимок - не весь расчёт
            if errors is not None:
                errors[row['path']] = str(error)
            continue
        table = table.copy()
        table['frame'] = row['frame']
        table['sample'] = row['sample']
        table['nm_per_px'] = px
        table['path'] = row['path']
        parts.append(table)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def build_summary(raman, sections, regimes):
    """Одна строка на образец: режим, диаметр и метрики КР."""
    table = regimes.copy()
    table['sample'] = table['sample'].astype(str)
    present = set(raman.get('sample', [])) | set(sections.get('sample', []))
    table = table[table['sample'].isin(present)]
    if len(sections):
        by_sample = summarize_by_sample(sections[sections.keep])
        by_sample = by_sample.rename(columns={
            'median': 'd_median', 'q25': 'd_q25', 'q75': 'd_q75',
            'frames': 'sem_frames', 'n': 'sem_sections'})
        table = table.merge(by_sample, on='sample', how='outer')
    metrics = []
    for metric in SUMMARY_METRICS:
        if metric in raman:
            metrics.append(metric)
    if metrics:
        stats = raman.groupby('sample')[metrics].agg(['mean', 'std'])
        stats.columns = [name + '_' + func for name, func in stats.columns]
        stats['raman_points'] = raman.groupby('sample')[metrics[0]].count()
        table = table.merge(stats.reset_index(), on='sample', how='outer')
    return table.sort_values('sample').reset_index(drop=True), metrics


def get_column_label(column):
    """Подпись столбца сводной таблицы."""
    if column in REGIME_LABELS:
        return REGIME_LABELS[column]
    if column.endswith('_mean') or column.endswith('_std'):
        metric, func = column.rsplit('_', 1)
        if metric in METRICS:
            return METRICS[metric][0] + (' ср.' if func == 'mean' else ' SD')
    labels = {'d_median': 'D медиана, нм', 'd_q25': 'D q25',
              'd_q75': 'D q75', 'sem_frames': 'СЭМ кадров',
              'sem_sections': 'СЭМ сечений', 'raman_points': 'КР точек'}
    return labels.get(column, column)


def fill_table(widget, table, labels=None, formats=None):
    """Показывает DataFrame в QTableWidget (только для чтения)."""
    labels = labels or {}
    formats = formats or {}
    widget.clear()
    widget.setRowCount(len(table))
    widget.setColumnCount(len(table.columns))
    widget.setHorizontalHeaderLabels([labels.get(c, str(c))
                                      for c in table.columns])
    for i, row in enumerate(table.itertuples(index=False)):
        for j, value in enumerate(row):
            column = table.columns[j]
            if isinstance(value, float) and np.isnan(value):
                text = ''
            elif isinstance(value, float):
                text = formats.get(column, '%.3g') % value
            else:
                text = str(value)
            item = QTableWidgetItem(text)
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            widget.setItem(i, j, item)
    widget.resizeColumnsToContents()


def table_to_frame(widget, columns):
    """Читает редактируемую таблицу обратно в DataFrame."""
    rows = []
    for i in range(widget.rowCount()):
        row = {}
        for j, column in enumerate(columns):
            item = widget.item(i, j)
            text = item.text().strip() if item is not None else ''
            row[column] = text if text else np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=columns).dropna(how='all')


def make_editable(columns, labels, table):
    """Редактируемая таблица Qt с данными DataFrame."""
    widget = QTableWidget(len(table), len(columns))
    widget.setHorizontalHeaderLabels([labels.get(c, c) for c in columns])
    for i, row in enumerate(table.to_dict('records')):
        for j, column in enumerate(columns):
            value = row.get(column, '')
            if isinstance(value, float) and np.isnan(value):
                value = ''
            elif isinstance(value, float) and value.is_integer():
                value = int(value)
            widget.setItem(i, j, QTableWidgetItem(str(value)))
    widget.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    return widget


def save_csv(parent, table, name):
    """Диалог «Сохранить как» и запись CSV (utf-8-sig, как в app.py)."""
    path, _ = QFileDialog.getSaveFileName(parent, 'Сохранить CSV', name,
                                          'CSV (*.csv)')
    if path:
        table.to_csv(path, index=False, encoding='utf-8-sig')


class Plot(QWidget):
    """Холст matplotlib с панелью инструментов (масштаб, сохранение)."""

    def __init__(self, width=6, height=3.5):
        super().__init__()
        self.figure = Figure(figsize=(width, height), dpi=100,
                             tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.canvas)

    def new_axes(self):
        self.figure.clear()
        return self.figure.add_subplot(111)

    def draw(self):
        self.canvas.draw_idle()


class Worker(QThread):
    """Расчёт КР и СЭМ в фоне, чтобы окно не зависало."""

    progress = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, settings, rules):
        super().__init__()
        self.settings = settings
        self.rules = rules

    def run(self):
        settings = self.settings
        try:
            frames = list_frames(settings['sem_folder'], self.rules,
                                 settings['mag'])
            self.progress.emit('Считаю КР…')
            raman, curves = run_raman(settings['raman_folder'], self.rules,
                                      settings['laser'], settings['zero'],
                                      settings['bg'], settings['try_d4'])
            known = frames.dropna(subset=['sample'])
            errors = {}
            sections = run_sem(known, settings['elong'], settings['clf'],
                               self.progress.emit, errors,
                               self.isInterruptionRequested)
        except Exception as error:   # показать ошибку в окне, а не упасть
            self.failed.emit(str(error))
            return
        self.done.emit({'frames': frames, 'raman': raman, 'curves': curves,
                        'sections': sections, 'errors': errors})


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('ВКР: КР и СЭМ МУНТ')
        self.resize(1400, 900)
        self.rules = load_samples()
        self.regimes = load_regimes()
        self.results = None
        self.worker = None
        self.pending = False   # пересчитать после текущего расчёта

        splitter = QSplitter()
        splitter.addWidget(self.make_sidebar())
        self.tabs = QTabWidget()
        self.tabs.addTab(self.make_summary_tab(), 'Сводка')
        self.tabs.addTab(self.make_raman_tab(), 'КР-спектры')
        self.tabs.addTab(self.make_sem_tab(), 'СЭМ-снимки')
        self.tabs.addTab(self.make_config_tab(), 'Образцы и режимы')
        right = QWidget()
        layout = QVBoxLayout(right)
        self.info = QLabel('')
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        layout.addWidget(self.tabs)
        splitter.addWidget(right)
        splitter.setSizes([300, 1100])
        self.setCentralWidget(splitter)
        self.statusBar().showMessage('Готово')
        self.recalculate()

    # ----- боковая панель -----

    def make_sidebar(self):
        """Папки, параметры КР и СЭМ, выбор образцов."""
        panel = QWidget()
        layout = QVBoxLayout(panel)

        data_box = QGroupBox('Данные')
        form = QFormLayout(data_box)
        self.raman_folder = QLineEdit('data/raman_2026-11-02')
        self.sem_folder = QLineEdit('data')
        form.addRow('Папка КР-спектров', self.raman_folder)
        form.addRow('Папка СЭМ-снимков', self.sem_folder)
        layout.addWidget(data_box)

        raman_box = QGroupBox('Параметры КР')
        form = QFormLayout(raman_box)
        self.laser = QComboBox()
        self.laser.addItems(list(LASERS))
        self.laser.setToolTip('В данных 02.11 не указан (по оси 514–532 '
                              'нм); на отношения не влияет')
        self.zero = QComboBox()
        self.zero.addItems(list(ZERO_SHAPES))
        self.background = QComboBox()
        self.background.addItems(list(BACKGROUNDS))
        self.try_d4 = QCheckBox('Проверять полосу D4 по BIC')
        self.try_d4.setChecked(True)
        form.addRow('Лазер', self.laser)
        form.addRow('Ноль по лазерной линии', self.zero)
        form.addRow('Фон', self.background)
        form.addRow(self.try_d4)
        layout.addWidget(raman_box)

        sem_box = QGroupBox('Параметры СЭМ')
        form = QFormLayout(sem_box)
        self.mag = QLineEdit('50000X')
        self.elong = QDoubleSpinBox()
        self.elong.setRange(1.0, 6.0)
        self.elong.setSingleStep(0.5)
        self.elong.setValue(2.0)
        self.elong.setToolTip('2 — проверено по ручному эталону 13135 и '
                              '13140')
        form.addRow('Увеличение (в имени)', self.mag)
        form.addRow('Участок ≥ … диаметров', self.elong)
        self.use_clf = QCheckBox('Классификатор кромок толстых трубок')
        self.use_clf.setChecked(True)
        self.use_clf.setToolTip('sem_clf: кромка толстой трубки заменяется '
                                'её сечением, мусор отбрасывается. Около '
                                'минуты на кадр')
        form.addRow(self.use_clf)
        layout.addWidget(sem_box)

        self.run_button = QPushButton('Пересчитать')
        self.run_button.clicked.connect(self.recalculate)
        layout.addWidget(self.run_button)

        layout.addWidget(QLabel('Образцы'))
        self.sample_list = QListWidget()
        self.sample_list.setToolTip('По умолчанию — образцы, заданные во '
                                    'вкладке «Образцы и режимы»')
        self.sample_list.itemChanged.connect(self.show_results)
        layout.addWidget(self.sample_list)
        note = QLabel('Расчёты кэшируются: повторный пересчёт с теми же '
                      'параметрами мгновенный.')
        note.setWordWrap(True)
        layout.addWidget(note)
        return panel

    def get_settings(self):
        return {
            'raman_folder': self.raman_folder.text(),
            'sem_folder': self.sem_folder.text(),
            'laser': LASERS[self.laser.currentText()],
            'zero': ZERO_SHAPES[self.zero.currentText()],
            'bg': BACKGROUNDS[self.background.currentText()],
            'try_d4': self.try_d4.isChecked(),
            'mag': self.mag.text(),
            'elong': self.elong.value(),
            'clf': self.use_clf.isChecked(),
        }

    # ----- расчёт -----

    def recalculate(self):
        """Запускает расчёт в фоне."""
        if self.worker is not None and self.worker.isRunning():
            self.pending = True
            self.statusBar().showMessage('Пересчитаю после текущего расчёта')
            return
        self.pending = False
        self.run_button.setEnabled(False)
        self.worker = Worker(self.get_settings(), self.rules)
        self.worker.progress.connect(self.statusBar().showMessage)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.on_finished)
        self.worker.start()

    def on_finished(self):
        """Поток завершён: запускает отложенный пересчёт."""
        self.worker.wait()
        if self.pending:
            self.recalculate()

    def stop_worker(self, wait_ms=3000):
        """Прерывает расчёт; False - поток ещё не остановился."""
        self.pending = False
        if self.worker is None or not self.worker.isRunning():
            return True
        self.worker.requestInterruption()
        return self.worker.wait(wait_ms)

    def on_failed(self, text):
        self.run_button.setEnabled(True)
        self.statusBar().showMessage('Ошибка')
        QMessageBox.warning(self, 'Ошибка расчёта', text)

    def on_done(self, results):
        self.run_button.setEnabled(True)
        self.statusBar().showMessage('Готово')
        self.results = results
        known = set(self.regimes['sample'].astype(str))
        for rule in self.rules['raman'] + self.rules['sem']:
            known.add(str(rule['sample']))
        found = set(results['frames']['sample'].dropna())
        if len(results['raman']):
            found |= set(results['raman']['sample'])
        found = sorted(found)
        default = [s for s in found if s in known] or found
        self.sample_list.blockSignals(True)
        self.sample_list.clear()
        for sample in found:
            item = QListWidgetItem(sample)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            if sample in default:
                item.setCheckState(Qt.Checked)
            else:
                item.setCheckState(Qt.Unchecked)
            self.sample_list.addItem(item)
        self.sample_list.blockSignals(False)
        self.show_results()

    def get_shown(self):
        shown = []
        for i in range(self.sample_list.count()):
            item = self.sample_list.item(i)
            if item.checkState() == Qt.Checked:
                shown.append(item.text())
        return shown

    def show_results(self):
        """Фильтр по образцам и обновление всех вкладок."""
        if self.results is None:
            return
        shown = self.get_shown()
        frames = self.results['frames']
        unknown = frames[frames['sample'].isna()]
        frames = frames.dropna(subset=['sample'])
        errors = self.results['errors']
        failed = frames[frames['path'].isin(errors)]
        frames = frames[~frames['path'].isin(errors)]
        self.frames = frames[frames['sample'].isin(shown)]
        raman = self.results['raman']
        if len(raman):
            raman = raman[raman['sample'].isin(shown)]
        self.raman = raman
        self.curves = self.results['curves']
        sections = self.results['sections']
        if len(sections):
            sections = sections[sections['sample'].isin(shown)]
        self.sections = sections

        text = ('КР: %d спектров из «%s» · СЭМ: %d кадров из «%s» · '
                'образцы: %s' % (len(raman), self.raman_folder.text(),
                                 len(self.frames), self.sem_folder.text(),
                                 ', '.join(shown)))
        if len(unknown):
            text += ('\nСнимки без образца пропущены: '
                     + ', '.join(unknown['file'])
                     + ' — задайте во вкладке «Образцы и режимы».')
        for row in failed.to_dict('records'):
            text += ('\nСнимок не обработан: ' + row['file'] + ' — '
                     + errors[row['path']])
        self.info.setText(text)
        self.update_summary_tab()
        self.update_raman_tab()
        self.update_sem_tab()

    # ----- вкладка «Сводка» -----

    def make_summary_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(QLabel('<b>Образцы</b>'))
        self.summary_table = QTableWidget()
        layout.addWidget(self.summary_table, 2)
        button = QPushButton('Скачать CSV')
        button.clicked.connect(
            lambda: save_csv(self, self.summary, 'summary.csv'))
        layout.addWidget(button, 0, Qt.AlignLeft)

        layout.addWidget(QLabel('<b>Зависимость от режима</b>'))
        row = QHBoxLayout()
        self.trend_x = QComboBox()
        self.trend_x.setToolTip('параметр режима (виден, если заполнен хотя '
                                'бы у 2 образцов) или просто образцы')
        self.trend_y = QComboBox()
        self.trend_x.currentIndexChanged.connect(self.draw_trend)
        self.trend_y.currentIndexChanged.connect(self.draw_trend)
        row.addWidget(QLabel('Ось X'))
        row.addWidget(self.trend_x, 1)
        row.addWidget(QLabel('Ось Y'))
        row.addWidget(self.trend_y, 1)
        layout.addLayout(row)
        self.trend_plot = Plot(8, 3.6)
        layout.addWidget(self.trend_plot, 3)
        note = QLabel('Связь «параметр → метрика» имеет смысл, только если '
                      'между образцами меняется один параметр режима, а '
                      'интервалы не перекрываются. Параметры режимов '
                      'вписываются во вкладке «Образцы и режимы».')
        note.setWordWrap(True)
        layout.addWidget(note)
        return tab

    def update_summary_tab(self):
        table, metrics = build_summary(self.raman, self.sections,
                                       self.regimes)
        self.summary = table
        labels = {}
        formats = {}
        for column in table.columns:
            labels[column] = get_column_label(column)
            name = column.rsplit('_', 1)[0]
            if name in METRICS:
                formats[column] = METRICS[name][1]
            elif column.startswith('d_'):
                formats[column] = '%.1f'
        formats['sem_frames'] = '%d'
        formats['sem_sections'] = '%d'
        formats['raman_points'] = '%d'
        fill_table(self.summary_table, table, labels, formats)

        # варианты осей: Y - диаметр и метрики КР, X - параметры режима
        self.trend_choices = {}
        if 'd_median' in table:
            self.trend_choices['диаметр, нм (медиана, IQR)'] = (
                'd_median', 'd_q25', 'd_q75')
        for metric in metrics:
            label = METRICS[metric][0] + ' (ср. ± SD)'
            self.trend_choices[label] = (metric + '_mean', None,
                                         metric + '_std')
        x_options = ['sample']
        for column in self.regimes.columns:
            if column in ('sample', 'note', 'date') or column not in table:
                continue
            filled = pd.to_numeric(table[column], errors='coerce')
            if filled.notna().sum() >= 2:
                x_options.append(column)
        for box, items in ((self.trend_x, x_options),
                           (self.trend_y, list(self.trend_choices))):
            old = box.currentData() or box.currentText()
            box.blockSignals(True)
            box.clear()
            for item in items:
                box.addItem(REGIME_LABELS.get(item, item), item)
            index = box.findData(old)
            box.setCurrentIndex(max(index, 0))
            box.blockSignals(False)
        self.draw_trend()

    def draw_trend(self):
        """График «метрика от параметра режима»."""
        ax = self.trend_plot.new_axes()
        y_label = self.trend_y.currentData()
        x_column = self.trend_x.currentData()
        if y_label is None or x_column is None:
            self.trend_plot.draw()
            return
        y_column, low, high = self.trend_choices[y_label]
        data = self.summary.dropna(subset=[y_column]).copy()
        if low is None:
            spread = data[high].fillna(0)
            data['low'] = data[y_column] - spread
            data['high'] = data[y_column] + spread
        else:
            data['low'] = data[low]
            data['high'] = data[high]
        if x_column == 'sample':
            xs = np.arange(len(data))
            ax.set_xticks(xs)
            ax.set_xticklabels(data['sample'])
            ax.set_xlabel('образец')
        else:
            data[x_column] = pd.to_numeric(data[x_column], errors='coerce')
            data = data.dropna(subset=[x_column])
            xs = data[x_column].to_numpy()
            ax.set_xlabel(REGIME_LABELS.get(x_column, x_column))
        ax.vlines(xs, data['low'], data['high'], color=ACCENT, lw=2)
        ax.scatter(xs, data[y_column], s=60, color=ACCENT, zorder=3)
        for x, y, name in zip(xs, data[y_column], data['sample']):
            ax.annotate(name, (x, y), xytext=(6, 6),
                        textcoords='offset points')
        ax.set_ylabel(y_label)
        ax.grid(alpha=0.3)
        self.trend_plot.draw()

    # ----- вкладка «КР-спектры» -----

    def make_raman_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(QLabel('<b>По образцам (среднее ± SD по '
                                'точкам)</b>'))
        self.raman_by_sample = QTableWidget()
        layout.addWidget(self.raman_by_sample, 1)

        splitter = QSplitter()
        left = QWidget()
        left_layout = QVBoxLayout(left)
        self.points_metric = QComboBox()
        self.points_metric.currentIndexChanged.connect(self.draw_points)
        left_layout.addWidget(QLabel('Разброс по точкам'))
        left_layout.addWidget(self.points_metric)
        self.points_plot = Plot(5, 3.5)
        left_layout.addWidget(self.points_plot)
        left_layout.addWidget(QLabel('Серые точки — спектры; синее — '
                                     'среднее ± SD.'))
        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        row = QHBoxLayout()
        self.fit_name = QComboBox()
        self.fit_name.currentIndexChanged.connect(self.draw_fit)
        self.order_1 = QRadioButton('1-й порядок')
        self.order_2 = QRadioButton('2-й порядок')
        self.order_1.setChecked(True)
        self.order_1.toggled.connect(self.draw_fit)
        row.addWidget(QLabel('Подгонка спектра'))
        row.addWidget(self.fit_name, 1)
        row.addWidget(self.order_1)
        row.addWidget(self.order_2)
        right_layout.addLayout(row)
        self.fit_plot = Plot(7, 3.5)
        right_layout.addWidget(self.fit_plot)
        self.fit_caption = QLabel('')
        self.fit_caption.setWordWrap(True)
        right_layout.addWidget(self.fit_caption)
        splitter.addWidget(right)
        splitter.setSizes([400, 600])
        layout.addWidget(splitter, 3)

        layout.addWidget(QLabel('<b>Все спектры</b>'))
        self.raman_all = QTableWidget()
        layout.addWidget(self.raman_all, 2)
        button = QPushButton('Скачать CSV')
        button.clicked.connect(
            lambda: save_csv(self, self.raman, 'raman_results.csv'))
        layout.addWidget(button, 0, Qt.AlignLeft)
        return tab

    def update_raman_tab(self):
        raman = self.raman
        for widget in (self.raman_by_sample, self.raman_all):
            widget.clear()
            widget.setRowCount(0)
        if raman.empty:
            self.raman_by_sample.setColumnCount(1)
            self.raman_by_sample.setHorizontalHeaderLabels(
                ['Нет спектров в выбранной папке.'])
            self.points_plot.new_axes()
            self.points_plot.draw()
            self.fit_plot.new_axes()
            self.fit_plot.draw()
            return
        metrics = []
        for metric in ['ID_IG', 'AD_AG', 'AD3_AG', 'I2D_IG', 'I2D_ID',
                       'G_pos', 'G_fwhm']:
            if metric in raman:
                metrics.append(metric)
        if not metrics:   # ни один спектр не прочитан
            fill_table(self.raman_all, raman, {'name': 'файл',
                                               'sample': 'образец',
                                               'warnings': 'предупреждения'})
            for box in (self.points_metric, self.fit_name):
                box.blockSignals(True)
                box.clear()
                box.blockSignals(False)
            for plot in (self.points_plot, self.fit_plot):
                plot.new_axes()
                plot.draw()
            return
        rows = []
        for sample, group in raman.groupby('sample'):
            row = {'образец': sample,
                   'точек': int(group[metrics[0]].notna().sum())}
            for metric in metrics:
                label, fmt = METRICS[metric]
                row[label] = format_mean_sd(group[metric], fmt)
            rows.append(row)
        fill_table(self.raman_by_sample, pd.DataFrame(rows))

        columns = ['name', 'sample']
        labels = {'name': 'файл', 'sample': 'образец', 'model': 'модель',
                  'warnings': 'предупреждения', 'chi2r_1': 'χ²r'}
        formats = {'chi2r_1': '%.1f'}
        for metric, (label, fmt) in METRICS.items():
            if metric in raman:
                columns.append(metric)
                labels[metric] = label
                formats[metric] = fmt
        for column in ['model', 'chi2r_1', 'warnings']:
            if column in raman:
                columns.append(column)
        fill_table(self.raman_all, raman[columns], labels, formats)

        old = self.points_metric.currentData()
        self.points_metric.blockSignals(True)
        self.points_metric.clear()
        for metric in METRICS:
            if metric in raman:
                self.points_metric.addItem(METRICS[metric][0], metric)
        self.points_metric.setCurrentIndex(
            max(self.points_metric.findData(old), 0))
        self.points_metric.blockSignals(False)

        old = self.fit_name.currentText()
        self.fit_name.blockSignals(True)
        self.fit_name.clear()
        for name in raman['name']:
            if name in self.curves:
                self.fit_name.addItem(name)
        self.fit_name.setCurrentIndex(max(self.fit_name.findText(old), 0))
        self.fit_name.blockSignals(False)
        self.draw_points()
        self.draw_fit()

    def draw_points(self):
        """Разброс метрики по точкам каждого образца."""
        ax = self.points_plot.new_axes()
        metric = self.points_metric.currentData()
        if metric is None:
            self.points_plot.draw()
            return
        data = self.raman[['name', 'sample', metric]].dropna()
        samples = sorted(data['sample'].unique())
        for i, sample in enumerate(samples):
            values = data.loc[data['sample'] == sample, metric]
            xs = i + np.linspace(-0.25, 0.25, len(values))
            ax.scatter(xs, values, s=30, color=GREY)
            mean, sd = get_mean_sd(values)
            ax.errorbar(i, mean, yerr=0 if np.isnan(sd) else sd,
                        color=ACCENT, marker='_', ms=30, mew=3, capsize=6)
        ax.set_xticks(range(len(samples)))
        ax.set_xticklabels(samples)
        ax.set_ylabel(METRICS[metric][0])
        ax.grid(alpha=0.3)
        self.points_plot.draw()

    def draw_fit(self):
        """Подгонка выбранного спектра."""
        ax = self.fit_plot.new_axes()
        name = self.fit_name.currentText()
        if name not in self.curves:
            self.fit_plot.draw()
            return
        curve = self.curves[name]
        if self.order_1.isChecked():
            order = '1-й порядок'
        else:
            order = '2-й порядок'
        part = curve[curve['order'] == order]
        peak_index = 0
        for curve_name, group in part.groupby('curve', sort=False):
            if curve_name in BASE_COLORS:
                color = BASE_COLORS[curve_name]
            else:
                color = CURVE_COLORS[peak_index % len(CURVE_COLORS)]
                peak_index += 1
            width = 1.0 if curve_name == 'спектр' else 1.8
            ax.plot(group['x'], group['y'], color=color, lw=width,
                    label=curve_name)
        ax.set_xlabel('рамановский сдвиг, см⁻¹')
        ax.set_ylabel('интенсивность, отн. ед.')
        ax.legend(ncol=4, fontsize=8)
        ax.grid(alpha=0.3)
        self.fit_plot.draw()
        row = self.raman[self.raman['name'] == name].iloc[0]
        text = ('I_D/I_G = %.2f · модель: %s · χ²r = %.1f · сдвиг нуля '
                '%+.2f см⁻¹' % (row.get('ID_IG', np.nan),
                                row.get('model', ''),
                                row.get('chi2r_1', np.nan),
                                row.get('zero_shift', np.nan)))
        if isinstance(row.get('warnings'), str) and row['warnings']:
            text += '\n⚠ ' + row['warnings']
        self.fit_caption.setText(text)

    # ----- вкладка «СЭМ-снимки» -----

    def make_sem_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(QLabel('<b>Диаметр D₂ (Jackman) по образцам</b>'))
        self.sem_by_sample = QLabel('')
        layout.addWidget(self.sem_by_sample)

        splitter = QSplitter()
        self.hist_plot = Plot(6, 3.2)
        splitter.addWidget(self.hist_plot)
        compare = QWidget()
        form = QFormLayout(compare)
        self.compare_1 = QComboBox()
        self.compare_2 = QComboBox()
        self.compare_1.currentIndexChanged.connect(self.show_comparison)
        self.compare_2.currentIndexChanged.connect(self.show_comparison)
        self.compare_text = QLabel('')
        self.compare_text.setWordWrap(True)
        form.addRow('Сравнить', self.compare_1)
        form.addRow('с', self.compare_2)
        form.addRow(self.compare_text)
        splitter.addWidget(compare)
        splitter.setSizes([700, 400])
        layout.addWidget(splitter, 2)

        layout.addWidget(QLabel('<b>По кадрам</b>'))
        self.sem_by_frame = QTableWidget()
        layout.addWidget(self.sem_by_frame, 1)
        button = QPushButton('Скачать все отобранные сечения (CSV)')
        button.clicked.connect(self.save_sections)
        layout.addWidget(button, 0, Qt.AlignLeft)

        row = QHBoxLayout()
        row.addWidget(QLabel('<b>Что программа нашла на снимке</b>'))
        self.frame_name = QComboBox()
        self.frame_name.currentIndexChanged.connect(self.draw_frame)
        row.addWidget(self.frame_name, 1)
        layout.addLayout(row)
        self.frame_plot = Plot(9, 6)
        self.frame_plot.setMinimumHeight(520)
        layout.addWidget(self.frame_plot, 4)
        self.frame_caption = QLabel('')
        self.frame_caption.setWordWrap(True)
        layout.addWidget(self.frame_caption)

        # вкладка длинная - кладём её в прокрутку
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(tab)
        return scroll

    def update_sem_tab(self):
        sections = self.sections
        if sections.empty:
            self.sem_by_sample.setText('Нет снимков с заданным образцом в '
                                       'выбранной папке.')
            self.hist_plot.new_axes()
            self.hist_plot.draw()
            self.frame_plot.new_axes()
            self.frame_plot.draw()
            self.sem_by_frame.setRowCount(0)
            return
        kept = sections[sections.keep]
        self.kept = kept
        by_sample = summarize_by_sample(kept)
        lines = []
        for row in by_sample.to_dict('records'):
            lines.append('образец <b>%s</b>: <b>%.1f нм</b> (IQR %.0f–%.0f '
                         'нм · %d кадр. · %d сеч.)'
                         % (row['sample'], row['median'], row['q25'],
                            row['q75'], row['frames'], row['n']))
        self.sem_by_sample.setText('<br>'.join(lines))
        self.draw_histograms()

        samples = list(by_sample['sample'])
        for box, index in ((self.compare_1, 0), (self.compare_2, 1)):
            box.blockSignals(True)
            box.clear()
            box.addItems(samples)
            box.setCurrentIndex(min(index, len(samples) - 1))
            box.blockSignals(False)
        self.show_comparison()

        by_frame = kept.groupby(['sample', 'frame']).dj.agg(
            n='size', median='median',
            q25=lambda s: s.quantile(0.25),
            q75=lambda s: s.quantile(0.75)).reset_index()
        fill_table(self.sem_by_frame, by_frame,
                   {'sample': 'образец', 'frame': 'кадр', 'n': 'сечений'},
                   {'median': '%.1f', 'q25': '%.1f', 'q75': '%.1f'})

        old = self.frame_name.currentText()
        self.frame_name.blockSignals(True)
        self.frame_name.clear()
        for row in self.frames.to_dict('records'):
            self.frame_name.addItem(row['file'] + '  (' + row['sample']
                                    + ')', row['path'])
        self.frame_name.setCurrentIndex(
            max(self.frame_name.findText(old), 0))
        self.frame_name.blockSignals(False)
        self.draw_frame()

    def draw_histograms(self):
        """Распределения диаметров по образцам (доля сечений)."""
        ax = self.hist_plot.new_axes()
        bins = np.arange(0, 104, 4)
        for i, (sample, group) in enumerate(self.kept.groupby('sample')):
            counts, _ = np.histogram(group.dj, bins=bins)
            share = counts / max(len(group), 1)
            ax.step(bins[:-1], share, where='post', lw=2, label=sample,
                    color=CURVE_COLORS[i % len(CURVE_COLORS)])
        ax.set_xlim(0, 100)
        ax.set_xlabel('диаметр D₂, нм')
        ax.set_ylabel('доля сечений')
        ax.yaxis.set_major_formatter(
            lambda value, _: '%.0f %%' % (100 * value))
        ax.legend(title='образец')
        ax.grid(alpha=0.3)
        self.hist_plot.draw()

    def show_comparison(self):
        """Разность медиан двух образцов и её интервал (бутстреп)."""
        first = self.compare_1.currentText()
        second = self.compare_2.currentText()
        if not first or not second or first == second:
            self.compare_text.setText('Выберите два разных образца.')
            return
        part_1 = self.kept[self.kept['sample'] == first][['frame', 'dj']]
        part_2 = self.kept[self.kept['sample'] == second][['frame', 'dj']]
        rng = np.random.default_rng(0)
        diff = (get_boot_medians(part_2, rng, N_BOOT)
                - get_boot_medians(part_1, rng, N_BOOT))
        low, high = np.percentile(diff, [2.5, 97.5])
        delta = part_2.dj.median() - part_1.dj.median()
        if low < 0 < high:
            verdict = '<b>не значимо</b> (ДИ содержит 0)'
        else:
            verdict = '<b>различие значимо</b>'
        self.compare_text.setText(
            'Δ медиан (%s − %s): <b>%+.1f нм</b><br>95 %% ДИ <b>[%+.1f; '
            '%+.1f]</b> нм — %s<br><small>Иерархический бутстреп (кадры → '
            'сечения), %d повторов. Кадров: %d и %d; при 2–3 кадрах '
            'интервал широкий.</small>'
            % (second, first, delta, low, high, verdict, N_BOOT,
               part_1.frame.nunique(), part_2.frame.nunique()))

    def draw_frame(self):
        """Снимок с отмеченными сечениями."""
        path = self.frame_name.currentData()
        self.frame_plot.figure.clear()
        if path is None:
            self.frame_plot.draw()
            return
        img, _, _ = read_sem(path)
        frame = self.sections[self.sections.path == path]
        kept = frame[frame.keep]
        rejected = frame[~frame.keep]
        fig = self.frame_plot.figure
        ax = fig.add_subplot(111)
        ax.imshow(img, cmap='gray')
        ax.scatter(rejected.cx, rejected.cy, marker='x', s=12,
                   color='#ff6b6b', lw=1,
                   label='отброшено (' + str(len(rejected)) + ')')
        points = ax.scatter(kept.cx, kept.cy, c=kept.dj, cmap='viridis',
                            vmin=10, vmax=100, s=34, edgecolor='w', lw=0.5,
                            label='отобрано (' + str(len(kept)) + ')')
        colorbar = fig.colorbar(points, ax=ax, fraction=0.025, pad=0.01)
        colorbar.set_label('диаметр D₂, нм')
        ax.set_axis_off()
        ax.legend(loc='lower right', fontsize=8, framealpha=0.85)
        self.frame_plot.draw()
        self.frame_caption.setText(
            'Медиана %.1f нм. Точка — центр участка оси трубки, цвет — '
            'диаметр; крестик — участок, не прошедший отбор. Подробная '
            'картинка с отрезками: scripts/sem_detected.py.'
            % kept.dj.median())

    def save_sections(self):
        if self.sections.empty:
            return
        save_csv(self, self.kept.drop(columns=['path']), 'sem_sections.csv')

    # ----- вкладка «Образцы и режимы» -----

    def make_config_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(QLabel('Какой файл к какому образцу относится и '
                                'параметры режима каждого образца. После '
                                '«Сохранить» всё пересчитается.'))
        row = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(QLabel('<b>СЭМ</b> — номер снимка (5 цифр в конце '
                              'имени файла)'))
        self.sem_rules = make_editable(
            ['first', 'last', 'sample'],
            {'first': 'от', 'last': 'до', 'sample': 'образец'},
            pd.DataFrame(self.rules['sem']))
        left.addWidget(self.sem_rules)
        left.addWidget(self.make_add_button(self.sem_rules))
        row.addLayout(left)
        right = QVBoxLayout()
        right.addWidget(QLabel('<b>КР</b> — начало имени файла до «-номер '
                               'точки»'))
        self.raman_rules = make_editable(
            ['prefix', 'sample'], {'prefix': 'префикс', 'sample': 'образец'},
            pd.DataFrame(self.rules['raman']))
        right.addWidget(self.raman_rules)
        right.addWidget(self.make_add_button(self.raman_rules))
        row.addLayout(right)
        layout.addLayout(row)

        layout.addWidget(QLabel('<b>Параметры режимов</b> — пустая ячейка = '
                                'неизвестно; новые столбцы можно добавить в '
                                'data/regimes.csv'))
        self.regime_columns = list(self.regimes.columns)
        self.regime_table = make_editable(self.regime_columns, REGIME_LABELS,
                                          self.regimes)
        self.regime_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents)
        layout.addWidget(self.regime_table, 1)
        layout.addWidget(self.make_add_button(self.regime_table))
        button = QPushButton('Сохранить')
        button.clicked.connect(self.save_config)
        layout.addWidget(button, 0, Qt.AlignLeft)
        return tab

    def make_add_button(self, widget):
        """Кнопка «+ строка» под редактируемой таблицей."""
        button = QPushButton('+ строка')
        button.clicked.connect(
            lambda: widget.insertRow(widget.rowCount()))
        return button

    def save_config(self):
        """Сохраняет правила и режимы, потом пересчитывает."""
        sem = table_to_frame(self.sem_rules, ['first', 'last', 'sample'])
        raman = table_to_frame(self.raman_rules, ['prefix', 'sample'])
        regimes = table_to_frame(self.regime_table, self.regime_columns)
        try:
            sem['first'] = sem['first'].astype(float).astype(int)
            sem['last'] = sem['last'].astype(float).astype(int)
            for column in self.regime_columns:
                if column not in ('sample', 'note', 'date'):
                    regimes[column] = pd.to_numeric(regimes[column])
        except ValueError as error:
            QMessageBox.warning(self, 'Не сохранено',
                                'Числа введены неверно: ' + str(error))
            return
        regimes['note'] = regimes.get('note', '').fillna('')
        save_samples({'sem': sem.to_dict('records'),
                      'raman': raman.to_dict('records')})
        save_regimes(regimes)
        self.rules = load_samples()
        self.regimes = load_regimes()
        self.statusBar().showMessage('Сохранено')
        self.recalculate()


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    code = app.exec()
    if not window.stop_worker():
        # Расчёт кадра (до минуты) не прервать; файлы он не пишет.
        os._exit(code)
    sys.exit(code)


if __name__ == '__main__':
    main()
