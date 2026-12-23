"""Какой файл к какому образцу относится и параметры режимов синтеза.

Хранится в data/samples.json и data/regimes.csv, правится во вкладке
«Образцы и режимы» в app.py.
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES_FILE = os.path.join(ROOT, 'data', 'samples.json')
REGIMES_FILE = os.path.join(ROOT, 'data', 'regimes.csv')
# Файл настроек прежней версии интерфейса (ключи по-русски).
OLD_SAMPLES_FILE = os.path.join(ROOT, 'data', 'app_samples.json')
OLD_KEYS = {'от': 'first', 'до': 'last', 'образец': 'sample',
            'префикс': 'prefix'}
OLD_REGIME_COLUMNS = {'образец': 'sample', 'T, °C': 'temp_c',
                      'время, ч': 'time_h', 'C2H2, г/ч': 'c2h2_g_h',
                      'ферроцен, г/ч': 'ferrocene_g_h',
                      'примечание': 'note'}

# Текстовые столбцы regimes.csv, остальные - числа.
TEXT_COLUMNS = ('sample', 'date', 'note')

# Снимки 13131-13142 - образец 13.10 (архив M1310), 13143-13157 - 15.10.
# Спектры О.А. от 02.11.2026 названы по префиксу образца.
DEFAULT_SAMPLES = {
    'sem': [
        {'first': 13131, 'last': 13142, 'sample': '13.10'},
        {'first': 13143, 'last': 13157, 'sample': '15.10'},
    ],
    'raman': [
        {'prefix': 'M1310', 'sample': '13.10'},
        {'prefix': 'M1510', 'sample': '15.10'},
        {'prefix': 'M2210', 'sample': '22.10'},
        {'prefix': 'M2310', 'sample': '23.10'},
    ],
}

# Точно известны только T = 700 °C и время 2 и 1.5 ч для 13.10 и 15.10.
DEFAULT_REGIMES = pd.DataFrame({
    'sample': ['13.10', '15.10', '22.10', '23.10'],
    'temp_c': [700.0, 700.0, np.nan, np.nan],
    'time_h': [2.0, 1.5, np.nan, np.nan],
    'c2h2_g_h': [np.nan] * 4,
    'ferrocene_g_h': [np.nan] * 4,
    'note': ['', '', '', ''],
})


def convert_value(value):
    """Числа numpy -> обычные числа Python для записи в json."""
    if hasattr(value, 'item'):
        return value.item()
    return str(value)


def rename_keys(rules):
    """Русские ключи прежней версии -> английские."""
    renamed = {}
    for kind, rows in rules.items():
        renamed[kind] = []
        for row in rows:
            new_row = {}
            for key, value in row.items():
                new_row[OLD_KEYS.get(key, key)] = value
            renamed[kind].append(new_row)
    return renamed


def load_samples():
    """Правила привязки файлов к образцам."""
    if os.path.exists(SAMPLES_FILE):
        path = SAMPLES_FILE
    elif os.path.exists(OLD_SAMPLES_FILE):
        path = OLD_SAMPLES_FILE
    else:
        return json.loads(json.dumps(DEFAULT_SAMPLES))
    with open(path, encoding='utf-8') as file:
        return rename_keys(json.load(file))


def save_samples(rules):
    """Сохраняет правила в data/samples.json."""
    with open(SAMPLES_FILE, 'w', encoding='utf-8') as file:
        json.dump(rules, file, ensure_ascii=False, indent=1,
                  default=convert_value)


def load_regimes():
    """Таблица режимов синтеза."""
    if not os.path.exists(REGIMES_FILE):
        return DEFAULT_REGIMES.copy()
    regimes = pd.read_csv(REGIMES_FILE, dtype=str)
    regimes = regimes.rename(columns=OLD_REGIME_COLUMNS)
    for column in regimes.columns:
        if column not in TEXT_COLUMNS:
            regimes[column] = pd.to_numeric(regimes[column], errors='coerce')
    if 'note' not in regimes:
        regimes['note'] = ''
    return regimes.fillna({'note': '', 'date': ''})


def save_regimes(regimes):
    """Сохраняет режимы в data/regimes.csv."""
    regimes.to_csv(REGIMES_FILE, index=False)


def get_sem_sample(frame, rules):
    """Образец по номеру кадра СЭМ, None - если не задан."""
    if frame is None:
        return None
    for rule in rules['sem']:
        try:
            if int(rule['first']) <= frame <= int(rule['last']):
                return str(rule['sample'])
        except (TypeError, ValueError, KeyError):
            continue
    return None


def get_raman_sample(name, rules):
    """Образец по имени спектра: «M1310-2» -> префикс M1310 -> образец.

    Если префикса нет в таблице, образцом считается сам префикс.
    """
    prefix = name.rsplit('-', 1)[0]
    for rule in rules['raman']:
        if str(rule.get('prefix', '')) and prefix == str(rule['prefix']):
            return str(rule['sample'])
    return prefix


def get_frame_number(path):
    """Номер кадра из имени файла ..._13135.tiff."""
    match = re.search(r'_(\d{5})\.tiff?$', path)
    if match:
        return int(match.group(1))
    return None


def find_sem_files(folder, rules, mag='50000X'):
    """Снимки нужного увеличения: (путь, кадр, образец).

    Ищет и в подпапках. Если снимок с тем же именем лежит в нескольких
    местах (серые копии в gray/), берётся ближайший к folder.
    """
    files = []
    pattern = os.path.join(glob.escape(folder), '**', '*' + mag + '*.tif*')
    paths = glob.glob(pattern, recursive=True)
    paths.sort(key=lambda path: (path.count(os.sep), path))
    unique = {}
    for path in paths:
        unique.setdefault(os.path.basename(path), path)
    for path in sorted(unique.values()):
        frame = get_frame_number(path)
        files.append((path, frame, get_sem_sample(frame, rules)))
    return files


def find_raman_files(folder, rules):
    """Спектры в папке: (путь, имя без .txt, образец)."""
    files = []
    for path in sorted(glob.glob(os.path.join(folder, '*.txt'))):
        name = os.path.basename(path)[:-4]
        files.append((path, name, get_raman_sample(name, rules)))
    return files
