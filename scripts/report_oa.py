"""Таблицы и рисунки для О.А. из готовых результатов программы.

Ничего не пересчитывает, только отбирает столбцы и переименовывает их.
Перед запуском должны быть готовы:
    python3 -m scripts.sem_samples data report/samples
    python3 -m scripts.sem_fits report/samples
    python3 -m scripts.raman_run data/<папка КР> report/raman
Запуск из папки diplom:
    python3 -m scripts.report_oa [папка вывода]
Выход: сэм_диаметры.xlsx, kr_по_образцам.xlsx, kr_по_точкам.xlsx,
diam_fits.png, diam_fits_frames.png.
"""
import os
import shutil
import sys

import pandas as pd

from cnt.samples import load_regimes

SEM_DIR = os.path.join('report', 'samples')
RAMAN_DIR = os.path.join('report', 'raman')
# Отношения и положения пиков: столбец программы, подпись, знаков.
RAMAN_SAMPLE_COLUMNS = [
    ('ID_IG', 'I_D/I_G', 2),
    ('AD3_AG', 'A_D3/A_G (аморф.)', 3),
    ('I2D_IG', 'I_2D/I_G', 2),
    ('D_pos', 'D, см-1', 1),
    ('G_pos', 'G, см-1', 1),
    ('G_fwhm', 'FWHM G, см-1', 1),
    ('2D_pos', '2D, см-1', 1),
]
RAMAN_FILE_COLUMNS = [
    ('name', 'спектр'), ('sample', 'образец'), ('ID_IG', 'I_D/I_G'),
    ('AD3_AG', 'A_D3/A_G (аморф.)'), ('I2D_IG', 'I_2D/I_G'),
    ('G_pos', 'G, см-1'), ('G_fwhm', 'FWHM G, см-1'),
    ('D_pos', 'D, см-1'), ('D_fwhm', 'FWHM D, см-1'),
    ('2D_pos', '2D, см-1'), ('2D_fwhm', 'FWHM 2D, см-1'),
]


def save_xlsx(table, path):
    """Таблица в Excel.

    xlsx, а не csv: русский Excel ждёт в csv разделитель «;» и запятую
    в числах и открывает файл одной колонкой.
    """
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        table.to_excel(writer, index=False)
        sheet = writer.sheets['Sheet1']
        sheet.freeze_panes = 'A2'
        for i, column in enumerate(table.columns):
            width = max(len(str(column)),
                        table[column].astype(str).str.len().max())
            letter = sheet.cell(row=1, column=i + 1).column_letter
            sheet.column_dimensions[letter].width = width + 2
    print('записано', path)


def make_sem_table():
    """Центр гаусса и FWHM по кадрам и по образцам."""
    fits = pd.read_csv(os.path.join(SEM_DIR, 'diam_fits.csv'),
                       dtype={'sample': str, 'frame': str})
    table = pd.DataFrame({
        'образец': fits['sample'],
        'кадр': fits['frame'],
        'трубок': fits['n'],
        'центр гаусса, нм': fits['g_center'].round(1),
        '± центр': fits['g_center_err'].round(1),
        'FWHM, нм': fits['g_fwhm'].round(1),
        '± FWHM': fits['g_fwhm_err'].round(1),
    })
    return table


def make_raman_sample_table():
    """КР по образцам: режим синтеза, среднее и SD по точкам."""
    samples = pd.read_csv(os.path.join(RAMAN_DIR, 'raman_samples.csv'),
                          dtype={'sample': str})
    regimes = load_regimes().set_index('sample')
    rows = []
    for _, row in samples.iterrows():
        sample = row['sample']
        out = {'образец': sample}
        if sample in regimes.index:
            out['T, °C'] = regimes.loc[sample, 'temp_c']
            out['ферроцен, г/ч'] = round(
                regimes.loc[sample, 'ferrocene_g_h'], 3)
        else:
            out['T, °C'] = None
            out['ферроцен, г/ч'] = None
        out['точек'] = row['n']
        for column, label, digits in RAMAN_SAMPLE_COLUMNS:
            out[label] = round(row[column], digits)
            out['± ' + label] = round(row[column + '_sd'], digits)
        rows.append(out)
    return pd.DataFrame(rows)


def make_raman_file_table():
    """КР по отдельным спектрам."""
    files = pd.read_csv(os.path.join(RAMAN_DIR, 'raman_files.csv'),
                        dtype={'sample': str})
    columns = [column for column, _ in RAMAN_FILE_COLUMNS]
    labels = dict(RAMAN_FILE_COLUMNS)
    table = files[columns].rename(columns=labels)
    return table.round(3)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join('report',
                                                             'for_OA')
    os.makedirs(out, exist_ok=True)
    save_xlsx(make_sem_table(), os.path.join(out, 'сэм_диаметры.xlsx'))
    save_xlsx(make_raman_sample_table(),
              os.path.join(out, 'kr_по_образцам.xlsx'))
    save_xlsx(make_raman_file_table(),
              os.path.join(out, 'kr_по_точкам.xlsx'))
    for name in ['diam_fits.png', 'diam_fits_frames.png']:
        shutil.copy(os.path.join(SEM_DIR, name), os.path.join(out, name))
        print('скопировано', name)


if __name__ == '__main__':
    main()
