"""Интерфейс ВКР: КР-спектры и СЭМ-снимки МУНТ -> сводка по образцам
-> зависимость от режима синтеза.

Запуск из папки diplom:
    .venv/bin/streamlit run app.py
Всё считается при открытии, результаты кэшируются. Слева - папки с
данными и параметры обработки. Вкладки:
    Сводка - диаметр (СЭМ), I_D/I_G и др. (КР) и режим по образцам,
        график «метрика от параметра режима»;
    КР-спектры - по образцам и по спектрам, подгонка любого спектра;
    СЭМ-снимки - диаметры по образцам и кадрам, сравнение образцов;
    Образцы и режимы - какой файл к какому образцу и параметры режимов.
Расчёты те же, что в scripts/, интерфейс только вызывает пакет cnt.
"""
import os

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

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
N_BOOT = 2000

st.set_page_config(page_title='ВКР: КР и СЭМ МУНТ', layout='wide',
                   page_icon='🔬')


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


@st.cache_data(show_spinner=False)
def process_spectrum(path, mtime, laser, zero, bg, try_d4):
    """Результат подгонки спектра и кривые для графика (кэшируется)."""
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
    return result, pd.concat(parts, ignore_index=True)


@st.cache_data(show_spinner=False)
def process_frame(path, mtime, elong_min):
    """Таблица сечений одного снимка (кэшируется)."""
    img, px, _ = read_sem(path)
    return process_image(img, px, elong_min=elong_min), px


@st.cache_data(show_spinner=False)
def load_frame(path, mtime):
    """Сам снимок для показа (кэшируется)."""
    img, _, _ = read_sem(path)
    return img


@st.cache_data(show_spinner=False)
def get_boot_diff(first, second):
    """Бутстреп разности медиан second - first."""
    rng = np.random.default_rng(0)
    return (get_boot_medians(second, rng, N_BOOT)
            - get_boot_medians(first, rng, N_BOOT))


def run_raman(folder, rules, laser, zero, bg, try_d4):
    """Все спектры папки: таблица результатов и кривые."""
    rows = []
    curves = {}
    for path, name, sample in find_raman_files(get_path(folder), rules):
        row = {'name': name, 'sample': sample}
        try:
            result, curve = process_spectrum(path, os.path.getmtime(path),
                                             laser, zero, bg, try_d4)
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


def run_sem(frames, elong_min):
    """Сечения со всех кадров с известным образцом."""
    parts = []
    for row in frames.to_dict('records'):
        path = row['path']
        table, px = process_frame(path, os.path.getmtime(path),
                                  float(elong_min))
        table = table.copy()
        table['frame'] = row['frame']
        table['sample'] = row['sample']
        table['nm_per_px'] = px
        table['path'] = path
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


def show_sample_cards(table):
    """Карточки образцов: диаметр и I_D/I_G."""
    columns = st.columns(max(len(table), 1))
    for column, row in zip(columns, table.to_dict('records')):
        with column.container(border=True):
            st.markdown('**' + row['sample'] + '**')
            if pd.notna(row.get('d_median', np.nan)):
                hint = ('IQR %.0f–%.0f нм · %d кадр. · %d сечений'
                        % (row['d_q25'], row['d_q75'], row['sem_frames'],
                           row['sem_sections']))
                st.metric('диаметр (медиана)', '%.1f нм' % row['d_median'],
                          help=hint)
            else:
                st.caption('СЭМ нет')
            if pd.notna(row.get('ID_IG_mean', np.nan)):
                value = '%.2f' % row['ID_IG_mean']
                if pd.notna(row.get('ID_IG_std', np.nan)):
                    value += ' ± %.2f' % row['ID_IG_std']
                hint = ('среднее ± SD по %d точкам'
                        % row['raman_points'])
                st.metric('I_D/I_G', value, help=hint)
            else:
                st.caption('КР нет')


def get_summary_columns(table):
    """Подписи столбцов сводной таблицы."""
    config = {}
    for column in table.columns:
        if column in REGIME_LABELS:
            config[column] = REGIME_LABELS[column]
        elif column.endswith('_mean') or column.endswith('_std'):
            metric, func = column.rsplit('_', 1)
            label = METRICS[metric][0] + (' ср.' if func == 'mean'
                                          else ' SD')
            config[column] = st.column_config.NumberColumn(
                label, format=METRICS[metric][1])
    config['d_median'] = st.column_config.NumberColumn('D медиана, нм',
                                                       format='%.1f')
    config['d_q25'] = st.column_config.NumberColumn('D q25', format='%.1f')
    config['d_q75'] = st.column_config.NumberColumn('D q75', format='%.1f')
    config['sem_frames'] = 'СЭМ кадров'
    config['sem_sections'] = 'СЭМ сечений'
    config['raman_points'] = 'КР точек'
    return config


def show_trend(table, regimes, metrics):
    """График «метрика от параметра режима»."""
    choices = {}
    if 'd_median' in table:
        choices['диаметр, нм (медиана, IQR)'] = ('d_median', 'd_q25',
                                                 'd_q75')
    for metric in metrics:
        label = METRICS[metric][0] + ' (ср. ± SD)'
        choices[label] = (metric + '_mean', None, metric + '_std')
    x_options = ['sample']
    for column in regimes.columns:
        if column in ('sample', 'note'):
            continue
        filled = pd.to_numeric(table[column], errors='coerce').notna().sum()
        if filled >= 2:
            x_options.append(column)
    left, right = st.columns(2)
    x_column = left.selectbox(
        'Ось X', x_options,
        format_func=lambda c: REGIME_LABELS.get(c, c),
        help='параметр режима (виден, если заполнен хотя бы у 2 '
             'образцов) или просто образцы')
    y_label = right.selectbox('Ось Y', list(choices))
    y_column, low, high = choices[y_label]
    data = table.dropna(subset=[y_column]).copy()
    if low is None:
        spread = data[high].fillna(0)
        data['low'] = data[y_column] - spread
        data['high'] = data[y_column] + spread
    else:
        data['low'] = data[low]
        data['high'] = data[high]
    if x_column == 'sample':
        x_axis = alt.X('sample:N', title='образец', sort=None)
    else:
        data[x_column] = pd.to_numeric(data[x_column], errors='coerce')
        data = data.dropna(subset=[x_column])
        x_axis = alt.X(x_column + ':Q',
                       title=REGIME_LABELS.get(x_column, x_column),
                       scale=alt.Scale(zero=False, padding=30))
    base = alt.Chart(data).encode(x=x_axis)
    bars = base.mark_rule(color=ACCENT, strokeWidth=2).encode(
        y=alt.Y('low:Q', title=y_label, scale=alt.Scale(zero=False)),
        y2='high:Q')
    points = base.mark_circle(size=120, color=ACCENT, opacity=1).encode(
        y=y_column + ':Q',
        tooltip=['sample', alt.Tooltip(y_column + ':Q', format='.2f'),
                 alt.Tooltip('low:Q', format='.2f'),
                 alt.Tooltip('high:Q', format='.2f')])
    labels = base.mark_text(dx=10, dy=-10, align='left').encode(
        y=y_column + ':Q', text='sample')
    chart = (bars + points + labels).properties(height=360)
    st.altair_chart(chart, width='stretch')
    st.caption('Связь «параметр → метрика» имеет смысл, только если между '
               'образцами меняется один параметр режима, а интервалы не '
               'перекрываются. Параметры режимов вписываются во вкладке '
               '«Образцы и режимы».')


def show_summary_tab(raman, sections, regimes):
    """Вкладка «Сводка»."""
    table, metrics = build_summary(raman, sections, regimes)
    st.markdown('#### Образцы')
    show_sample_cards(table)
    with st.expander('Таблица целиком (режим + СЭМ + КР)'):
        st.dataframe(table, hide_index=True,
                     column_config=get_summary_columns(table),
                     width='stretch')
        st.download_button('Скачать CSV',
                           table.to_csv(index=False).encode('utf-8-sig'),
                           'summary.csv', 'text/csv')
    st.markdown('#### Зависимость от режима')
    show_trend(table, regimes, metrics)


def show_raman_points(raman):
    """Разброс метрики по точкам каждого образца."""
    options = [metric for metric in METRICS if metric in raman]
    metric = st.selectbox('Разброс по точкам', options,
                          format_func=lambda m: METRICS[m][0])
    data = raman[['name', 'sample', metric]].dropna()
    points = alt.Chart(data).mark_circle(size=90, color=GREY,
                                         opacity=0.9).encode(
        x=alt.X('sample:N', title=None),
        xOffset=alt.XOffset('name:N'),
        y=alt.Y(metric + ':Q', title=METRICS[metric][0],
                scale=alt.Scale(zero=False)),
        tooltip=['name', alt.Tooltip(metric + ':Q', format='.3f')])
    mean = alt.Chart(data).mark_tick(color=ACCENT, thickness=3,
                                     size=40).encode(
        x='sample:N', y='mean(' + metric + '):Q')
    error = alt.Chart(data).mark_errorbar(extent='stdev',
                                          color=ACCENT).encode(
        x='sample:N', y=metric + ':Q')
    st.altair_chart((points + error + mean).properties(height=320),
                    width='stretch')
    st.caption('Серые точки — спектры (наведите — имя файла); синее — '
               'среднее ± SD.')


def show_raman_fit(raman, curves):
    """Подгонка выбранного спектра."""
    name = st.selectbox('Подгонка спектра', list(curves))
    row = raman[raman['name'] == name].iloc[0]
    curve = curves[name]
    base_names = ['спектр', 'сумма', 'фон']
    peak_names = []
    for curve_name in curve['curve'].unique():
        if curve_name not in base_names:
            peak_names.append(curve_name)
    colors = ['#5f6368', '#d93025', '#bdc1c6']
    colors += CURVE_COLORS[:len(peak_names)]
    order = st.radio('Порядок', ['1-й порядок', '2-й порядок'],
                     horizontal=True, label_visibility='collapsed')
    chart = alt.Chart(curve[curve['order'] == order]).mark_line().encode(
        x=alt.X('x:Q', title='рамановский сдвиг, см⁻¹',
                scale=alt.Scale(zero=False)),
        y=alt.Y('y:Q', title='интенсивность, отн. ед.'),
        color=alt.Color('curve:N',
                        scale=alt.Scale(domain=base_names + peak_names,
                                        range=colors),
                        legend=alt.Legend(title=None, orient='top')),
        strokeWidth=alt.condition(alt.datum.curve == 'спектр',
                                  alt.value(1), alt.value(1.8)),
        tooltip=['curve', alt.Tooltip('x:Q', format='.0f'),
                 alt.Tooltip('y:Q', format='.1f')])
    st.altair_chart(chart.properties(height=300).interactive(),
                    width='stretch')
    st.caption('I_D/I_G = %.2f · модель: %s · χ²r = %.1f · сдвиг нуля '
               '%+.2f см⁻¹' % (row.get('ID_IG', np.nan),
                               row.get('model', ''),
                               row.get('chi2r_1', np.nan),
                               row.get('zero_shift', np.nan)))
    if isinstance(row.get('warnings'), str) and row['warnings']:
        st.caption('⚠ ' + row['warnings'])


def show_raman_tab(raman, curves):
    """Вкладка «КР-спектры»."""
    if raman.empty:
        st.info('Нет спектров в выбранной папке.')
        return
    metrics = []
    for metric in ['ID_IG', 'AD_AG', 'AD3_AG', 'I2D_IG', 'I2D_ID', 'G_pos',
                   'G_fwhm']:
        if metric in raman:
            metrics.append(metric)
    rows = []
    for sample, group in raman.groupby('sample'):
        row = {'образец': sample,
               'точек': int(group[metrics[0]].notna().sum())}
        for metric in metrics:
            label, fmt = METRICS[metric]
            row[label] = format_mean_sd(group[metric], fmt)
        rows.append(row)
    st.markdown('#### По образцам (среднее ± SD по точкам)')
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')

    left, right = st.columns([2, 3])
    with left:
        show_raman_points(raman)
    with right:
        show_raman_fit(raman, curves)

    with st.expander('Все спектры — таблица'):
        columns = ['name', 'sample']
        config = {'name': 'файл', 'sample': 'образец', 'model': 'модель',
                  'warnings': 'предупреждения',
                  'chi2r_1': st.column_config.NumberColumn('χ²r',
                                                           format='%.1f')}
        for metric, (label, fmt) in METRICS.items():
            if metric in raman:
                columns.append(metric)
                config[metric] = st.column_config.NumberColumn(label,
                                                               format=fmt)
        for column in ['model', 'chi2r_1', 'warnings']:
            if column in raman:
                columns.append(column)
        st.dataframe(raman[columns], hide_index=True, column_config=config,
                     width='stretch')
        st.download_button('Скачать CSV',
                           raman.to_csv(index=False).encode('utf-8-sig'),
                           'raman_results.csv', 'text/csv')


def show_histograms(kept):
    """Распределения диаметров по образцам."""
    chart = alt.Chart(kept).transform_bin(
        'bin', 'dj', bin=alt.Bin(step=4, extent=[0, 100])
    ).transform_aggregate(
        n='count()', groupby=['sample', 'bin']
    ).transform_joinaggregate(
        total='sum(n)', groupby=['sample']
    ).transform_calculate(
        share='datum.n / datum.total'
    ).mark_line(interpolate='step-after', strokeWidth=2).encode(
        x=alt.X('bin:Q', title='диаметр D₂, нм',
                scale=alt.Scale(domain=[0, 100])),
        y=alt.Y('share:Q', title='доля сечений', axis=alt.Axis(format='%')),
        color=alt.Color('sample:N', title='образец',
                        legend=alt.Legend(orient='top')),
        tooltip=['sample', alt.Tooltip('bin:Q', title='от, нм'),
                 alt.Tooltip('share:Q', format='.1%')])
    st.altair_chart(chart.properties(height=300), width='stretch')


def show_comparison(kept, samples):
    """Разность медиан двух образцов и её интервал."""
    if len(samples) < 2:
        return
    first = st.selectbox('Сравнить', samples, index=0)
    second = st.selectbox('с', samples, index=1)
    if first == second:
        return
    part_1 = kept[kept['sample'] == first][['frame', 'dj']]
    part_2 = kept[kept['sample'] == second][['frame', 'dj']]
    diff = get_boot_diff(part_1, part_2)
    low, high = np.percentile(diff, [2.5, 97.5])
    delta = part_2.dj.median() - part_1.dj.median()
    st.metric('Δ медиан (' + second + ' − ' + first + ')',
              '%+.1f нм' % delta)
    if low < 0 < high:
        verdict = '**не значимо** (ДИ содержит 0)'
    else:
        verdict = '**различие значимо**'
    st.markdown('95 %% ДИ **[%+.1f; %+.1f]** нм — ' % (low, high) + verdict)
    st.caption('Иерархический бутстреп (кадры → сечения), %d повторов. '
               'Кадров: %d и %d; при 2–3 кадрах интервал широкий.'
               % (N_BOOT, part_1.frame.nunique(), part_2.frame.nunique()))


def show_frame(sections, frames):
    """Снимок с отмеченными сечениями."""
    labels = dict(zip(frames['file'], frames['sample']))
    selected = st.selectbox('Кадр', list(frames['file']),
                            format_func=lambda f: f + '  (' + labels[f]
                            + ')')
    path = frames.loc[frames['file'] == selected, 'path'].iloc[0]
    img = load_frame(path, os.path.getmtime(path))
    frame = sections[sections.path == path]
    kept = frame[frame.keep]
    rejected = frame[~frame.keep]
    fig, ax = plt.subplots(figsize=(10, 6.6), dpi=110)
    ax.imshow(img, cmap='gray')
    ax.scatter(rejected.cx, rejected.cy, marker='x', s=12, color='#ff6b6b',
               lw=1, label='отброшено (' + str(len(rejected)) + ')')
    points = ax.scatter(kept.cx, kept.cy, c=kept.dj, cmap='viridis',
                        vmin=10, vmax=70, s=34, edgecolor='w', lw=0.5,
                        label='отобрано (' + str(len(kept)) + ')')
    colorbar = fig.colorbar(points, ax=ax, fraction=0.025, pad=0.01)
    colorbar.set_label('диаметр D₂, нм')
    ax.set_axis_off()
    ax.legend(loc='lower right', fontsize=8, framealpha=0.85)
    fig.tight_layout(pad=0.3)
    st.pyplot(fig, width='stretch')
    plt.close(fig)
    st.caption('Медиана %.1f нм. Точка — центр участка оси трубки, цвет — '
               'диаметр; крестик — участок, не прошедший отбор. Подробная '
               'картинка с отрезками: scripts/sem_detected.py.'
               % kept.dj.median())


def show_sem_tab(sections, frames):
    """Вкладка «СЭМ-снимки»."""
    if sections.empty:
        st.info('Нет снимков с заданным образцом в выбранной папке.')
        return
    kept = sections[sections.keep]
    by_sample = summarize_by_sample(kept)
    st.markdown('#### Диаметр D₂ (Jackman) по образцам')
    columns = st.columns(len(by_sample))
    for column, row in zip(columns, by_sample.to_dict('records')):
        text = ('IQR %.0f–%.0f нм · %d кадр. · %d сеч.'
                % (row['q25'], row['q75'], row['frames'], row['n']))
        column.metric('образец ' + row['sample'], '%.1f нм' % row['median'],
                      help=text)
        column.caption(text)

    left, right = st.columns([3, 2])
    with left:
        show_histograms(kept)
    with right:
        show_comparison(kept, list(by_sample['sample']))

    with st.expander('По кадрам'):
        by_frame = kept.groupby(['sample', 'frame']).dj.agg(
            n='size', median='median',
            q25=lambda s: s.quantile(0.25),
            q75=lambda s: s.quantile(0.75)).reset_index()
        config = {'sample': 'образец', 'frame': 'кадр', 'n': 'сечений'}
        for column in ['median', 'q25', 'q75']:
            config[column] = st.column_config.NumberColumn(column,
                                                           format='%.1f')
        st.dataframe(by_frame, hide_index=True, width='stretch',
                     column_config=config)
        data = kept.drop(columns=['path']).to_csv(index=False)
        st.download_button('Скачать все отобранные сечения (CSV)',
                           data.encode('utf-8-sig'), 'sem_sections.csv',
                           'text/csv')

    st.markdown('#### Что программа нашла на снимке')
    show_frame(sections, frames)


def show_config_tab(rules, regimes):
    """Вкладка «Образцы и режимы»: правка и сохранение настроек."""
    st.markdown('Какой файл к какому образцу относится и параметры режима '
                'каждого образца. После «Сохранить» всё пересчитается.')
    left, right = st.columns(2)
    with left:
        st.markdown('**СЭМ** — номер снимка (5 цифр в конце имени файла)')
        sem_rules = st.data_editor(
            pd.DataFrame(rules['sem'], columns=['first', 'last', 'sample']),
            num_rows='dynamic', key='edit_sem', width='stretch',
            hide_index=True,
            column_config={
                'first': st.column_config.NumberColumn('от', format='%d'),
                'last': st.column_config.NumberColumn('до', format='%d'),
                'sample': 'образец'})
    with right:
        st.markdown('**КР** — начало имени файла до «-номер точки»')
        raman_rules = st.data_editor(
            pd.DataFrame(rules['raman'], columns=['prefix', 'sample']),
            num_rows='dynamic', key='edit_raman', width='stretch',
            hide_index=True,
            column_config={'prefix': 'префикс', 'sample': 'образец'})
    st.markdown('**Параметры режимов** — пустая ячейка = неизвестно; новые '
                'столбцы можно добавить в data/regimes.csv')
    config = {}
    for column in regimes.columns:
        label = REGIME_LABELS.get(column, column)
        if column in ('sample', 'date', 'note'):
            config[column] = label
        else:
            config[column] = st.column_config.NumberColumn(label,
                                                           format='%g')
    edited = st.data_editor(regimes, num_rows='dynamic', key='edit_regimes',
                            width='stretch', hide_index=True,
                            column_config=config)
    if st.button('Сохранить', type='primary'):
        save_samples({
            'sem': sem_rules.dropna(how='all').to_dict('records'),
            'raman': raman_rules.dropna(how='all').to_dict('records'),
        })
        save_regimes(edited)
        st.toast('Сохранено')
        st.rerun()


def show_sidebar():
    """Боковая панель: папки и параметры обработки."""
    with st.sidebar:
        st.header('Данные')
        settings = {
            'raman_folder': st.text_input('Папка КР-спектров',
                                          'data/raman_2026-11-02'),
            'sem_folder': st.text_input('Папка СЭМ-снимков', 'data'),
        }
        with st.expander('Параметры КР'):
            laser = st.selectbox('Лазер', list(LASERS),
                                 help='В данных 02.11 не указан (по оси '
                                      '514–532 нм); на отношения не влияет')
            settings['laser'] = LASERS[laser]
            zero = st.radio('Ноль по лазерной линии', list(ZERO_SHAPES))
            settings['zero'] = ZERO_SHAPES[zero]
            bg = st.radio('Фон', list(BACKGROUNDS))
            settings['bg'] = BACKGROUNDS[bg]
            settings['try_d4'] = st.checkbox('Проверять полосу D4 по BIC',
                                             True)
        with st.expander('Параметры СЭМ'):
            settings['mag'] = st.text_input('Увеличение (в имени файла)',
                                            '50000X')
            settings['elong'] = st.number_input(
                'Отбор: участок ≥ … диаметров', 1.0, 6.0, 2.0, 0.5,
                help='2 — проверено по ручному эталону 13135 и 13140')
        st.caption('Расчёты кэшируются: повторный запуск мгновенный.')
    return settings


def main():
    rules = load_samples()
    regimes = load_regimes()
    settings = show_sidebar()
    st.title('КР и СЭМ многостенных УНТ')

    frames = list_frames(settings['sem_folder'], rules, settings['mag'])
    unknown = frames[frames['sample'].isna()]
    frames = frames.dropna(subset=['sample'])
    with st.spinner('Считаю КР…'):
        raman, curves = run_raman(settings['raman_folder'], rules,
                                  settings['laser'], settings['zero'],
                                  settings['bg'], settings['try_d4'])
    with st.spinner('Считаю СЭМ: ' + str(len(frames))
                    + ' кадров (~5 с на новый кадр)…'):
        sections = run_sem(frames, settings['elong'])

    known = set(regimes['sample'].astype(str))
    for rule in rules['raman'] + rules['sem']:
        known.add(str(rule['sample']))
    found = set(frames['sample'])
    if len(raman):
        found |= set(raman['sample'])
    found = sorted(found)
    default = [sample for sample in found if sample in known] or found
    with st.sidebar:
        shown = st.multiselect('Образцы', found, default=default,
                               help='По умолчанию — образцы, заданные во '
                                    'вкладке «Образцы и режимы»')
    if len(raman):
        raman = raman[raman['sample'].isin(shown)]
    if len(sections):
        sections = sections[sections['sample'].isin(shown)]
    frames = frames[frames['sample'].isin(shown)]
    if len(unknown):
        st.info('Снимки без образца пропущены: '
                + ', '.join(unknown['file'])
                + ' — задайте во вкладке «Образцы и режимы».')
    st.caption('КР: %d спектров из «%s» · СЭМ: %d кадров из «%s» · '
               'образцы: %s' % (len(raman), settings['raman_folder'],
                                len(frames), settings['sem_folder'],
                                ', '.join(shown)))

    tabs = st.tabs(['Сводка', 'КР-спектры', 'СЭМ-снимки',
                    'Образцы и режимы'])
    with tabs[0]:
        show_summary_tab(raman, sections, regimes)
    with tabs[1]:
        show_raman_tab(raman, curves)
    with tabs[2]:
        show_sem_tab(sections, frames)
    with tabs[3]:
        show_config_tab(rules, regimes)


main()
