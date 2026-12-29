"""LaTeX tables of the CMIP6 and CMIP7 multi-model mean and range (scripts 19 and 22)."""

VARIABLES = ['total', 'co2', 'non-co2']
CMIP6_SCENARIOS = {
    'ssp119': 'SSP1-1.9', 'ssp126': 'SSP1-2.6', 'ssp434': 'SSP4-3.4', 'ssp534-over': 'SSP5-3.4-OS',
    'ssp245': 'SSP2-4.5', 'ssp460': 'SSP4-6.0', 'ssp370': 'SSP3-7.0', 'ssp585': 'SSP5-8.5',
}
CMIP7_SCENARIOS = {
    'vl-cf': 'VL-CF', 'scen7-vl': 'VL', 'SSP2-com-CMIP7': 'SSP2-com', 'scen7-hl': 'HL', 'scen7-m': 'M',
    'scen7-h': 'H',
}


def latex_number(x):
    """Two decimals, with a proper minus sign and no negative zero."""
    text = f'{x:.2f}'
    if text.startswith('-'):
        return text[1:] if float(text) == 0 else '$-$' + text[1:]
    return text


def latex_row(label, values):
    """values: (mean, min, max) for total, CO2 and non-CO2. Ranges that go below zero are written 'a to b'."""
    cells = []
    for mean, low, high in values:
        low, high = latex_number(low), latex_number(high)
        separator = ' to ' if low.startswith('$') else '--'
        cells.append(f'{latex_number(mean)} ({low}{separator}{high})')
    return f'       {label} & ' + ' & '.join(cells) + r' \\'


def table_values(df_summary, scenario):
    rows = df_summary[df_summary['scenario'] == scenario].set_index('variable')
    return [tuple(rows.loc[v, ['mean', 'min', 'max']]) for v in VARIABLES]


def latex_table(df_cmip6, df_cmip7, cmip7_2014, heading, caption, label):
    """df_cmip6, df_cmip7: summary tables (historical and 2100). cmip7_2014: (mean, min, max) per variable."""
    lines = [
        r'\begin{table}',
        r'    \centering',
        r'    \begin{tabular}{c|ccc}',
        rf'        & \multicolumn{{3}}{{c}}{{{heading}}}  \\',
        r'       Scenario & Total & CO$_2$ & Non-CO$_2$ \\',
        r'       \midrule',
        latex_row('CMIP6 historical (2014)', table_values(df_cmip6, 'historical')),
    ]
    lines += [
        latex_row(f'{name} (2100)', table_values(df_cmip6, scenario)) for scenario, name in CMIP6_SCENARIOS.items()
        if scenario in set(df_cmip6['scenario'])
    ]
    lines += [
        r'       \midrule',
        latex_row('CMIP7 historical (2014)', cmip7_2014),
        latex_row('CMIP7 historical (2021)', table_values(df_cmip7, 'historical')),
    ]
    lines += [
        latex_row(f'{name} (2100)', table_values(df_cmip7, scenario)) for scenario, name in CMIP7_SCENARIOS.items()
        if scenario in set(df_cmip7['scenario'])
    ]
    lines += [
        r'    \end{tabular}',
        rf'    \caption{{{caption}}}',
        rf'    \label{{{label}}}',
        r'\end{table}',
    ]
    return '\n'.join(lines) + '\n'
