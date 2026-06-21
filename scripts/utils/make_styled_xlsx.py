#!/usr/bin/env python3
import pandas as pd
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side, NamedStyle
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.formatting.rule import ColorScaleRule

ROOT = Path(__file__).parent
# Preferred source with all four methods present
CSV_PATH = ROOT / '' / 'tox21_4way_comparison_data.csv'
OUT_XLSX = ROOT / 'tox21_comparison_styled.xlsx'

# Colors
KAN_COLOR     = 'FFF94144'  # red-ish for Sparse Modality KAN
DEEPTOX_COLOR = 'FFF4A261'  # warm orange
AMAZIZ_COLOR  = 'FF2A9D8F'  # teal
HEADER_COLOR  = 'FF264653'  # dark blue

if not CSV_PATH.exists():
    raise SystemExit(f'Source not found: {CSV_PATH}')

four = pd.read_csv(CSV_PATH)

# Canonicalize assay names (fix mislabeled SR assays)
rename_map = {
    'NR.ARE': 'SR.ARE',
    'NR.ATAD5': 'SR.ATAD5',
}
four['Assay'] = four['Assay'].replace(rename_map)

required_cols = {'Assay', 'Our_Method', 'AMAZIZ', 'DeepTox_Researchers'}
if not required_cols.issubset(four.columns):
    missing = required_cols - set(four.columns)
    raise SystemExit(f'Missing columns in source: {missing}')

# Build a tidy frame for three methods only (display label mapping)
tight = four[['Assay', 'Our_Method', 'AMAZIZ', 'DeepTox_Researchers']].rename(
    columns={
        'Our_Method': 'Sparse Modality KAN',
        'DeepTox_Researchers': 'DeepTox'
    }
)

# Define category membership explicitly (7 NR, 5 SR)
NR_ASSAYS = {'NR.AhR','NR.AR','NR.AR.LBD','NR.ER','NR.ER.LBD','NR.PPARg','NR.Aromatase'}
SR_ASSAYS = {'SR.ARE','SR.ATAD5','SR.HSE','SR.MMP','SR.p53'}

# Compute aggregates per method
def compute_aggregates(frame):
    all_cols = ['Sparse Modality KAN','DeepTox','AMAZIZ']
    # Overall mean across all 12 assays
    overall = pd.DataFrame({'Assay':['AUC_Overall']})
    overall[all_cols] = frame[all_cols].mean().to_frame().T.values

    # Category means
    nr = frame[frame['Assay'].isin(NR_ASSAYS)]
    sr = frame[frame['Assay'].isin(SR_ASSAYS)]
    nr_row = pd.DataFrame({'Assay':['NR_Category']})
    nr_row[all_cols] = nr[all_cols].mean().to_frame().T.values
    sr_row = pd.DataFrame({'Assay':['SR_Category']})
    sr_row[all_cols] = sr[all_cols].mean().to_frame().T.values
    return pd.concat([overall, nr_row, sr_row], ignore_index=True)

aggregates = compute_aggregates(tight)

# Assemble final order: aggregates first, then assays in a consistent order
ASSAY_ORDER = [
    'NR.AhR','NR.AR','NR.AR.LBD','NR.ER','NR.ER.LBD','NR.PPARg','NR.Aromatase',
    'SR.ARE','SR.ATAD5','SR.HSE','SR.MMP','SR.p53'
]

ordered_assays = tight.set_index('Assay').reindex(ASSAY_ORDER).reset_index()
final_tbl = pd.concat([aggregates, ordered_assays], ignore_index=True)

# Build wide with methods as rows and metrics as columns (like the screenshot)
wide = final_tbl.set_index('Assay').T
wide.index.name = 'Method'

# Create workbook
wb = Workbook()
ws = wb.active
ws.title = 'Comparison'

# Styles
thin = Side(style='thin', color='FF9AA1A9')
border = Border(left=thin, right=thin, top=thin, bottom=thin)
header_font = Font(bold=True, color='FFFFFFFF')
header_fill = PatternFill('solid', fgColor=HEADER_COLOR)
center = Alignment(horizontal='center', vertical='center')
num_style = NamedStyle(name='num3')
num_style.number_format = '0.000'

# Write DataFrame to sheet
rows = list(dataframe_to_rows(wide.reset_index(), index=False, header=True))
for r_idx, row in enumerate(rows, 1):
    for c_idx, val in enumerate(row, 1):
        cell = ws.cell(row=r_idx, column=c_idx, value=val)
        cell.alignment = center
        cell.border = border
        if r_idx == 1:  # header
            cell.font = header_font
            cell.fill = header_fill
        else:
            if c_idx > 1:  # numeric body
                cell.style = num_style

# Row coloring based on label
# Find row indices for each method
label_col = 1
for r in range(2, ws.max_row+1):
    label = ws.cell(row=r, column=label_col).value
    if str(label).lower().startswith('sparse modality kan'):
        fill = PatternFill('solid', fgColor=KAN_COLOR)
    elif str(label).lower().startswith('deeptox'):
        fill = PatternFill('solid', fgColor=DEEPTOX_COLOR)
    elif str(label).lower().startswith('amaziz'):
        fill = PatternFill('solid', fgColor=AMAZIZ_COLOR)
    else:
        fill = None
    if fill:
        for c in range(1, ws.max_column+1):
            ws.cell(row=r, column=c).fill = fill

# Autosize columns
for col in range(1, ws.max_column+1):
    maxlen = 0
    for r in range(1, ws.max_row+1):
        v = ws.cell(row=r, column=col).value
        maxlen = max(maxlen, len(str(v)) if v is not None else 0)
    ws.column_dimensions[chr(64+col)].width = min(maxlen + 2, 32)

# Conditional formatting: highlight higher value per column using a 3-color scale
for col in range(2, ws.max_column+1):
    col_letter = chr(64+col)
    rule = ColorScaleRule(start_type='min', start_color='FFFFE6E6',
                          mid_type='percentile', mid_value=50, mid_color='FFFFF2CC',
                          end_type='max', end_color='FFE2F0D9')
    ws.conditional_formatting.add(f'{col_letter}2:{col_letter}{ws.max_row}', rule)

wb.save(OUT_XLSX)
print(f'✅ Wrote styled workbook: {OUT_XLSX.name}')
