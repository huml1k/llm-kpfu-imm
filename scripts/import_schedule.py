"""Import the supplied IMM layout, preserving source cells and week markings."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from openpyxl import load_workbook

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("workbook", type=Path)
parser.add_argument("--date", required=True, help="ISO snapshot date")
args = parser.parse_args()
sheet = load_workbook(args.workbook, data_only=True).worksheets[0]
if "ИНСТИТУТ МАТЕМАТИКИ" not in str(sheet["X8"].value) or not sheet["C15"].value:
    parser.error("Этот импортёр рассчитан на приложенный шаблон ИММ")
groups = {}
for cell in sheet[15]:
    match = re.match(r"\s*(\d{2}-\d{3})", str(cell.value))
    if match:
        groups[cell.column] = match[1]
merged = {}
for area in sheet.merged_cells.ranges:
    for row in range(area.min_row, area.max_row + 1):
        for col in range(area.min_col, area.max_col + 1):
            merged[row, col] = (area.min_row, area.min_col)
courses = {
    group: int(str(sheet.cell(*merged.get((13, col), (13, col))).value).strip()[0])
    if col < 39 else (1 if col < 43 else 2)
    for col, group in groups.items()
}
entries = []
seen = set()
day = ""
slot = ""
for row in range(17, 95):
    if sheet.cell(row, 1).value:
        day = sheet.cell(row, 1).value.strip().lower()
        slot = ""
    if sheet.cell(row, 2).value:
        slot = sheet.cell(row, 2).value.strip()
    if not slot:
        continue
    for col, group in groups.items():
        cell = sheet.cell(*merged.get((row, col), (row, col)))
        key = (group, day, slot, cell.coordinate)
        if cell.value and str(cell.value).strip() and key not in seen:
            seen.add(key)
            entries.append(dict(group=group, day=day, time=slot,
                                text=cell.value.strip(), cell=cell.coordinate))
result = dict(file=args.workbook.name, sheet=sheet.title,
              institute=sheet["X8"].value.strip(), semester=sheet["X10"].value.strip(),
              snapshot=args.date, sha256=hashlib.sha256(args.workbook.read_bytes()).hexdigest(),
              groups=courses, entries=entries)
target = Path(__file__).resolve().parents[1] / "data/schedule.json"
target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(f"{len(groups)} групп, {len(entries)} строк расписания")
