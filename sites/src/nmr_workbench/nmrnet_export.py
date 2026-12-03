"""Build an XLSX download in the model environment, which includes openpyxl."""

import json
import sys

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell


def append(sheet, cells):
    row = []
    for value in cells:
        if isinstance(value, str) and value.startswith("="):
            cell = WriteOnlyCell(sheet, value=value)
            cell.data_type = "s"
            row.append(cell)
        else:
            row.append(value)
    sheet.append(row)


def export(data, output):
    book = Workbook(write_only=True)
    summary = book.create_sheet("分子汇总")
    summary.append(("文献编号", "分子编号", "¹H 原子数", "¹³C 原子数", "¹H 溶剂", "¹³C 溶剂", "模型", "预测完成时间 (UTC)"))
    details = book.create_sheet("逐原子预测")
    details.append(("文献编号", "分子编号", "原子编号", "核种", "化学位移 (ppm)", "原 MOL 原子", "氢相连原子"))
    for result in data:
        key = (result["ref_id"], result["molecule_id"])
        append(summary, (*key, result["counts"]["1H"], result["counts"]["13C"], result["proton_solvent"],
                         result["carbon_solvent"], result["model"]["name"], result["finished_at"]))
        for row in result["predictions"]:
            append(details, (*key, row["atom_index"], row["nucleus"], row["shift_ppm"],
                             row["original_atom_index"], row["hydrogen_parent_original_atom_index"]))
    book.save(output)


if __name__ == "__main__":
    export(json.load(sys.stdin), sys.stdout.buffer)
