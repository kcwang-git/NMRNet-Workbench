from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import posixpath
import re
import zipfile
from xml.etree import ElementTree as ET

from .solvents import (
    CARBON_NMR_HEADER_NAMES,
    PROTON_NMR_HEADER_NAMES,
    SOLVENT_HEADER_NAMES,
    detect_nmr_solvents,
)


REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
MOLECULE_ID_HEADERS = {"id", "mol id", "molid", "分子编号", "编号", "化合物编号"}


class WorkbookReadError(ValueError):
    """Raised when a workbook cannot be read as an OOXML spreadsheet."""


@dataclass(frozen=True)
class MoleculeRecord:
    molecule_id: str
    mol_block: str | None
    smiles: str | None
    solvent: str | None
    proton_solvent: str | None
    carbon_solvent: str | None
    sheet_name: str
    source_row: int
    proton_nmr: str | None = None
    carbon_nmr: str | None = None


def _column_number(cell_ref: str) -> int:
    match = re.match(r"([A-Za-z]+)", cell_ref)
    if not match:
        raise WorkbookReadError(f"Invalid cell reference: {cell_ref!r}")
    value = 0
    for char in match.group(1).upper():
        value = value * 26 + ord(char) - 64
    return value


def _cell_text(cell: ET.Element, shared_strings: list[str]) -> str:
    cell_type = cell.get("t")
    if cell_type == "inlineStr":
        inline = cell.find(f"{{{SHEET_NS}}}is")
        return "" if inline is None else "".join(inline.itertext())

    value_node = cell.find(f"{{{SHEET_NS}}}v")
    if value_node is None or value_node.text is None:
        return ""
    value = value_node.text
    if cell_type == "s":
        try:
            return shared_strings[int(value)]
        except (ValueError, IndexError) as exc:
            raise WorkbookReadError(f"Invalid shared string index: {value!r}") from exc
    return value


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    try:
        root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    return ["".join(item.itertext()) for item in root.findall(f"{{{SHEET_NS}}}si")]


def _sheet_targets(archive: zipfile.ZipFile) -> list[tuple[str, str]]:
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    rel_targets = {
        rel.get("Id"): rel.get("Target")
        for rel in relationships.findall(f"{{{PKG_REL_NS}}}Relationship")
    }

    result: list[tuple[str, str]] = []
    sheets = workbook.find(f"{{{SHEET_NS}}}sheets")
    if sheets is None:
        return result
    for sheet in sheets:
        rel_id = sheet.get(f"{{{REL_NS}}}id")
        target = rel_targets.get(rel_id or "")
        if not target:
            continue
        path = posixpath.normpath(posixpath.join("xl", target))
        result.append((sheet.get("name", path), path))
    return result


def _sheet_rows(
    archive: zipfile.ZipFile, sheet_path: str, shared_strings: list[str]
) -> list[tuple[int, dict[int, str]]]:
    root = ET.fromstring(archive.read(sheet_path))
    data = root.find(f"{{{SHEET_NS}}}sheetData")
    if data is None:
        return []

    rows: list[tuple[int, dict[int, str]]] = []
    for row in data.findall(f"{{{SHEET_NS}}}row"):
        row_number = int(row.get("r", "0"))
        values: dict[int, str] = {}
        for cell in row.findall(f"{{{SHEET_NS}}}c"):
            ref = cell.get("r", "")
            values[_column_number(ref)] = _cell_text(cell, shared_strings)
        rows.append((row_number, values))
    return rows


def _header_key(value: str) -> str:
    return re.sub(r"[\s_\-]+", "", value).strip().lower()


def _find_column(headers: dict[int, str], names: set[str]) -> int | None:
    normalized = {_header_key(name) for name in names}
    for column, value in headers.items():
        if _header_key(value) in normalized:
            return column
    return None


def read_molecule_records(workbook_path: str | Path) -> list[MoleculeRecord]:
    """Read molecule identifiers, MOL blocks and SMILES from an XLSX workbook.

    The molecule identifier is always read from the worksheet's explicit
    identifier column (normally ``编号``).  It is not inferred from the row
    position or from an ``a/b/c`` sequence because literature workbooks may use
    non-sequential suffixes, repeated letters, Roman numerals or parentheses.

    The file extension is not trusted. This supports OOXML workbooks even when a
    file was incorrectly named with an ``.xls`` extension, as in the supplied
    reference data. True legacy binary XLS files must first be converted to XLSX.
    """

    path = Path(workbook_path)
    if not path.is_file():
        raise WorkbookReadError(f"Workbook does not exist: {path}")
    if not zipfile.is_zipfile(path):
        raise WorkbookReadError(
            f"{path.name} is a legacy binary XLS file. Convert it to XLSX first."
        )

    try:
        with zipfile.ZipFile(path) as archive:
            shared_strings = _shared_strings(archive)
            sheets = _sheet_targets(archive)
            for sheet_name, sheet_path in sheets:
                rows = _sheet_rows(archive, sheet_path, shared_strings)
                if not rows:
                    continue
                headers = rows[0][1]
                mol_column = _find_column(headers, {"mol", "molfile", "mol block"})
                smiles_column = _find_column(headers, {"smile", "smiles"})
                if mol_column is None and smiles_column is None:
                    continue
                id_column = _find_column(headers, MOLECULE_ID_HEADERS)
                if id_column is None:
                    raise WorkbookReadError(
                        f"Worksheet {sheet_name!r} contains MOL/SMILES data but has no 编号 column."
                    )
                solvent_column = _find_column(headers, SOLVENT_HEADER_NAMES)
                proton_nmr_column = _find_column(headers, PROTON_NMR_HEADER_NAMES)
                carbon_nmr_column = _find_column(headers, CARBON_NMR_HEADER_NAMES)

                records: list[MoleculeRecord] = []
                first_row_by_id: dict[str, int] = {}
                for row_number, values in rows[1:]:
                    mol_block = values.get(mol_column, "").rstrip() if mol_column else ""
                    smiles = values.get(smiles_column, "").strip() if smiles_column else ""
                    molecule_id = values.get(id_column, "").strip()
                    if not molecule_id:
                        if mol_block or smiles:
                            raise WorkbookReadError(
                                f"Worksheet {sheet_name!r} row {row_number} contains molecular "
                                "data but its 编号 cell is blank."
                            )
                        continue
                    previous_row = first_row_by_id.get(molecule_id)
                    if previous_row is not None:
                        raise WorkbookReadError(
                            f"Worksheet {sheet_name!r} has duplicate 编号 {molecule_id!r} "
                            f"in rows {previous_row} and {row_number}."
                        )
                    first_row_by_id[molecule_id] = row_number
                    proton_nmr = values.get(proton_nmr_column, "") if proton_nmr_column else ""
                    carbon_nmr = values.get(carbon_nmr_column, "") if carbon_nmr_column else ""
                    solvent, proton_solvent, carbon_solvent = detect_nmr_solvents(
                        values.get(solvent_column, "") if solvent_column else "",
                        proton_nmr, carbon_nmr,
                    )
                    records.append(
                        MoleculeRecord(
                            molecule_id=molecule_id,
                            mol_block=mol_block or None,
                            smiles=smiles or None,
                            solvent=solvent,
                            proton_solvent=proton_solvent,
                            carbon_solvent=carbon_solvent,
                            sheet_name=sheet_name,
                            source_row=row_number,
                            proton_nmr=proton_nmr or None,
                            carbon_nmr=carbon_nmr or None,
                        )
                    )
                if records:
                    return records
    except (KeyError, ET.ParseError, zipfile.BadZipFile) as exc:
        raise WorkbookReadError(f"Cannot read workbook {path.name}: {exc}") from exc

    raise WorkbookReadError(
        f"No worksheet containing a MOL or SMILES column was found in {path.name}."
    )

