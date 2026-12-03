from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nmr_workbench.importer import import_workbook  # noqa: E402
from nmr_workbench.scanner import scan_data_root  # noqa: E402
from nmr_workbench.solvents import (  # noqa: E402
    detect_nmr_solvents,
    detect_solvent,
    extract_solvents,
    normalize_solvent_value,
)
from nmr_workbench.storage import (  # noqa: E402
    connect,
    database_path,
    list_literature,
    list_tasks,
    replace_literature,
)
from nmr_workbench.xlsx_reader import read_molecule_records  # noqa: E402


DATA_ROOT = PROJECT_ROOT.parent / "data"
MINIMAL_MOL = "test\n  test\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n"


def _column_letters(number: int) -> str:
    result = ""
    while number:
        number, remainder = divmod(number - 1, 26)
        result = chr(65 + remainder) + result
    return result


def _inline_cell(reference: str, value: str) -> str:
    return (
        f'<c r="{reference}" t="inlineStr"><is>'
        f'<t xml:space="preserve">{escape(value)}</t></is></c>'
    )


def make_workbook(path: Path, headers: list[str], rows: list[list[str]]) -> None:
    """Create a minimal OOXML workbook understood by xlsx_reader."""

    row_xml: list[str] = []
    for row_index, values in enumerate([headers, *rows], start=1):
        cells = "".join(
            _inline_cell(f"{_column_letters(column_index)}{row_index}", value)
            for column_index, value in enumerate(values, start=1)
        )
        row_xml.append(f'<row r="{row_index}">{cells}</row>')

    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    relationships_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/></Relationships>'
    )
    worksheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(row_xml)}</sheetData></worksheet>'
    )

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/workbook.xml", workbook_xml)
        archive.writestr("xl/_rels/workbook.xml.rels", relationships_xml)
        archive.writestr("xl/worksheets/sheet1.xml", worksheet_xml)


class SolventNormalizationTests(unittest.TestCase):
    def test_proton_and_carbon_solvents_keep_their_nucleus_mapping(self) -> None:
        self.assertEqual(
            detect_nmr_solvents(
                None,
                "1H NMR (400 MHz, CDCl3)",
                "13C NMR (101 MHz, DMSO-d6)",
            ),
            ("CDCl3; DMSO-d6", "CDCl3", "DMSO-d6"),
        )
        self.assertEqual(
            detect_nmr_solvents("DMSO-d6", "1H NMR (CDCl3)", "13C NMR (CDCl3)"),
            ("DMSO-d6", "DMSO-d6", "DMSO-d6"),
        )

    def test_known_alias_names_are_normalized(self) -> None:
        cases = {
            "[D6] DMSO": "DMSO-d6",
            "[D6]DMSO": "DMSO-d6",
            "DMSO-d6": "DMSO-d6",
            "DMSO": "DMSO-d6",
            "DMSO_x0002_d6": "DMSO-d6",
            "DMSO_xfffe_d6": "DMSO-d6",
            "chloroform-d": "CDCl3",
            "CDCl3": "CDCl3",
            "D2O": "D2O",
            "CD3OD": "CD3OD",
            "CD3CN": "CD3CN",
            "acetone-d6": "acetone-d6",
            "DMF-d7": "DMF-d7",
            "THF-d8": "THF-d8",
            "C6D6": "C6D6",
            "CD2Cl2": "CD2Cl2",
            "pyridine-d5": "pyridine-d5",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_solvent_value(raw), expected)

    def test_none_markers_are_treated_as_empty(self) -> None:
        for raw in ("", " ", "-", "none", "无", "未测"):
            with self.subTest(raw=raw):
                self.assertIsNone(normalize_solvent_value(raw))

    def test_multiple_solvents_are_merged_without_duplicates(self) -> None:
        text = (
            "1H NMR (400 MHz, CDCl3) δ 7.30; "
            "13C NMR (101 MHz, DMSO-d6) δ 40.0; "
            "repeat DMSO-d6 and CDCl3"
        )
        self.assertEqual(extract_solvents(text), ["CDCl3", "DMSO-d6"])
        self.assertEqual(
            detect_solvent("", ["1H NMR (CDCl3)", "13C NMR (DMSO-d6); CDCl3"]),
            "CDCl3; DMSO-d6",
        )
        self.assertEqual(
            detect_solvent(None, ["DMSO-d6; DMSO-d6", "13C NMR (DMSO-d6)"]),
            "DMSO-d6",
        )

    def test_independent_solvent_column_takes_priority(self) -> None:
        self.assertEqual(
            detect_solvent("chloroform-d", ["1H NMR (DMSO-d6)"]),
            "CDCl3",
        )
        self.assertEqual(detect_solvent("[D6] DMSO", []), "DMSO-d6")
        self.assertIsNone(detect_solvent("无", ["1H NMR (DMSO-d6)"]))


class WorkbookSolventTests(unittest.TestCase):
    def test_independent_solvent_column_variants_are_read(self) -> None:
        for header in ("溶剂", "Solvent", "Solvent Name", "NMR Solvent", "核磁溶剂"):
            with self.subTest(header=header), TemporaryDirectory() as temporary_directory:
                path = Path(temporary_directory) / "solvent.xlsx"
                make_workbook(
                    path,
                    ["编号", "MOL", header],
                    [["S-1", MINIMAL_MOL, "[D6] DMSO"]],
                )
                records = read_molecule_records(path)
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0].solvent, "DMSO-d6")

    def test_nmr_text_is_used_when_no_solvent_column_exists(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "nmr.xlsx"
            make_workbook(
                path,
                ["编号", "MOL", "1H NMR", "C13 NMR"],
                [[
                    "S-1",
                    MINIMAL_MOL,
                    "1H NMR (400 MHz, CDCl3) δ 7.30",
                    "13C NMR (101 MHz, DMSO-d6) δ 40.0",
                ]],
            )
            records = read_molecule_records(path)
            self.assertEqual(records[0].solvent, "CDCl3; DMSO-d6")
            self.assertEqual(records[0].proton_solvent, "CDCl3")
            self.assertEqual(records[0].carbon_solvent, "DMSO-d6")

    def test_import_items_include_solvent_and_mol_stays_structure_only(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = root / "solvent.xlsx"
            make_workbook(
                path,
                ["编号", "MOL", "H1 NMR", "13C NMR"],
                [[
                    "S-1",
                    MINIMAL_MOL,
                    "1H NMR (400 MHz, chloroform-d) δ 7.30",
                    "13C NMR (101 MHz, DMSO-d6) δ 40.0",
                ]],
            )
            result = import_workbook(path, root / "data", reference_id="S")
            self.assertEqual(result.items[0].solvent, "CDCl3; DMSO-d6")
            self.assertEqual(result.items[0].proton_solvent, "CDCl3")
            self.assertEqual(result.items[0].carbon_solvent, "DMSO-d6")
            mol_text = (root / "data" / "S" / "S-1" / "S-1.mol").read_text(encoding="utf-8")
            self.assertNotIn("DMSO", mol_text)
            self.assertNotIn("CDCl3", mol_text)

    def test_real_workbooks_match_expected_solvent_counts(self) -> None:
        expected = {
            "10/10.xlsx": Counter({"DMSO-d6": 15}),
            "11/11.xlsx": Counter({"DMSO-d6": 14, "CDCl3; DMSO-d6": 2}),
            "12/12.xlsx": Counter({"DMSO-d6": 14, "CDCl3; DMSO-d6": 2}),
            "13/13.xlsx": Counter({"CDCl3": 27, "CDCl3; DMSO-d6": 4, "DMSO-d6": 3}),
            "13s/13s.xlsx": Counter({"DMSO-d6": 12}),
            "14/14.xlsx": Counter({"DMSO-d6": 27, "CDCl3; DMSO-d6": 1}),
        }
        for relative_path, wanted in expected.items():
            path = DATA_ROOT / relative_path
            if not path.is_file():
                self.skipTest("supplied reference workbooks are unavailable")
            with self.subTest(workbook=relative_path):
                records = read_molecule_records(path)
                self.assertEqual(Counter(record.solvent for record in records), wanted)


class StorageSolventTests(unittest.TestCase):
    def test_old_database_is_migrated_without_losing_tasks(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = database_path(root)
            path.parent.mkdir(parents=True)
            connection = sqlite3.connect(path)
            connection.executescript(
                """
                CREATE TABLE literature (
                    ref_id TEXT PRIMARY KEY,
                    folder_path TEXT NOT NULL,
                    workbook_path TEXT,
                    workbook_name TEXT,
                    workbook_sha256 TEXT,
                    status TEXT NOT NULL,
                    message TEXT NOT NULL DEFAULT '',
                    molecule_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE tasks (
                    ref_id TEXT NOT NULL,
                    molecule_id TEXT NOT NULL,
                    source_row INTEGER NOT NULL,
                    smiles TEXT,
                    mol_path TEXT,
                    import_status TEXT NOT NULL,
                    validation_status TEXT NOT NULL,
                    issue TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (ref_id, molecule_id)
                );
                INSERT INTO literature VALUES (
                    '10', '/tmp/10', NULL, NULL, 'hash', 'ready', '', 1, '2026-01-01'
                );
                INSERT INTO tasks VALUES (
                    '10', '10-6a', 2, NULL, '/tmp/10/10-6a/10-6a.mol',
                    'created', 'unverified', '', '2026-01-01'
                );
                """
            )
            connection.commit()
            connection.close()

            tasks = list_tasks(root)
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0]["molecule_id"], "10-6a")
            self.assertIsNone(tasks[0]["solvent"])
            self.assertEqual(list_literature(root)[0]["solvent_checked"], 0)

            with connect(root) as migrated:
                columns = {row[1] for row in migrated.execute("PRAGMA table_info(tasks)")}
                self.assertIn("solvent", columns)
                self.assertIn("proton_solvent", columns)
                self.assertIn("carbon_solvent", columns)
                self.assertIn("nmr_jobs_json", columns)
                replace_literature(
                    migrated,
                    {
                        "ref_id": "10",
                        "folder_path": "/tmp/10",
                        "workbook_path": None,
                        "workbook_name": None,
                        "workbook_sha256": "hash",
                        "status": "ready",
                        "message": "",
                        "molecule_count": 1,
                        "updated_at": "2026-01-02",
                    },
                    [
                        {
                            "ref_id": "10",
                            "molecule_id": "10-6a",
                            "source_row": 2,
                            "smiles": None,
                            "mol_path": "/tmp/10/10-6a/10-6a.mol",
                            "import_status": "created",
                            "validation_status": "unverified",
                            "issue": "",
                            "updated_at": "2026-01-02",
                            "mol2_path": None,
                            "mm_status": "",
                            "mm_message": "",
                            "mm_updated_at": None,
                            "solvent": "CDCl3; DMSO-d6",
                        }
                    ],
                )

            self.assertEqual(list_tasks(root)[0]["solvent"], "CDCl3; DMSO-d6")

    def test_scan_and_api_payload_include_solvent(self) -> None:
        source = DATA_ROOT / "10" / "10.xlsx"
        if not source.is_file():
            self.skipTest("supplied reference workbook is unavailable")

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            folder = root / "10"
            folder.mkdir()
            shutil.copy2(source, folder / "10.xlsx")
            scan_data_root(root)

            tasks = list_tasks(root)
            self.assertEqual(len(tasks), 15)
            self.assertTrue(all(task["solvent"] == "DMSO-d6" for task in tasks))

    def test_frontend_task_row_renders_solvent_in_matching_column(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")
        thead = html.split("<thead>", 1)[1].split("</thead>", 1)[0]
        headers = [
            re.sub(r"<[^>]+>", "", cell).strip()
            for cell in re.findall(r"<th[^>]*>(.*?)</th>", thead, re.S)
        ]
        self.assertIn("溶剂", headers)

        row_body = html.split("function rowFromTask", 1)[1].split("const naturalOrder", 1)[0]
        add_calls = [
            line.strip() for line in row_body.splitlines() if "addCell(row," in line
        ]
        # Task 选择单元格和最后一列状态都由单独的 td 生成。
        self.assertEqual(len(add_calls), len(headers) - 2)
        solvent_cells = [
            index for index, line in enumerate(add_calls) if "solventText" in line
        ]
        self.assertEqual(len(solvent_cells), 1)
        self.assertEqual(solvent_cells[0] + 1, headers.index("溶剂"))
        self.assertIn('protonSolvent===carbonSolvent?protonSolvent', row_body)
        self.assertIn('protonSolvent||"—"', row_body)
        self.assertIn('carbonSolvent||"—"', row_body)

    def test_frontend_hides_downstream_fields_when_mol_import_failed(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")
        row_body = html.split("function rowFromTask", 1)[1].split("const naturalOrder", 1)[0]

        self.assertIn(
            'const importReady=task.import_status!=="failed"&&Boolean(task.mol_path);',
            row_body,
        )
        self.assertIn('checkbox.disabled=!importReady;', row_body)
        self.assertIn('addCell(row,importReady?fileName(task.mol2_path):"");', row_body)
        self.assertIn('addCell(row,importReady?(task.basis||currentOptBasis):""', row_body)
        self.assertIn('const solventText=!importReady?""', row_body)

    def test_frontend_file_columns_show_gjf_and_keep_logs_separate(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")
        row_body = html.split("function rowFromTask", 1)[1].split("const naturalOrder", 1)[0]

        self.assertIn("fileName(task.opt_gjf_path)", row_body)
        self.assertNotIn("const optFileCell=importReady?fileName(task.opt_log_path)", row_body)
        self.assertIn("fileName(nmrJobs[0]?.gjf_path||task.nmr_gjf_path)", row_body)
        self.assertIn("fileName(task.nmr_log_path||task.opt_log_path)", row_body)

        prepare_body = html.split("async function prepareGjf()", 1)[1].split(
            "prepareGjfBtn.addEventListener", 1
        )[0]
        self.assertIn("const tasks=selectedTaskPayload();", prepare_body)
        self.assertIn("body:JSON.stringify({tasks})", prepare_body)

    def test_start_button_becomes_stop_action_while_calculation_is_busy(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")

        self.assertIn("return ' 停止计算';", html)
        self.assertNotIn("return ' 继续计算';", html)
        self.assertIn('id="calcActionShape"', html)
        self.assertIn("calculationBusy?'M6 6h12v12H6z':'M6 4l14 8-14 8z'", html)
        self.assertIn(".op-btn.primary.stop-action,.op-btn.primary.stop-action:hover{color:#dc2626}", html)
        self.assertIn("startCalcBtn.disabled=false;", html)
        self.assertIn("fetch('/api/calculation/stop',{method:'POST'})", html)
        self.assertIn(
            "startCalcBtn.addEventListener('click',()=>calculationBusy?stopCalculation():startCalculation('full'))",
            html,
        )

    def test_batch_checkbox_and_task_number_use_separate_left_aligned_columns(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")

        self.assertIn("grid-template-columns:13px minmax(0,1fr)", html)
        self.assertIn("column-gap:7px", html)
        self.assertIn("visibility:hidden", html)
        self.assertIn("#taskTable.batch-mode .task-check{visibility:visible", html)
        self.assertIn("#page1 td:nth-child(1){text-align:left", html)
        self.assertIn("taskNumber.className='task-number'", html)

    def test_stopped_calculation_uses_distinct_badge_color(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")

        self.assertIn('.badge.stopped{background:#ede9fe;color:#7c3aed}', html)
        self.assertIn('return ["stopped","已停止"]', html)

    def test_monitor_panels_do_not_shrink_or_clip_when_zoomed(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")

        self.assertIn("overflow-y:auto;overflow-x:hidden;scrollbar-gutter:stable", html)
        self.assertIn(".mon-grid>.mon-col:first-child>*{flex-shrink:0}", html)
        self.assertIn("repeat(auto-fit,minmax(180px,1fr))", html)
        self.assertIn("repeat(auto-fit,minmax(240px,1fr))", html)
        self.assertIn('id="computeConfigMessage" hidden', html)

    def test_cpu_metrics_refresh_continuously_without_switch_delay(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")

        self.assertIn("transition:stroke-dashoffset .3s ease-out", html)
        self.assertIn("},750);", html)
        self.assertIn("if(!document.hidden)refreshSystemMetrics();", html)
        self.assertIn("window.addEventListener('focus',refreshSystemMetrics)", html)
        self.assertIn("runMonAnim();refreshSystemMetrics()", html)
        self.assertIn("cpuSampleCacheKey='nmr-cpu-sample-v1'", html)
        self.assertIn("function renderCpuPercent(value)", html)
        self.assertIn("calculation_processes)>0 ? .18 : .4", html)
        self.assertIn('id="gaugeNum">—%</b>', html)

    def test_log_and_terminal_headers_keep_the_same_height(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")

        self.assertIn(".term-bar{display:flex;align-items:center;gap:7px;height:50px;min-height:50px", html)
        self.assertIn(".term-bar>span{flex:1 1 auto;min-width:0", html)
        self.assertIn("text-overflow:ellipsis;white-space:nowrap", html)
        self.assertIn(".terminal-view{position:absolute;inset:0;padding:14px 10px 16px", html)

    def test_terminal_header_is_not_overwritten_by_log_refresh(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")

        self.assertIn("if(activeConsole==='log')consoleTitle.textContent=", html)
        self.assertIn("consoleTitle.textContent='终端';", html)
        self.assertNotIn("consoleTitle.textContent=`${record.info.name} — ${record.info.cwd}`", html)

    def test_authenticated_console_exposes_logout_control(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")

        self.assertIn('id="logoutBtn"', html)
        self.assertIn("fetch('/api/auth/logout',{method:'POST'})", html)

    def test_task_import_runs_only_from_the_manual_button(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")
        server = (PROJECT_ROOT / "src" / "nmr_workbench" / "server.py").read_text(encoding="utf-8")

        self.assertIn('importBtn.addEventListener("click",scanTasks)', html)
        self.assertNotIn("!document.hidden&&!calculationBusy", html)
        self.assertNotIn("watch_data_root", server)
        self.assertNotIn("startup_scan", server)

    def test_log_search_and_live_view_remain_usable(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")

        self.assertIn("clamp(190px,18vw,240px)", html)
        self.assertIn("let followLogTail=true", html)
        self.assertIn("if(logContentRequest)return logContentRequest", html)
        self.assertIn("function logIsNearBottom()", html)
        self.assertIn("followLogTail=logIsNearBottom()", html)
        self.assertIn("&lines=2000", html)
        self.assertIn("logView.scrollTop=previousScrollTop", html)

    def test_compute_configuration_is_automatically_persisted(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")

        self.assertIn("function scheduleComputeConfigSave()", html)
        self.assertIn("setTimeout(()=>saveCalculationConfig(),700)", html)
        self.assertIn("showComputeSaveState('已保存')", html)
        self.assertIn("saveComputeConfig.addEventListener('click',()=>saveCalculationConfig({refreshTasks:true}))", html)

    def test_system_status_uses_real_task_sequence_instead_of_demo_rows(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")

        self.assertIn('id="systemStatusBody"', html)
        self.assertIn("function updateSystemStatus(sortedTasks)", html)
        self.assertIn("addCell(row,String(index+1),'cell-id')", html)
        self.assertIn("addCell(row,task.molecule_id)", html)
        self.assertNotIn('<td class="cell-id">2</td><td class="cell-mono">10-6a</td>', html)

    def test_task_table_shows_nmr_basis_before_nmr_gjf(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")
        thead = html.split("<thead>", 1)[1].split("</thead>", 1)[0]
        headers = re.findall(r"<th[^>]*>(.*?)</th>", thead, re.S)

        self.assertEqual(headers[headers.index("NMR_GJF") - 1], "NMR_Basis")
        self.assertIn("Opt_Basis", headers)
        self.assertIn("task.nmr_basis||currentNmrBasis", html)
        self.assertIn('repeat(16)', html)

    def test_task_table_shows_real_submit_time_and_elapsed_duration(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")
        row_body = html.split("function rowFromTask", 1)[1].split("const naturalOrder", 1)[0]

        self.assertIn("taskTimestamp(task.calc_started_at)", row_body)
        self.assertIn("durationText(task.calc_started_at,task.calc_finished_at)", row_body)
        self.assertIn("timeZone:'Asia/Shanghai'", html)
        self.assertIn("function durationText(startedAt,finishedAt=null)", html)

    def test_task_table_uses_content_weighted_columns_and_blank_empty_values(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")

        self.assertIn("#page1 table{width:100%;min-width:1600px;table-layout:fixed}", html)
        self.assertIn("#page1 col.col-solvent{width:8%}", html)
        self.assertIn("#page1 col.col-submit-time{width:9.5%}", html)
        self.assertIn("if(!Number.isFinite(started))return '';", html)
        self.assertNotIn("addCell(row,'—');", html)

    def test_pager_input_has_room_for_larger_page_counts(self) -> None:
        html = (PROJECT_ROOT / "dist" / "index.html").read_text(encoding="utf-8")

        self.assertIn(".pg-jump{width:90px", html)
        self.assertIn('id="pgPageInput"', html)
        self.assertIn('id="pgTotalPages"', html)
        self.assertIn("pgTotalPages.textContent=String(totalPages)", html)
        self.assertIn("pageJumpTimer=setTimeout(applyJump,450)", html)
        self.assertIn('pgPageInput.value.replace(/\\D/g,"")', html)
        self.assertNotIn('id="pgJump"', html)


if __name__ == "__main__":
    unittest.main()
