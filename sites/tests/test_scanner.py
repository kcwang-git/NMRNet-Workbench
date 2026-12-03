from __future__ import annotations

from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import nmr_workbench.scanner as scanner_module  # noqa: E402
from nmr_workbench.scanner import scan_data_root  # noqa: E402
from nmr_workbench.storage import connect, database_path, list_literature, list_tasks  # noqa: E402


class ScannerIntegrationTests(unittest.TestCase):
    def test_alphanumeric_reference_folder_is_imported_and_removed(self) -> None:
        source = PROJECT_ROOT.parent / "data" / "10" / "10.xlsx"
        if not source.is_file():
            self.skipTest("supplied reference workbook is unavailable")

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reference_folder = root / "13s"
            reference_folder.mkdir()
            shutil.copy2(source, reference_folder / "13s.xlsx")

            first = scan_data_root(root)
            self.assertEqual(first.imported, 1)
            self.assertEqual([item["ref_id"] for item in list_literature(root)], ["13s"])
            self.assertTrue((reference_folder / "10-6a" / "10-6a.mol").is_file())

            shutil.rmtree(reference_folder)
            second = scan_data_root(root)
            self.assertEqual(second.removed, ["13s"])

    def test_scan_import_skip_and_removed_folder_reconciliation(self) -> None:
        source = PROJECT_ROOT.parent / "data" / "10" / "10.xlsx"
        if not source.is_file():
            self.skipTest("supplied reference workbook is unavailable")

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reference_folder = root / "10"
            reference_folder.mkdir()
            shutil.copy2(source, reference_folder / "10.xlsx")

            first = scan_data_root(root)
            self.assertEqual(first.imported, 1)
            self.assertEqual(first.unchanged, 0)
            tasks = list_tasks(root)
            self.assertEqual(len(tasks), 15)
            self.assertTrue(all(task["solvent"] == "DMSO-d6" for task in tasks))
            self.assertTrue(database_path(root).is_file())
            self.assertTrue((reference_folder / "10-6a" / "10-6a.mol").is_file())
            self.assertFalse((reference_folder / "import-manifest.json").exists())

            second = scan_data_root(root)
            self.assertEqual(second.imported, 0)
            self.assertEqual(second.unchanged, 1)

            shutil.rmtree(reference_folder)
            third = scan_data_root(root)
            self.assertEqual(third.removed, ["10"])
            self.assertEqual(list_literature(root), [])
            self.assertEqual(list_tasks(root), [])

    def test_scan_backfills_solvent_for_unchanged_workbook(self) -> None:
        source = PROJECT_ROOT.parent / "data" / "10" / "10.xlsx"
        if not source.is_file():
            self.skipTest("supplied reference workbook is unavailable")

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reference_folder = root / "10"
            reference_folder.mkdir()
            shutil.copy2(source, reference_folder / "10.xlsx")

            first = scan_data_root(root)
            self.assertEqual(first.imported, 1)

            # 模拟升级前已经存在、但还没有 solvent 元数据的任务；同时写入一个
            # MM 状态哨兵，确认溶剂回填不会重建任务、也不会覆盖 MM 结果。
            with connect(root) as connection:
                connection.execute("UPDATE literature SET solvent_checked = 0")
                connection.execute(
                    "UPDATE tasks SET solvent = NULL, mm_status = 'failed', "
                    "mm_message = 'keep-me'"
                )

            read_calls: list[Path] = []
            real_read = scanner_module.read_molecule_records

            def counting_read(path: Path):
                read_calls.append(Path(path))
                return real_read(path)

            with patch.object(
                scanner_module, "read_molecule_records", side_effect=counting_read
            ):
                second = scan_data_root(root)
                self.assertEqual(len(read_calls), 1)
                self.assertEqual(second.imported, 0)
                self.assertEqual(second.unchanged, 1)
                tasks = list_tasks(root)
                self.assertTrue(all(task["solvent"] == "DMSO-d6" for task in tasks))
                self.assertTrue(
                    all(
                        task["mm_status"] == "failed"
                        and task["mm_message"] == "keep-me"
                        for task in tasks
                    )
                )
                self.assertEqual(list_literature(root)[0]["solvent_checked"], 1)

                read_calls.clear()
                third = scan_data_root(root)
                self.assertEqual(read_calls, [])
                self.assertEqual(third.imported, 0)
                self.assertEqual(third.unchanged, 1)

    def test_scan_restores_mm_status_for_existing_mol2(self) -> None:
        source = PROJECT_ROOT.parent / "data" / "10" / "10.xlsx"
        if not source.is_file():
            self.skipTest("supplied reference workbook is unavailable")

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reference_folder = root / "10"
            reference_folder.mkdir()
            shutil.copy2(source, reference_folder / "10.xlsx")
            scan_data_root(root)

            mol2 = reference_folder / "10-6a" / "10-6a.mol2"
            mol2.write_text("@<TRIPOS>MOLECULE\nexample\n", encoding="utf-8")
            result = scan_data_root(root)
            task = next(task for task in list_tasks(root) if task["molecule_id"] == "10-6a")
            self.assertEqual(result.unchanged, 1)
            self.assertEqual(task["mm_status"], "completed")
            self.assertEqual(Path(task["mol2_path"]), mol2)


if __name__ == "__main__":
    unittest.main()
