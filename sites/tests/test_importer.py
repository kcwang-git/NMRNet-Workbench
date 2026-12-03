from __future__ import annotations

from pathlib import Path
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nmr_workbench.importer import import_workbook  # noqa: E402
from nmr_workbench.xlsx_reader import read_molecule_records  # noqa: E402


class ImporterIntegrationTests(unittest.TestCase):
    def test_supplied_xlsx_creates_molecule_folders_and_mol_files(self) -> None:
        source = PROJECT_ROOT.parent / "data" / "10" / "10.xlsx"
        if not source.is_file():
            self.skipTest("supplied reference workbook is unavailable")

        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temporary_directory:
            result = import_workbook(source, temporary_directory)
            self.assertEqual(result.reference_id, "10")
            self.assertEqual(result.total, 15)
            self.assertEqual(result.created, 15)
            self.assertEqual(result.failed, 0)
            self.assertTrue(all(item.solvent == "DMSO-d6" for item in result.items))

            root = Path(temporary_directory) / "10"
            self.assertTrue((root / "10.xlsx").is_file())
            self.assertTrue((root / "10-6a" / "10-6a.mol").is_file())
            self.assertFalse((root / "import-manifest.json").exists())
            text = (root / "10-6a" / "10-6a.mol").read_text(encoding="utf-8")
            self.assertIn("V2000", text)
            self.assertIn("M  END", text)

    def test_xlsx_content_is_detected_despite_xls_extension(self) -> None:
        source = PROJECT_ROOT.parent / "data" / "12" / "12.xlsx"
        if not source.is_file():
            self.skipTest("supplied reference workbook is unavailable")

        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temporary_directory:
            workbook = Path(temporary_directory) / "12.xls"
            workbook.write_bytes(source.read_bytes())
            result = import_workbook(workbook, temporary_directory, dry_run=True)
            self.assertEqual(result.reference_id, "12")
            self.assertEqual(result.total, 16)
            self.assertEqual(result.created, 16)
            self.assertEqual(result.failed, 0)
            self.assertEqual(
                sum(1 for item in result.items if item.solvent == "CDCl3; DMSO-d6"),
                2,
            )

    def test_number_cells_control_non_sequential_folder_names(self) -> None:
        source = PROJECT_ROOT.parent / "data" / "13" / "13.xlsx"
        if not source.is_file():
            self.skipTest("supplied reference workbook is unavailable")

        from tempfile import TemporaryDirectory

        records = read_molecule_records(source)
        molecule_ids = [record.molecule_id for record in records]
        self.assertIn("13-4s", molecule_ids)
        self.assertIn("13-4aa", molecule_ids)
        self.assertNotIn("13-4t", molecule_ids)

        with TemporaryDirectory() as temporary_directory:
            result = import_workbook(source, temporary_directory, dry_run=True)
            items = {item.molecule_id: item for item in result.items}
            self.assertEqual(Path(items["13-4s"].folder).name, "13-4s")
            self.assertEqual(Path(items["13-4aa"].folder).name, "13-4aa")
            self.assertEqual(Path(items["13-4aa"].mol_file or "").name, "13-4aa.mol")

    def test_number_cells_preserve_parentheses_and_fullwidth_characters(self) -> None:
        source = PROJECT_ROOT.parent / "data" / "13s" / "13s.xlsx"
        if not source.is_file():
            self.skipTest("supplied reference workbook is unavailable")

        molecule_ids = [record.molecule_id for record in read_molecule_records(source)]
        self.assertEqual(molecule_ids[0], "13s-（2）")
        self.assertIn("13s-(13k)", molecule_ids)


if __name__ == "__main__":
    unittest.main()

