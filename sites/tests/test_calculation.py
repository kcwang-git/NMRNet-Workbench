from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nmr_workbench.calculation import CalculationManager  # noqa: E402
from nmr_workbench.storage import (  # noqa: E402
    connect,
    get_compute_settings,
    list_tasks,
    replace_literature,
    update_compute_settings,
)


MINIMAL_MOL = """test
  test

  1  0  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
M  END
"""

MINIMAL_MOL2 = """@<TRIPOS>MOLECULE
test
1 0 0 0 0
SMALL
NO_CHARGES

@<TRIPOS>ATOM
1 C1 0.0000 0.0000 0.0000 C.3 1 MOL 0.0000
"""


class CalculationTests(unittest.TestCase):
    def setUp(self) -> None:
        def fake_convert(_input: Path, output: Path) -> str:
            output.write_text(MINIMAL_MOL2, encoding="utf-8")
            return ""

        self.validate_moe = patch(
            "nmr_workbench.calculation.validate_moe_configuration",
            return_value=Path("/fake/moebatch"),
        )
        self.convert_mol = patch(
            "nmr_workbench.calculation.convert_one", side_effect=fake_convert
        )
        self.validate_moe_mock = self.validate_moe.start()
        self.convert_mol_mock = self.convert_mol.start()

    def tearDown(self) -> None:
        self.convert_mol.stop()
        self.validate_moe.stop()

    def test_generated_inputs_end_with_required_blank_record(self) -> None:
        from nmr_workbench.gjf import build_nmr_gjf, build_opt_gjf

        settings = {
            "nproc_shared": 2, "memory_gb": 4,
            "opt_method": "B3LYP", "opt_basis": "6-31G(d)",
            "nmr_method": "B3LYP", "nmr_basis": "6-31G(d)",
            "charge": 0, "multiplicity": 1,
        }
        task = {"ref_id": "10", "molecule_id": "10-6a", "solvent": "DMSO-d6"}
        opt_text, _ = build_opt_gjf(task, settings, [("C", 0.0, 0.0, 0.0)], "opt.chk")
        nmr_text, _ = build_nmr_gjf(task, settings, "opt.chk", "nmr.chk")

        self.assertTrue(opt_text.endswith("\n\n"))
        self.assertTrue(nmr_text.endswith("\n\n"))
        self.assertNotIn("NMR calculation", nmr_text)
        self.assertTrue(nmr_text.rstrip().endswith("NMR Geom=AllCheck Guess=Read SCRF=(SMD,Solvent=DMSO)"))

    def test_selected_task_scope_and_optimization_only_mode(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            fake = root / "fake-g16"
            fake.write_text(
                "#!/bin/sh\ncat >/dev/null\necho 'Normal termination of Gaussian 16'\n",
                encoding="utf-8",
            )
            fake.chmod(0o755)
            tasks = []
            for molecule_id in ("10-6a", "10-6b"):
                task_dir = root / "10" / molecule_id
                task_dir.mkdir(parents=True)
                mol_path = task_dir / f"{molecule_id}.mol"
                mol_path.write_text(MINIMAL_MOL, encoding="utf-8")
                tasks.append({
                    "ref_id": "10", "molecule_id": molecule_id, "source_row": len(tasks) + 2,
                    "smiles": None, "mol_path": str(mol_path), "import_status": "created",
                    "validation_status": "unverified", "issue": "",
                    "updated_at": "2026-01-01", "solvent": "DMSO-d6",
                    "proton_solvent": "DMSO-d6", "carbon_solvent": "DMSO-d6",
                })
            with connect(root) as connection:
                replace_literature(
                    connection,
                    {
                        "ref_id": "10", "folder_path": str(root / "10"),
                        "workbook_path": None, "workbook_name": None,
                        "workbook_sha256": "test", "status": "ready", "message": "",
                        "molecule_count": 2, "updated_at": "2026-01-01",
                    },
                    tasks,
                )
            update_compute_settings(root, {
                "gaussian_executable": str(fake), "nproc_shared": 2, "memory_gb": 4,
            })
            manager = CalculationManager(root)
            selected = [("10", "10-6b")]
            prepared = manager.prepare_gjf(task_refs=selected)
            self.assertEqual(prepared["total"], 1)
            self.assertFalse((root / "10" / "10-6a" / "10-6a-opt.gjf").exists())
            self.assertTrue((root / "10" / "10-6b" / "10-6b-opt.gjf").is_file())
            try:
                manager.start(mode="opt", task_refs=selected, force=True)
                for _ in range(100):
                    if manager.status()["status"] in {"completed", "failed", "stopped"}:
                        break
                    time.sleep(0.05)
                self.assertEqual(manager.status()["status"], "completed", manager.status())
                selected_task = {
                    task["molecule_id"]: task for task in list_tasks(root)
                }["10-6b"]
                self.assertEqual(selected_task["calc_status"], "opt_completed")
                (root / "10" / "10-6b" / "10-6b-opt.chk").write_bytes(b"checkpoint")
                manager.start(mode="nmr", task_refs=selected, force=True)
                for _ in range(100):
                    if manager.status()["status"] in {"completed", "failed", "stopped"}:
                        break
                    time.sleep(0.05)
                self.assertEqual(manager.status()["status"], "completed", manager.status())
            finally:
                manager.close()
            by_id = {task["molecule_id"]: task for task in list_tasks(root)}
            self.assertEqual(by_id["10-6b"]["calc_status"], "completed")
            self.assertEqual(by_id["10-6a"]["calc_status"], "")
            self.assertTrue((root / "10" / "10-6b" / "10-6b-nmr.log").is_file())
    def test_different_spectrum_solvents_run_two_nmr_jobs_after_one_optimization(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            task_dir = root / "11" / "11-10e"
            task_dir.mkdir(parents=True)
            mol_path = task_dir / "11-10e.mol"
            mol_path.write_text(MINIMAL_MOL, encoding="utf-8")
            fake = root / "fake-g16"
            fake.write_text(
                "#!/bin/sh\ncat >/dev/null\necho 'Normal termination of Gaussian 16'\n",
                encoding="utf-8",
            )
            fake.chmod(0o755)

            with connect(root) as connection:
                replace_literature(
                    connection,
                    {
                        "ref_id": "11", "folder_path": str(root / "11"),
                        "workbook_path": None, "workbook_name": None,
                        "workbook_sha256": "test", "status": "ready", "message": "",
                        "molecule_count": 1, "updated_at": "2026-01-01",
                    },
                    [{
                        "ref_id": "11", "molecule_id": "11-10e", "source_row": 2,
                        "smiles": None, "mol_path": str(mol_path), "import_status": "created",
                        "validation_status": "unverified", "issue": "",
                        "updated_at": "2026-01-01", "solvent": "CDCl3; DMSO-d6",
                        "proton_solvent": "CDCl3", "carbon_solvent": "DMSO-d6",
                    }],
                )
            update_compute_settings(root, {
                "gaussian_executable": str(fake), "nproc_shared": 2, "memory_gb": 4,
            })

            manager = CalculationManager(root)
            try:
                manager.start()
                for _ in range(100):
                    if manager.status()["status"] in {"completed", "failed", "stopped"}:
                        break
                    time.sleep(0.05)
                self.assertEqual(manager.status()["status"], "completed", manager.status())
            finally:
                manager.close()

            proton_gjf = task_dir / "11-10e-nmr-1h.gjf"
            carbon_gjf = task_dir / "11-10e-nmr-13c.gjf"
            self.assertTrue((task_dir / "11-10e-opt.log").is_file())
            self.assertTrue((task_dir / "11-10e-nmr-1h.log").is_file())
            self.assertTrue((task_dir / "11-10e-nmr-13c.log").is_file())
            self.assertIn("Solvent=Chloroform", proton_gjf.read_text(encoding="utf-8"))
            self.assertIn("Solvent=DMSO", carbon_gjf.read_text(encoding="utf-8"))
            task = list_tasks(root)[0]
            self.assertEqual([job["label"] for job in task["nmr_jobs"]], ["1H", "13C"])
            self.assertTrue(all(job["status"] == "completed" for job in task["nmr_jobs"]))

    def test_prepare_generates_both_gjf_files_without_running_gaussian(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            task_dir = root / "13s" / "13s-(2)"
            task_dir.mkdir(parents=True)
            mol_path = task_dir / "13s-(2).mol"
            mol_path.write_text(MINIMAL_MOL, encoding="utf-8")
            with connect(root) as connection:
                replace_literature(
                    connection,
                    {
                        "ref_id": "13s", "folder_path": str(root / "13s"), "workbook_path": None,
                        "workbook_name": None, "workbook_sha256": "test", "status": "ready",
                        "message": "", "molecule_count": 1, "updated_at": "2026-01-01",
                    },
                    [{
                        "ref_id": "13s", "molecule_id": "13s-(2)", "source_row": 2,
                        "smiles": None, "mol_path": str(mol_path), "import_status": "created",
                        "validation_status": "unverified", "issue": "", "updated_at": "2026-01-01",
                        "solvent": "DMSO-d6",
                    }],
                )
            manager = CalculationManager(root)
            result = manager.prepare_gjf()
            self.assertEqual(result["generated"], 1)
            self.assertEqual(result["failed"], 0)
            self.assertTrue((task_dir / "13s-(2)-opt.gjf").is_file())
            self.assertTrue((task_dir / "13s-(2)-nmr.gjf").is_file())
            task = list_tasks(root)[0]
            self.assertEqual(task["basis"], "6-311+G(2d,p)")
            self.assertEqual(task["calc_stage"], "GJF已生成")
            self.assertFalse((task_dir / "13s-(2)-opt.log").exists())

    def test_start_generates_runtime_opt_then_nmr_inputs(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            task_dir = root / "10" / "10-6a"
            task_dir.mkdir(parents=True)
            mol_path = task_dir / "10-6a.mol"
            mol_path.write_text(MINIMAL_MOL, encoding="utf-8")
            fake = root / "fake-g16"
            fake.write_text("#!/bin/sh\ncat >/dev/null\necho 'Normal termination of Gaussian 16'\n", encoding="utf-8")
            fake.chmod(0o755)

            with connect(root) as connection:
                replace_literature(
                    connection,
                    {
                        "ref_id": "10", "folder_path": str(root / "10"), "workbook_path": None,
                        "workbook_name": None, "workbook_sha256": "test", "status": "ready",
                        "message": "", "molecule_count": 1, "updated_at": "2026-01-01",
                    },
                    [{
                        "ref_id": "10", "molecule_id": "10-6a", "source_row": 2,
                        "basis": "6-311+G(2d,p)", "smiles": None, "mol_path": str(mol_path),
                        "import_status": "created", "validation_status": "unverified", "issue": "",
                        "updated_at": "2026-01-01", "solvent": "DMSO-d6",
                    }],
                )
            update_compute_settings(root, {
                "gaussian_executable": str(fake),
                "nproc_shared": 2,
                "memory_gb": 4,
                "opt_basis": "6-311+G(2d,p)",
                "nmr_basis": "6-311+G(2d,p)",
            })
            self.assertEqual(get_compute_settings(root)["nproc_shared"], 2)

            manager = CalculationManager(root)
            try:
                manager.start()
                for _ in range(100):
                    if manager.status()["status"] in {"completed", "failed", "stopped"}:
                        break
                    time.sleep(0.05)
                self.assertEqual(manager.status()["status"], "completed", manager.status())
            finally:
                manager.close()

            task = list_tasks(root)[0]
            self.assertEqual(task["calc_status"], "completed")
            opt = task_dir / "10-6a-opt.gjf"
            nmr = task_dir / "10-6a-nmr.gjf"
            self.assertTrue(opt.is_file())
            self.assertTrue(nmr.is_file())
            self.assertIn("%NProcShared=2", opt.read_text(encoding="utf-8"))
            self.assertIn("%Mem=4GB", opt.read_text(encoding="utf-8"))
            self.assertTrue((task_dir / "10-6a.mol2").is_file())
            self.assertEqual(task["mm_status"], "completed")
            self.assertIn("NMR Geom=AllCheck Guess=Read", nmr.read_text(encoding="utf-8"))

    def test_full_run_automatically_performs_mm_before_generating_gjf(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            task_dir = root / "16" / "16-1a"
            task_dir.mkdir(parents=True)
            mol_path = task_dir / "16-1a.mol"
            mol_path.write_text(MINIMAL_MOL, encoding="utf-8")
            fake = root / "fake-g16"
            fake.write_text(
                "#!/bin/sh\ncat >/dev/null\necho 'Normal termination of Gaussian 16'\n",
                encoding="utf-8",
            )
            fake.chmod(0o755)
            with connect(root) as connection:
                replace_literature(
                    connection,
                    {
                        "ref_id": "16", "folder_path": str(root / "16"),
                        "workbook_path": None, "workbook_name": None,
                        "workbook_sha256": "test", "status": "ready", "message": "",
                        "molecule_count": 1, "updated_at": "2026-01-01",
                    },
                    [{
                        "ref_id": "16", "molecule_id": "16-1a", "source_row": 2,
                        "smiles": None, "mol_path": str(mol_path), "import_status": "created",
                        "validation_status": "unverified", "issue": "",
                        "updated_at": "2026-01-01", "solvent": "DMSO-d6",
                    }],
                )
            update_compute_settings(root, {
                "gaussian_executable": str(fake), "nproc_shared": 2, "memory_gb": 4,
            })

            manager = CalculationManager(root)
            try:
                manager.start()
                for _ in range(100):
                    if manager.status()["status"] in {"completed", "failed", "stopped"}:
                        break
                    time.sleep(0.05)
                self.assertEqual(manager.status()["status"], "completed", manager.status())
            finally:
                manager.close()

            task = list_tasks(root)[0]
            self.assertEqual(task["mm_status"], "completed")
            self.assertTrue((task_dir / "16-1a.mol2").is_file())
            self.assertTrue((task_dir / "16-1a-opt.gjf").is_file())
            self.assertTrue((task_dir / "16-1a-nmr.gjf").is_file())
            self.assertTrue((task_dir / "16-1a-opt.log").is_file())
            self.assertTrue((task_dir / "16-1a-nmr.log").is_file())


if __name__ == "__main__":
    unittest.main()
