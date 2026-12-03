from __future__ import annotations

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nmr_workbench.mm_conversion import (  # noqa: E402
    build_moe_command,
    convert_one,
    validate_moe_configuration,
)


ETHANOL_2D_MOL = """ethanol
  test

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.2000    0.9000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
M  END
"""


class MMConversionTests(unittest.TestCase):
    def test_default_command_embeds_3d_before_minimizing(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            fake = root / "fake_moebatch"
            fake.write_text("#!/bin/sh\n", encoding="utf-8")
            fake.chmod(0o755)
            with patch.dict(
                os.environ,
                {
                    "NMR_MOE_EXECUTABLE": str(fake),
                    "NMR_MOE_FORCEFIELD": "",
                    "NMR_MOE_COMMAND_TEMPLATE": "",
                },
                clear=False,
            ):
                command = build_moe_command(root / "in.mol", root / "out.mol2")
            expression = command[command.index("-exec") + 1]
            # ReadMDL does not exist in MOE 2024; ReadMDLMOL is the batch reader.
            self.assertTrue(expression.startswith("ReadMDLMOL '"))
            self.assertIn("conf_Embed3D Atoms[];", expression)
            self.assertIn("MM [pot_finalize:1];", expression)
            self.assertIn("WriteTriposMOL2", expression)
            self.assertNotIn("pot_Load", expression)

    def test_configured_forcefield_is_loaded(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            fake = root / "fake_moebatch"
            forcefield = root / "mmff94x.ff.gz"
            fake.write_text("#!/bin/sh\n", encoding="utf-8")
            fake.chmod(0o755)
            forcefield.write_text("fake\n", encoding="utf-8")
            with patch.dict(
                os.environ,
                {
                    "NMR_MOE_EXECUTABLE": str(fake),
                    "NMR_MOE_FORCEFIELD": str(forcefield),
                    "NMR_MOE_COMMAND_TEMPLATE": "",
                },
                clear=False,
            ):
                command = build_moe_command(root / "in.mol", root / "out.mol2")
            expression = command[command.index("-exec") + 1]
            self.assertIn(f"pot_Load '{forcefield}';", expression)

    def test_missing_configured_forcefield_is_reported(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            fake = root / "fake_moebatch"
            fake.write_text("#!/bin/sh\n", encoding="utf-8")
            fake.chmod(0o755)
            with patch.dict(
                os.environ,
                {
                    "NMR_MOE_EXECUTABLE": str(fake),
                    "NMR_MOE_FORCEFIELD": str(root / "missing.ff"),
                },
                clear=False,
            ):
                with self.assertRaises(ValueError):
                    validate_moe_configuration()

    def test_configurable_moe_command_writes_valid_mol2_atomically(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_mol = root / "sample.mol"
            output_mol2 = root / "sample.mol2"
            forcefield = root / "mmff94x.ff"
            fake = root / "fake_moe.py"
            input_mol.write_text("sample\n", encoding="utf-8")
            forcefield.write_text("fake\n", encoding="utf-8")
            fake.write_text(
                "from pathlib import Path\n"
                "import sys\n"
                "Path(sys.argv[2]).write_text('@<TRIPOS>MOLECULE\\nsample\\n', encoding='utf-8')\n",
                encoding="utf-8",
            )
            environment = {
                "NMR_MOE_EXECUTABLE": sys.executable,
                "NMR_MOE_FORCEFIELD": str(forcefield),
                "NMR_MOE_COMMAND_TEMPLATE": (
                    f'{{executable}} "{fake}" "{{input}}" "{{output}}"'
                ),
            }
            with patch.dict(os.environ, environment, clear=False):
                convert_one(input_mol, output_mol2)

            self.assertTrue(output_mol2.is_file())
            self.assertIn("@<TRIPOS>MOLECULE", output_mol2.read_text(encoding="utf-8"))
            self.assertFalse((root / ".sample.tmp.mol2").exists())

    def test_failed_conversion_leaves_no_partial_output(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_mol = root / "sample.mol"
            output_mol2 = root / "sample.mol2"
            fake = root / "fake_moe.py"
            input_mol.write_text("sample\n", encoding="utf-8")
            fake.write_text("import sys\nsys.exit(3)\n", encoding="utf-8")
            environment = {
                "NMR_MOE_EXECUTABLE": sys.executable,
                "NMR_MOE_FORCEFIELD": "",
                "NMR_MOE_COMMAND_TEMPLATE": f'{{executable}} "{fake}"',
            }
            with patch.dict(os.environ, environment, clear=False):
                with self.assertRaises(RuntimeError):
                    convert_one(input_mol, output_mol2)

            self.assertFalse(output_mol2.exists())
            self.assertFalse((root / ".sample.tmp.mol2").exists())


@unittest.skipUnless(
    os.environ.get("NMR_MOE_TEST") == "1",
    "设置 NMR_MOE_TEST=1 后运行真实 MOE 集成测试",
)
class RealMoeIntegrationTests(unittest.TestCase):
    def test_ethanol_is_converted_from_2d_to_3d_mol2(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_mol = root / "ethanol.mol"
            output_mol2 = root / "ethanol.mol2"
            input_mol.write_text(ETHANOL_2D_MOL, encoding="utf-8")

            convert_one(input_mol, output_mol2, timeout=300)

            text = output_mol2.read_text(encoding="utf-8")
            self.assertIn("@<TRIPOS>MOLECULE", text)
            atoms: list[list[str]] = []
            inside = False
            for line in text.splitlines():
                if line.startswith("@<TRIPOS>ATOM"):
                    inside = True
                    continue
                if line.startswith("@<TRIPOS>") and inside:
                    break
                if inside and line.strip():
                    atoms.append(line.split())
            # Ethanol: 3 heavy atoms + 6 explicit hydrogens.
            self.assertEqual(len(atoms), 9)
            self.assertEqual(sum(1 for atom in atoms if atom[5].split(".")[0] == "H"), 6)
            z_values = [float(atom[4]) for atom in atoms]
            self.assertGreater(max(z_values) - min(z_values), 0.3)


if __name__ == "__main__":
    unittest.main()
