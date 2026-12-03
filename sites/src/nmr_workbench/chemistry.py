from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys


@dataclass(frozen=True)
class ValidationResult:
    status: str
    message: str


def model_environment() -> tuple[Path, str, dict[str, str]]:
    checkout = Path(__file__).resolve()
    fallback = checkout.parents[3] if len(checkout.parents) > 3 else Path.cwd()
    root = Path(os.environ.get("NMRNET_ROOT", fallback)).resolve()
    python = os.environ.get("NMRNET_PYTHON", str(root / ".venv/bin/python"))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    env.pop("PYTHONPATH", None)
    return root, python, env


def _model_chemistry(action: str, values: list) -> list:
    _, python, env = model_environment()
    response = subprocess.run([python, str(Path(__file__).resolve()), action],
                              input=json.dumps(values), capture_output=True, check=True,
                              encoding="utf-8", timeout=60, env=env)
    return json.loads(response.stdout)


def validate_structures(structures: list[tuple[str | None, str | None]]) -> list[ValidationResult]:
    if structures and find_spec("rdkit") is None:
        try:
            return [ValidationResult(**row) for row in _model_chemistry("validate", structures)]
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return [validate_mol_against_smiles(*structure) for structure in structures]


def mol_from_smiles(smiles: str) -> str | None:
    if find_spec("rdkit") is None:
        try:
            return _model_chemistry("mol", [smiles])[0]
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    from rdkit import Chem
    molecule = Chem.MolFromSmiles(smiles)
    return Chem.MolToMolBlock(molecule) if molecule is not None else None


def validate_mol_against_smiles(mol_block: str | None, smiles: str | None) -> ValidationResult:
    """Compare molecular graphs when RDKit is installed.

    MOL remains the Linux calculation input. SMILES is an independent check, not
    a replacement for the ChemDraw/MOL structure.
    """

    if not mol_block or not smiles:
        return ValidationResult("unverified", "缺少 MOL 或 SMILES，无法交叉校验")
    try:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
    except ImportError:
        return ValidationResult("unverified", "未安装 RDKit，已提取 MOL 但尚未交叉校验")

    mol_from_block = Chem.MolFromMolBlock(mol_block, sanitize=True, removeHs=False)
    mol_from_smiles = Chem.MolFromSmiles(smiles)
    if mol_from_block is None or mol_from_smiles is None:
        return ValidationResult("needs_review", "MOL 或 SMILES 无法被 RDKit 正确解析")

    block_graph = Chem.MolToSmiles(Chem.RemoveHs(mol_from_block), canonical=True)
    smiles_graph = Chem.MolToSmiles(Chem.RemoveHs(mol_from_smiles), canonical=True)
    if block_graph == smiles_graph:
        return ValidationResult("matched", "MOL 与 SMILES 的分子图一致")

    block_formula = rdMolDescriptors.CalcMolFormula(mol_from_block)
    smiles_formula = rdMolDescriptors.CalcMolFormula(mol_from_smiles)
    return ValidationResult(
        "needs_review",
        f"MOL 与 SMILES 不一致（MOL: {block_formula}；SMILES: {smiles_formula}）",
    )


if __name__ == "__main__":
    values = json.load(sys.stdin)
    if sys.argv[1] == "validate":
        output = [asdict(validate_mol_against_smiles(*structure)) for structure in values]
    elif sys.argv[1] == "mol" and find_spec("rdkit") is not None:
        output = [mol_from_smiles(smiles) for smiles in values]
    else:
        raise SystemExit(1)
    json.dump(output, sys.stdout)
