"""Predict liquid 1H and 13C chemical shifts from the MOL column of a workbook."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.utils import get_column_letter
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
from scipy.spatial import distance_matrix
import torch
from unicore import checkpoint_utils
from unicore.data import Dictionary

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "model" / "upstream"
sys.path.insert(0, str(UPSTREAM))
from uninmr.models import UniMatModel
from uninmr.utils import TargetScaler

MODEL_DIR = ROOT / "model" / "weights" / "liquid_all_fold_0"
REVISION_FILE = UPSTREAM / "REVISION"
HEAD = "nmr_head"
TARGET_NUCLEI = {"H": "1H", "C": "13C"}
SEED = 42


@dataclass
class Compound:
    identifier: str
    molecule: Chem.Mol
    original_atoms: int
    experimental_h: str
    experimental_c: str


def prepare_compound(identifier, mol_block, experimental_h="", experimental_c="", *, single_fragment=False):
    mol = Chem.MolFromMolBlock(mol_block, removeHs=False)
    if mol is None:
        raise ValueError(f"{identifier} 的 MOL 结构无法解析")
    if single_fragment and len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError(f"{identifier} 含有多个独立片段，请先核对结构")
    original_atoms = mol.GetNumAtoms()
    mol = Chem.AddHs(mol)
    if mol.GetNumAtoms() > 512:
        raise ValueError(f"{identifier} 加氢后超过 512 个原子")
    if single_fragment and not any(atom.GetSymbol() in TARGET_NUCLEI for atom in mol.GetAtoms()):
        raise ValueError(f"{identifier} 没有可预测的氢或碳原子")
    settings = AllChem.ETKDGv3()
    settings.randomSeed = SEED
    if AllChem.EmbedMolecule(mol, settings) != 0:
        raise ValueError(f"{identifier} 的三维构象生成失败")
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        raise ValueError(f"{identifier} 缺少 MMFF 参数")
    if AllChem.MMFFOptimizeMolecule(mol, maxIters=1000) != 0:
        raise ValueError(f"{identifier} 的 MMFF 优化未收敛")
    return Compound(identifier, mol, original_atoms, experimental_h, experimental_c)


def read_compounds(path, only):
    source = load_workbook(path, read_only=True, data_only=True)
    compounds = []
    seen = set()
    try:
        for row, cells in enumerate(source["Sheet1"].iter_rows(min_row=2, max_col=6, values_only=True), start=2):
            identifier, _, _, mol_block, experimental_h, experimental_c = cells
            if not identifier or (only and str(identifier) not in only):
                continue
            identifier = str(identifier)
            if identifier in seen:
                raise ValueError(f"第 {row} 行的化合物编号重复：{identifier}")
            seen.add(identifier)
            if not isinstance(mol_block, str):
                raise ValueError(f"{identifier} 的 MOL 列缺少结构文本")
            compounds.append(prepare_compound(identifier, mol_block, experimental_h, experimental_c))
    finally:
        source.close()
    if only and set(only) - seen:
        raise ValueError(f"表中找不到编号：{', '.join(sorted(set(only) - seen))}")
    if not compounds:
        raise ValueError("Sheet1 中没有可预测的分子")
    return compounds


def load_model(device):
    dictionary = Dictionary.load(str(MODEL_DIR / "mol_dict.txt"))
    dictionary.add_symbol("[MASK]", is_special=True)
    scaler = TargetScaler(str(MODEL_DIR))
    if scaler.scaler is None:
        raise FileNotFoundError(MODEL_DIR / "target_scaler.ss")
    state = checkpoint_utils.load_checkpoint_to_cpu(str(MODEL_DIR / "checkpoint_best.pt"))
    args = argparse.Namespace(encoder_layers=15, gaussian_kernel=True, global_distance=False)
    checkpoint_args = state.get("args")
    if isinstance(checkpoint_args, argparse.Namespace):
        for key, value in vars(checkpoint_args).items():
            if value is not None:
                setattr(args, key, value)
    model = UniMatModel(args, dictionary)
    model.register_node_classification_head(HEAD, num_classes=1, extra_dim=0)
    weights = {
        key.replace("classification_heads.", "node_classification_heads.", 1)
        if key.startswith("classification_heads.") else key: value
        for key, value in state["model"].items()
    }
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), dictionary, scaler


def model_inputs(compounds, dictionary, device):
    # Each sequence has a leading and a trailing special token, as in UniNMRTask.
    width = max(item.molecule.GetNumAtoms() for item in compounds) + 2
    tokens = torch.full((len(compounds), width), dictionary.pad(), dtype=torch.long)
    selected = torch.zeros_like(tokens)
    distances = torch.zeros((len(compounds), width, width), dtype=torch.float32)
    edges = torch.zeros((len(compounds), width, width), dtype=torch.long)
    coordinates = torch.zeros((len(compounds), width, 3), dtype=torch.float32)
    target_atoms = []
    for batch_index, compound in enumerate(compounds):
        mol = compound.molecule
        symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
        missing = set(symbols) - dictionary.indices.keys()
        if missing:
            raise ValueError(f"{compound.identifier} 的输入包含模型字典中没有的元素：{', '.join(sorted(missing))}")
        indices = [i for i, symbol in enumerate(symbols) if symbol in TARGET_NUCLEI]
        target_atoms.append(indices)
        input_ids = torch.tensor([dictionary.bos(), *map(dictionary.index, symbols), dictionary.eos()])
        length = input_ids.numel()
        tokens[batch_index, :length] = input_ids
        selected[batch_index, [i + 1 for i in indices]] = 1
        positions = mol.GetConformer().GetPositions()
        positions = (positions - positions.mean(axis=0)).astype(np.float32)
        coordinates[batch_index, 1:length - 1] = torch.from_numpy(positions)
        distances[batch_index, 1:length - 1, 1:length - 1] = torch.from_numpy(
            distance_matrix(positions, positions).astype(np.float32)
        )
        edges[batch_index, :length, :length] = input_ids[:, None] * len(dictionary) + input_ids[None, :]
    arrays = dict(select_atom=selected, src_tokens=tokens, src_coord=coordinates,
                  src_distance=distances, src_edge_type=edges)
    return {name: tensor.to(device) for name, tensor in arrays.items()}, target_atoms


def predict(compounds, device, batch_size):
    yield from predict_with_model(compounds, device, batch_size, load_model(device))


@torch.inference_mode()
def predict_batch(batch, device, loaded):
    model, dictionary, scaler = loaded
    inputs, target_atoms = model_inputs(batch, dictionary, device)
    expected = sum(map(len, target_atoms))
    values = np.empty((0, 1), dtype=np.float32)
    shifts = np.empty(0, dtype=np.float32)
    if expected:
        values = model(**inputs, classification_head_name=HEAD)[0].float().cpu().numpy()
        shifts = scaler.inverse_transform(values).reshape(-1)
    if values.shape != (expected, 1) or len(shifts) != expected or not np.isfinite(shifts).all():
        raise RuntimeError("模型输出数量与原子索引不一致，或包含非有限值")
    return inputs, target_atoms, values, shifts


def predict_with_model(compounds, device, batch_size, loaded):
    for start in range(0, len(compounds), batch_size):
        batch = compounds[start:start + batch_size]
        _, target_atoms, _, shifts = predict_batch(batch, device, loaded)
        offset = 0
        for compound, atoms in zip(batch, target_atoms):
            stop = offset + len(atoms)
            yield compound, list(zip(atoms, shifts[offset:stop]))
            offset = stop


def export(path, predictions, input_file, device):
    workbook = Workbook()
    summary = workbook.active
    summary.title = "化合物汇总"
    summary.append(["化合物编号", "预测 ¹H (ppm，逐原子)", "预测 ¹³C (ppm，逐原子)",
                    "实验 ¹H（原表）", "实验 ¹³C（原表）", "预测氢数", "预测碳数"])
    details = workbook.create_sheet("逐原子预测")
    details.append(["化合物编号", "三维结构原子编号（从 1 开始）", "核种", "预测化学位移 (ppm)",
                    "原 MOL 原子编号", "氢连接的原 MOL 原子编号"])
    notes = workbook.create_sheet("参数")
    notes.append(["项目", "内容"])
    notes.append(["输入", str(input_file.resolve())])
    notes.append(["结构来源", "Sheet1 的 D 列 MOL，沿用原 MOL 的原子顺序并追加氢"])
    notes.append(["构象", f"RDKit {rdBase.rdkitVersion}，ETKDGv3 随机种子 {SEED}，MMFF 优化"])
    notes.append(["模型", "NMRNet 液态 All，cv_seed_42_fold_0，Zenodo 19142375"])
    notes.append(["权重来源", "https://zenodo.org/records/19142375"])
    notes.append(["设备", f"{device}，FP32，PyTorch {torch.__version__}"])
    notes.append(["NMRNet 代码版本", REVISION_FILE.read_text().strip()])
    notes.append(["汇总说明", "预测列表按位移排序，重复值保留。实验文字原样保留。"])
    for compound, prediction in predictions:
        by_element = {element: [] for element in TARGET_NUCLEI}
        for index, value in prediction:
            atom = compound.molecule.GetAtomWithIdx(index)
            symbol = atom.GetSymbol()
            parent = None
            if symbol == "H":
                parent = next(
                    (a.GetIdx() + 1 for a in atom.GetNeighbors() if a.GetIdx() < compound.original_atoms),
                    None,
                )
            original_index = index + 1 if index < compound.original_atoms else None
            by_element[symbol].append(value)
            details.append([compound.identifier, index + 1, TARGET_NUCLEI[symbol],
                            round(float(value), 4), original_index, parent])
        h, c = by_element["H"], by_element["C"]
        summary.append([compound.identifier, ", ".join(f"{x:.2f}" for x in sorted(h)),
                        ", ".join(f"{x:.2f}" for x in sorted(c)), compound.experimental_h,
                        compound.experimental_c, len(h), len(c)])
    for sheet, widths in ((summary, (17, 48, 58, 65, 65, 15, 15)),
                          (details, (17, 35, 12, 25, 22, 32)), (notes, (18, 86))):
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        for i, width in enumerate(widths, start=1):
            sheet.column_dimensions[get_column_letter(i)].width = width
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as file:
        temp = Path(file.name)
    try:
        workbook.save(temp)
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=ROOT / "data" / "10" / "10.xlsx")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--only", nargs="+", help="Only predict the specified compound IDs")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    output = args.output or args.input.with_name(f"{args.input.stem}_nmrnet_results.xlsx")
    if output.resolve() == args.input.resolve() or output.exists():
        parser.error("output already exists, select a new filename with --output")
    device = args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    compounds = read_compounds(args.input, args.only)
    predictions = list(predict(compounds, device, args.batch_size))
    export(output, predictions, args.input, device)
    print(f"{len(predictions)} 个分子，{sum(len(values) for _, values in predictions)} 个氢/碳原子，{device}")
    print(output.resolve())


if __name__ == "__main__":
    main()
