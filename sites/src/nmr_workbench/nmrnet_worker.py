"""JSON-lines bridge to the persistent NMRNet environment."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback


def digest_files(model_dir):
    digests = {}
    for name in ("checkpoint_best.pt", "mol_dict.txt", "target_scaler.ss"):
        digest = hashlib.sha256()
        with (model_dir / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digests[name] = digest.hexdigest()
    return digests


def output_predictions(compound, shifts, nuclei):
    predictions = []
    for index, shift in shifts:
        atom = compound.molecule.GetAtomWithIdx(index)
        element = atom.GetSymbol()
        parent = None
        if element == "H":
            parent = next((a.GetIdx() + 1 for a in atom.GetNeighbors()
                           if a.GetIdx() < compound.original_atoms), None)
        predictions.append({
            "atom_index": index + 1,
            "original_atom_index": index + 1 if index < compound.original_atoms else None,
            "hydrogen_parent_original_atom_index": parent,
            "nucleus": nuclei[element],
            "shift_ppm": float(shift),
        })
    return predictions


def main():
    root, requested_device, worker_count = sys.argv[1:]
    sys.path.insert(0, str(Path(root) / "tools"))
    # Redirect library and native output away from the JSON protocol.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1) as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

        def send(event, **payload):
            print(json.dumps({"event": event, **payload}, allow_nan=False), file=protocol, flush=True)

        try:
            import torch
            from rdkit import rdBase
            from chemistry import validate_mol_against_smiles
            from predict_xlsx import (
                MODEL_DIR, REVISION_FILE, SEED, TARGET_NUCLEI, load_model, predict_batch, prepare_compound,
            )

            device = torch.device(
                ("cuda" if torch.cuda.is_available() else "cpu")
                if requested_device == "auto" else requested_device
            )
            if device.type not in {"cpu", "cuda"}:
                raise ValueError("NMRNET_DEVICE 需为 auto、cpu 或 cuda（含 CUDA 设备序号）")
            if device.type == "cpu":
                torch.set_num_threads(min(torch.get_num_threads(), 4))
            digests = digest_files(MODEL_DIR)
            loaded = load_model(device)
            source = MODEL_DIR / "SOURCE"
            devices = []
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                devices.append({"name": props.name, "sm_count": props.multi_processor_count})
            send("ready", model={
                "name": "NMRNet 液态 All / fold_0", "device": str(device), "precision": "FP32",
                "files_sha256": digests, "torch_version": torch.__version__,
                "revision": REVISION_FILE.read_text().strip() if REVISION_FILE.is_file() else None,
                "source": source.read_text().splitlines() if source.is_file() else [],
                "structure": {"rdkit_version": rdBase.rdkitVersion, "conformer": "ETKDGv3",
                              "random_seed": SEED, "optimization": "MMFF94", "explicit_hydrogens": True},
            }, devices=devices)
        except Exception as exc:
            traceback.print_exc()
            send("fatal", message=str(exc))
            return 1

        def prepare(identifier, block, smiles):
            start = time.perf_counter()
            validation = validate_mol_against_smiles(block, smiles)
            if validation.status == "needs_review":
                raise ValueError(validation.message)
            compound = prepare_compound(identifier, block, single_fragment=True)
            return compound, time.perf_counter() - start

        prepared = {}
        with ThreadPoolExecutor(max_workers=int(worker_count)) as executor:
            for line in sys.stdin:
                command = json.loads(line)
                action = command["action"]
                if action == "clear":
                    for future in prepared.values():
                        future.cancel()
                    prepared.clear()
                    continue
                token = command["token"]
                if action == "prepare":
                    prepared[token] = executor.submit(
                        prepare, command["molecule_id"], command["mol_block"], command["smiles"],
                    )
                    continue
                if action != "predict":
                    raise ValueError(f"未知推理指令 {action}")
                try:
                    compound, prep_time = prepared.pop(token).result()
                    send("running", token=token, prep_seconds=prep_time)
                    start = time.perf_counter()
                    inputs, target_atoms, raw, shifts = predict_batch([compound], device, loaded)
                    predictions = output_predictions(compound, zip(target_atoms[0], shifts), TARGET_NUCLEI)
                    model_output = {
                        "predict": shifts.reshape(-1, 1).tolist(),
                        "raw_predict": raw.tolist(),
                        "src_token": inputs["src_tokens"].reshape(-1, 1).cpu().tolist(),
                        "select_atom": inputs["select_atom"].reshape(-1, 1).cpu().tolist(),
                        "sample_size": len(predictions), "num_task": raw.shape[1],
                        "bsz": len(predictions), "matid": [compound.identifier],
                    }
                    send("result", token=token, predictions=predictions,
                         model_output=model_output,
                         prep_seconds=prep_time, inference_seconds=time.perf_counter() - start)
                except Exception as exc:
                    traceback.print_exc()
                    send("error", token=token, message=str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
