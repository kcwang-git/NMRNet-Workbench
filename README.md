# NMRNet 核磁计算控制台

在项目根目录启动网页服务。示例工作簿为 `data/10/10.xlsx`，可用网页上的「任务导入」生成分子输入。

```bash
bash run.sh serve --host 127.0.0.1 --port 8000 --no-open
```

使用 VS Code Remote SSH 时，将远程的 `8000` 端口转发到本机，再打开 `http://127.0.0.1:8000`。

## 目录

```text
NMRNet/
├── run.sh          网页启动、任务扫描和导入入口
├── sites/          网页、后端和测试
├── data/           原始 Excel、MOL、预测结果和任务状态
├── model/          官方源代码和液态 All fold_0 权重
├── tools/          命令行表格预测工具
└── .venv/          本机模型推理环境
```

文献以编号分目录。以 `data/10/10-6a/` 为例，`10-6a.mol` 是计算输入，`10-6a.out` 保存逐原子位移和模型输出，`10-6a_1H.log` 与 `10-6a_13C.log` 保存升序 ppm，`nmrnet.log` 记录推理过程。任务索引和结果校验信息保存在 `data/.nmr-workbench/state.sqlite3`。

## 本地模型文件

将 [NMRNet 官方发布](https://zenodo.org/records/19142375) 中液态 All fold_0 对应的 `checkpoint_best.pt`、`mol_dict.txt` 和 `target_scaler.ss` 放到 `model/weights/liquid_all_fold_0/`。压缩包内的目录见该目录下的 `SOURCE`。将已安装 PyTorch、RDKit、Uni-Core、SciPy 和 openpyxl 的环境指向 `NMRNET_PYTHON`；默认使用 `.venv/bin/python`。

## 导入和命令行预测

在 `data/` 下新增文献编号目录并放入原始 Excel，再从网页点击「任务导入」或运行 `bash run.sh scan`。也可以用 `bash run.sh import 工作簿.xlsx --ref-id 14` 导入指定工作簿，再执行扫描。

直接从 Excel 的 MOL 列预测并输出 Excel 时，在根目录运行：

```bash
.venv/bin/python -B tools/predict_xlsx.py data/10/10.xlsx -o /tmp/10_results.xlsx
```

服务默认使用 `data/`。可用 `--data-root` 指定其他数据目录，用 `NMRNET_PYTHON` 指定推理环境的 Python 路径。
