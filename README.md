# NMRNet Workbench

**从 Excel 中的分子结构，批量预测液态 ¹H 和 ¹³C NMR 化学位移。**

在浏览器里导入分子、提交预测、查看任务状态和下载逐原子结果。项目使用 NMRNet 液态 All `fold_0` 权重，支持本机 GPU 或 CPU 推理。

[快速开始](#快速开始) · [结果文件](#结果文件) · [项目结构](#项目结构) · [示例工作簿](data/10/10.xlsx)

## 处理流程

```mermaid
flowchart LR
    A["Excel 工作簿"] --> B["提取 MOL · 核对 SMILES"]
    B --> C["RDKit 准备三维构象"]
    C --> D["NMRNet 预测 ¹H / ¹³C"]
    D --> E["逐原子结果与 ppm 日志"]
```

- **结构校验**保留待核对的任务及原因，便于在原表修正后重新导入。
- **增量导入**更新新增或变更的任务，复用结构和模型一致的预测结果。
- **按需加载**在批次开始时加载模型，完成或停止后释放 GPU 显存。
- **任务监控**集中查看排队、运行、完成和待处理任务，以及 CPU、GPU 和推理日志。

## 快速开始

### 1. 准备环境与模型

网页服务使用 Python 3.10 或更高版本。另准备与 PyTorch 兼容的模型推理环境，安装 RDKit、Uni-Core、NumPy、SciPy、scikit-learn 和 openpyxl。推理环境默认使用 `.venv/bin/python`，也可通过 `NMRNET_PYTHON` 指定。 [Uni-Core 安装说明](https://github.com/dptech-corp/Uni-Core)

从 NMRNet 官方发布中提取液态 All `fold_0` 的三个文件，放入以下目录。官方压缩包内的具体位置记录在 `SOURCE`。 [官方权重发布](https://zenodo.org/records/19142375) · [权重目录说明](model/weights/liquid_all_fold_0/SOURCE)

```text
model/weights/liquid_all_fold_0/
├── checkpoint_best.pt
├── mol_dict.txt
└── target_scaler.ss
```

### 2. 启动并运行示例

在仓库根目录执行：

```bash
bash run.sh serve --host 127.0.0.1 --port 8000 --no-open
```

打开 [本机控制台](http://127.0.0.1:8000)。通过 VS Code Remote SSH 使用时，先将远程的 `8000` 端口转发到本机。

1. 点击 **任务导入**，读取 `data/10/10.xlsx` 并提取 MOL。
2. 选中 `10-6a` 后点击 **预测核磁**。要运行整份示例表，可以清空搜索和选择后直接提交。
3. 在任务列表点开 **¹H**、**¹³C** 或 **完整结果**，查看并下载输出。

服务器默认自动选择可用设备。需要指定设备时，可在启动命令前加上 `NMRNET_DEVICE=cpu` 或 `NMRNET_DEVICE=cuda`。

### 3. 添加自己的工作簿

在 `data/` 下按文献编号建目录，例如 `data/14/14.xlsx`，再点击网页上的 **任务导入**，或运行 `bash run.sh scan`。工作簿提供分子编号和 MOL 结构，并可附上 SMILES、实验 ¹H 和 ¹³C 文本。

## 结果文件

以示例分子 `10-6a` 为例，输出位于 `data/10/10-6a/`。

| 文件 | 内容 |
| --- | --- |
| `10-6a.mol` | 从工作簿提取的结构输入 |
| `10-6a.out` | 逐原子化学位移、原子编号，以及文件末尾的原始模型输出 |
| `10-6a_1H.log` | 按升序排列的 ¹H 位移，每行一个 ppm 值 |
| `10-6a_13C.log` | 按升序排列的 ¹³C 位移，每行一个 ppm 值 |
| `nmrnet.log` | 当前分子的准备和推理日志 |

任务状态与结果校验信息保存在 `data/.nmr-workbench/state.sqlite3`。预测位移可用于谱图分析，实验误差需基于有明确原子归属的实测位移评估。

## 命令行预测

也可以直接读取工作簿并输出 Excel。下面的命令只预测 `10-6a`：

```bash
.venv/bin/python -B tools/predict_xlsx.py data/10/10.xlsx \
  --only 10-6a --output /tmp/10-6a_results.xlsx
```

## 项目结构

```text
.
├── run.sh          网页服务和任务导入入口
├── sites/dist/     网页界面
├── sites/src/      Python 后端
├── sites/tests/    自动化测试
├── data/10/        示例工作簿
├── model/upstream/ NMRNet 上游代码
├── model/weights/  本地模型文件位置
└── tools/          命令行批量预测工具
```

使用 `--data-root` 可把工作簿与预测结果保存在其他数据目录。

## 模型来源

项目的核磁预测基于 Xu 等人发表的 NMRNet。 [研究论文](https://doi.org/10.1038/s43588-025-00783-z) · [上游仓库](https://github.com/Colin-Jay/NMRNet) · [上游许可](model/upstream/LICENSE)
