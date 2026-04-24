# release 级清理说明

本次清理采用**非破坏式**方案：不直接删除原工程里的 `scratch/`、`tmp/` 和中间材料，而是生成一份干净的 `release_bundle/`，作为公开发布和对外交付候选版本。

## 一、为什么这样做

- 避免误删你后续还可能回看的中间脚本和探索结果。
- 让“研究工作区”和“对外交付包”分开，后续更容易维护。
- 公开发布前，只需要继续在 `release_bundle/` 上补 `README.md`、`LICENSE`、`CITATION.cff` 即可。

## 二、release_bundle 当前保留内容

- 核心实验脚本
- 部署入口：
  - `predictor.py`
  - `app.py`
  - `run_predict.py`
  - `run_strict_rebuild.py`
- `requirements.txt`
- `model_artifacts/`
- `results_phase4/`
- `tests/`
- `项目文档/Scientific_Reports投稿材料/`
- 正式稿与交付文档

## 三、当前不放入 release_bundle 的内容

- `.idea/`
- `__pycache__/`
- `scratch/`
- `tmp/`
- `FastCharge (1)/`
- `data-driven-prediction-of-battery-cycle-life-before-capacity-degradation-master/`
- `results_phase1/`
- `results_phase2/`
- `results_phase3/`
- 各类本地运行日志

## 四、对应脚本

- 生成脚本：[prepare_release_bundle.py](/D:/电池寿命预测项目/prepare_release_bundle.py)

运行命令：

```powershell
python prepare_release_bundle.py
```

## 五、下一步建议

如果后面要真做 GitHub / Zenodo release，建议继续补：

1. 根目录 `README.md`
2. `LICENSE`
3. `CITATION.cff`
4. 原始数据下载说明
5. Data / Code Availability 中的正式公开链接
