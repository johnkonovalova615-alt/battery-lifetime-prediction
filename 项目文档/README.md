# 电池寿命预测项目 README

本项目围绕锂电池循环寿命早期预测展开，已经完成从科研实验到部署入口固化的完整闭环。当前工程侧的主入口已升级为 `v2` 双版本部署方案，不再是单一的旧版 `100` 圈模型，而是明确保留两条对外口径：

- `V2-100圈高精度版`：面向已拥有前 `100` 圈数据的场景，优先追求预测精度。
- `V2-80圈平衡版`：面向只具备前 `80` 圈数据，或更关注未知协议泛化稳健性的场景。

## 当前项目状态

项目目前可以分成四个结果层级理解：

1. `Phase 1`：Baseline 建模，建立宏观特征基准线。
2. `Phase 2`：双粒度特征融合与精度提升，得到单域最优主结果。
3. `Phase 3`：可解释性、结果固化与工程部署，形成第一版可用预测服务。
4. `Phase 4`：跨数据集、跨协议与早期窗口泛化验证，并最终固化为 `v2` 双入口部署。

当前部署所采用的最终口径来自 `Phase 4D`：

- `100` 圈高精度版：`ExtraTrees @ top12`
- `80` 圈平衡版：`ExtraTrees @ full18`

对应部署文件位于：

- [predictor.py](/D:/电池寿命预测项目/predictor.py)
- [app.py](/D:/电池寿命预测项目/app.py)
- [run_predict.py](/D:/电池寿命预测项目/run_predict.py)
- [deployment_profiles_v2.json](/D:/电池寿命预测项目/model_artifacts/deployment_profiles_v2.json)

## 2026-04-20 重跑结果快照

本轮已经按顺序重跑部署模型和主要实验链条，当前报告与产品交付统一引用以下结果：

| 模块 | 当前推荐口径 |
|------|--------------|
| Phase 2 主结果 | `Voting Ensemble @ 1.1*median+anchors, R2=0.8589, MAPE=10.21%` |
| Phase 2 上限探索 | `Voting Ensemble @ median, R2=0.8964` |
| Phase 4B 早期窗口 | `80` 圈双向最稳，`avg R2=0.9008, min R2=0.8994` |
| Phase 4C 协议留出 | `Phase2 Voting @ ee12, R2(log10)=0.8512, MAPE=9.75%` |
| Phase 4D 部署依据 | `100` 圈全局最强，`80` 圈为提前量与稳健性平衡窗口 |

更完整的报告和产品交付说明见：[项目交付总览_2026-04-20重跑版.md](/D:/电池寿命预测项目/项目文档/项目交付总览_2026-04-20重跑版.md)。

## 部署版本说明

### V2-100圈高精度版

- `profile_key`: `window100_high_accuracy`
- 所需最少圈数：`100`
- 模型：`ExtraTrees`
- 特征数：`12`
- Phase 4D 留出验证参考：`R2(log10)=0.8321, MAPE=11.49%`
- 适用场景：样本已经具备足够早期循环信息，希望在部署时尽量贴近最终精度上限

### V2-80圈平衡版

- `profile_key`: `window80_balanced`
- 所需最少圈数：`80`
- 模型：`ExtraTrees`
- 特征数：`18`
- Phase 4D 留出验证参考：`R2(log10)=0.8285, MAPE=11.79%`
- 适用场景：想更早给出预测，或者希望在未见协议场景下保留更稳健的平衡口径

### 自动选择逻辑

部署入口已经实现按可用圈数自动选 profile：

- 可用圈数 `>= 100`：默认选 `window100_high_accuracy`
- 可用圈数 `>= 80` 且 `< 100`：自动降级到 `window80_balanced`
- 可用圈数 `< 80`：当前不予预测，并给出明确报错

## 双版本切换流程

这两个版本不是“同一个模型的参数切换”，而是两套已经提前训练好的部署 profile。在运行时，系统会根据可用圈数决定应该调用哪一套模型、哪一套特征窗口和哪一份元数据。

```mermaid
flowchart TD
    A["上传电池 JSON"] --> B["读取 summary.cycle_index"]
    B --> C{"可用圈数 >= 100 ?"}
    C -- 是 --> D["选择 window100_high_accuracy"]
    C -- 否 --> E{"可用圈数 >= 80 ?"}
    E -- 是 --> F["选择 window80_balanced"]
    E -- 否 --> G["返回错误：至少需要 80 圈"]

    D --> H["按前 100 圈提取特征"]
    F --> I["按前 80 圈提取特征"]

    H --> J["加载 100 圈专属模型<br/>window100_high_accuracy_v2.pkl"]
    I --> K["加载 80 圈专属模型<br/>window80_balanced_v2.pkl"]

    J --> L["输出预测寿命、置信区间、SHAP"]
    K --> L
```

要点说明：

- 切换的不是展示文案，而是整条预测链路。
- `100` 圈版只看前 `100` 圈数据，不会因为样本有 `491` 圈就额外使用后面的信息。
- `80` 圈版只看前 `80` 圈数据，适合更早部署。
- 同一个样本在 `80` 圈版和 `100` 圈版下，得到的结果可能不同，因为特征窗口和模型本身都不同。

## 快速启动

建议在项目根目录 `D:\电池寿命预测项目` 下运行以下命令。

### 1. 安装依赖

```bash
pip install numpy pandas matplotlib scikit-learn xgboost joblib shap streamlit
```

### 2. 查看可用部署版本

```bash
python run_predict.py --profiles
```

### 3. 命令行单样本预测

默认自动选择 profile：

```bash
python run_predict.py --input "FastCharge (1)\FastCharge_000000_CH19_structure.json"
```

显式指定 `80` 圈平衡版：

```bash
python run_predict.py --input "FastCharge (1)\FastCharge_000000_CH19_structure.json" --profile window80_balanced
```

### 4. 批量预测

```bash
python run_predict.py --batch "FastCharge (1)" --output results_phase4\batch_predictions_v2.csv
```

批量输出会额外写出以下部署信息：

- `profile_key`
- `profile_display_name`
- `required_cycles`
- `available_cycles`
- `predicted_cycles`
- `confidence_interval`

### 5. 启动 Web Demo

```bash
python -m streamlit run app.py
```

说明：

- 本机如果 `streamlit` 命令未加入 `PATH`，请优先使用 `python -m streamlit run app.py`
- 启动成功后，一般会在浏览器打开 `http://localhost:8501`

## Web Demo 当前能力

当前 [app.py](/D:/电池寿命预测项目/app.py) 已同步到 `v2` 逻辑，上传 JSON 后会自动完成：

- 识别样本可用圈数
- 给出推荐 profile
- 支持手动切换 `80/100` 圈部署版本
- 输出预测寿命和置信区间
- 生成单样本 SHAP 解释图
- 展示本次提取到的特征值明细

## 已完成的工程验证

目前已经完成以下实际验证：

- `predictor.py / run_predict.py / app.py / phase4_final_model_export.py` 已通过 `py_compile`
- 已新增最小回归测试：[tests/test_regression.py](/D:/电池寿命预测项目/tests/test_regression.py)
- 回归测试覆盖 v2 模型加载、`run_predict.py --profiles`、样例预测值和 `<80` 圈拒绝逻辑
- 真实样本 `FastCharge_000000_CH19_structure.json` 默认会走 `window100_high_accuracy`
- 同一真实样本在手动指定 `window80_balanced` 时也可正常预测
- 将样本截断到 `90` 圈时，系统会自动降级到 `window80_balanced`
- 将样本截断到 `50` 圈时，系统会明确报错“至少需要 80 圈才能预测”

运行回归测试：

```bash
python -m unittest discover -s tests -v
```

## 目录说明

- `FastCharge (1)/`：FastCharge 风格 JSON 数据集
- `results_phase1/`：第一阶段结果
- `results_phase2/`：第二阶段结果
- `results_phase3/`：第三阶段结果
- `results_phase4/`：第四阶段泛化实验结果
- `model_artifacts/`：当前部署模型与元数据
- `项目文档/`：项目说明文档、实验方案和使用指南

## 关键文件

- [predictor.py](/D:/电池寿命预测项目/predictor.py)：统一预测入口，支持 v2 双 profile 和 v1 回退
- [run_predict.py](/D:/电池寿命预测项目/run_predict.py)：命令行预测工具
- [app.py](/D:/电池寿命预测项目/app.py)：Streamlit Web Demo
- [requirements.txt](/D:/电池寿命预测项目/requirements.txt)：当前严格复现后的固定依赖版本
- [环境固化说明.md](/D:/电池寿命预测项目/项目文档/环境固化说明.md)：Python 环境、依赖版本和 pickle 兼容说明
- [tests/test_regression.py](/D:/电池寿命预测项目/tests/test_regression.py)：最小部署回归测试
- [phase4_final_model_export.py](/D:/电池寿命预测项目/phase4_final_model_export.py)：Phase 4 最终模型导出脚本
- [第四阶段实验方案_协议与早期圈数二维泛化验证.md](/D:/电池寿命预测项目/项目文档/第四阶段实验方案_协议与早期圈数二维泛化验证.md)：第四阶段研究文档
- [项目交付总览_2026-04-20重跑版.md](/D:/电池寿命预测项目/项目文档/项目交付总览_2026-04-20重跑版.md)：重跑后的报告与产品交付口径
- [项目成果总表.md](/D:/电池寿命预测项目/项目文档/项目成果总表.md)：Phase 2 + Phase 4 结果总表与推荐引用口径
- [最终交付说明.md](/D:/电池寿命预测项目/项目文档/最终交付说明.md)：验收、运行、复现和维护说明

## 建议的下一步

环境固化、最小回归测试、成果总表和最终交付说明已经完成。如果继续推进，优先级最高的工程动作有两项：

1. 将 Web Demo 的关键页面截图整理成答辩/验收材料。
2. 基于 [项目成果总表.md](/D:/电池寿命预测项目/项目文档/项目成果总表.md) 生成答辩 PPT 的结果页。
