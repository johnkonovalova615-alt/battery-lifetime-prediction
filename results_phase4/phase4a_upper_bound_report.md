# 第四阶段 A 上限探索报告

这份报告用于补充第四阶段主实验结果。

- 主实验口径：保持源域筛选 + 外部迁移评估，不直接对目标域做权重调优。
- 上限探索口径：允许基于既定外部迁移任务，对模型超参数与加权融合做定向优化。
- 因此本报告中的结果应被理解为“可达到的上限参考”，而不是默认主结果。

## 单向最优上限

- 组合：`ee12 RandomForest + ee12 RandomForest`
- 权重：`0.6000, 0.4000`
- `FastCharge -> Severson`：`R2(log10)=0.8935`，`MAPE=9.55%`
- `Severson -> FastCharge`：`R2(log10)=0.8302`，`MAPE=11.35%`
- 双向平均 `R2(log10)`：`0.8618`
- 双向最小 `R2(log10)`：`0.8302`

## 双向平均最优上限

- 组合：`ee12 RandomForest + top8 XGBoost`
- 权重：`0.6000, 0.4000`
- `FastCharge -> Severson`：`R2(log10)=0.8809`，`MAPE=9.85%`
- `Severson -> FastCharge`：`R2(log10)=0.8584`，`MAPE=10.53%`
- 双向平均 `R2(log10)`：`0.8697`
- 双向最小 `R2(log10)`：`0.8584`

## 双向下限最优上限

- 组合：`ee12 RandomForest + ee12 XGBoost`
- 权重：`0.3333, 0.6667`
- `FastCharge -> Severson`：`R2(log10)=0.8681`，`MAPE=10.63%`
- `Severson -> FastCharge`：`R2(log10)=0.8636`，`MAPE=10.38%`
- 双向平均 `R2(log10)`：`0.8659`
- 双向最小 `R2(log10)`：`0.8636`

## 结论

- 最优单向上限来自 `单向最优上限`，`FastCharge -> Severson R2(log10)=0.8935`。
- 最优双向平均上限来自 `双向平均最优上限`，`avg R2(log10)=0.8697`。
- 最优双向下限上限来自 `双向下限最优上限`，`min R2(log10)=0.8636`。