# 第二阶段实验报告：特征融合精度提升

## 1. 核心指标
- **最终最佳模型**: Voting Ensemble
- **最佳特征集**: 1.1*median+anchors (8 维)
- **平均 R² (CV-5 Fold)**: 0.8589
- **MAPE**: 10.21%

## 2. 各模型最佳结果
- **Random Forest**: R²=0.8115 | 特征集=1.1*median+anchors | 特征数=8
- **ExtraTrees**: R²=0.8350 | 特征集=1.1*median+anchors | 特征数=8
- **XGBoost**: R²=0.8072 | 特征集=all | 特征数=15
- **SVR**: R²=0.8510 | 特征集=median | 特征数=8
- **Bagging SVR**: R²=0.8531 | 特征集=median | 特征数=8
- **NuSVR**: R²=0.8512 | 特征集=median | 特征数=8
- **Voting Ensemble**: R²=0.8589 | 特征集=1.1*median+anchors | 特征数=8

## 3. 上限探索
- **最好上限口径**: Voting Ensemble @ median
- **Stratified regression-style 5-fold R²**: 0.8964
- **上限特征数**: 8

## 4. 结论
标准可比口径下，Bagging SVR 已经把二阶段结果继续抬高；上限探索口径下，Voting / Bagging 一类集成模型可以进一步逼近 0.9。
但在当前样本量与现有特征条件下，严格、稳定且不带明显选择偏差的结果仍主要集中在 0.85 左右，0.89+ 更适合作为上限参考而不是主结果。 