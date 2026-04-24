# Supplementary Figures 说明

本文档记录本次新增的 3 张补充图，供论文正文、补充材料和答辩说明统一引用。

## Supplementary Figure S1

- 文件：
  - `figures/Supplementary_Figure_S1_prediction_scatter.png`
  - `figures/Supplementary_Figure_S1_prediction_scatter.svg`
- 含义：
  - 左图展示最佳跨数据集迁移设置下的真实寿命与预测寿命散点。
  - 右图展示最佳留一协议设置下的真实寿命与预测寿命散点。
- 目标：
  - 回答审稿人关于“模型是否只是整体指标漂亮，但个体样本不跟对角线”的质疑。

## Supplementary Figure S2

- 文件：
  - `figures/Supplementary_Figure_S2_residual_distribution.png`
  - `figures/Supplementary_Figure_S2_residual_distribution.svg`
- 含义：
  - 展示最佳跨数据集与最佳协议留出设置的残差分布和绝对百分比误差分布。
- 目标：
  - 回答“误差是否系统性偏高/偏低、是否存在长尾误差”的问题。

## Supplementary Figure S3

- 文件：
  - `figures/Supplementary_Figure_S3_protocol_error_rank.png`
  - `figures/Supplementary_Figure_S3_protocol_error_rank.svg`
- 含义：
  - 左图按协议族给出 MAPE 排序。
  - 右图展示协议样本数与协议级误差的关系。
- 目标：
  - 回答“协议留出结果是否被少样本协议干扰”“哪些协议最难预测”的问题。

## 推荐写法

可在正文或回复审稿意见时这样使用：

> Supplementary Figure S1 shows that the best transfer and protocol-holdout settings still preserve a clear monotonic alignment between actual and predicted cycle life at the sample level.

> Supplementary Figure S2 indicates that the error distribution is centered without severe systematic bias, while Supplementary Figure S3 clarifies that protocol-level variability is partly associated with small held-out protocol groups.
