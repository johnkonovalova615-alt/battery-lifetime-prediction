# SOTA 对比表

用途：作为 Scientific Reports 论文的 Introduction、Discussion、Supplementary positioning 参考材料。  
核心原则：**不把不同数据集、不同窗口、不同划分方式的结果简单排成一个“谁更强”的排行榜**，而是强调比较口径。

## 一、建议的论文定位

这篇论文最稳的定位不是：

> Our method outperforms all previous methods.

而是：

> Compared with many studies that mainly report single-dataset or random-split performance, this study emphasizes cross-dataset transfer, leave-one-protocol-out validation, early-window sensitivity, and deployment-profile stability.

中文理解就是：

> 本文的价值不在于宣称“绝对最高分”，而在于证明这套早周期寿命预测框架在**换数据集、换协议、缩短窗口、面向部署**时依然保持可用。

## 二、扩展 Related Work 对比

| 类别 | 代表工作 | 任务 / 数据背景 | 主要方法 | 与本项目的关系 |
|---|---|---|---|---|
| 经典早周期寿命预测 | Severson et al., *Nature Energy* (2019) | fast-charge cells, cycle life prediction | handcrafted dQ features + regularized regression | 本项目的重要起点，继承“早周期特征预测寿命”的主线 |
| 闭环快充优化 | Attia et al., *Nature* (2020) | fast-charging protocol optimization | closed-loop optimization + early prediction | 本项目与其共享 FastCharge 背景，但重点从闭环优化转向泛化验证 |
| 特征工程 + 机器学习 | Fei et al., *Energy* (2021) | early battery lifetime prediction | handcrafted features + ML pipeline | 与本项目接近，但本项目增加跨数据集与协议留出验证 |
| 电压曲线 / 差分特征 | Jiang & Song, *Batteries* (2023) | discharge-voltage-curve-based prediction | curve features + data-driven ML | 支持“可解释特征仍然有效”的论点 |
| 图形特征 CNN | He et al., *Applied Energy* (2024) | first-100-cycle lifetime prediction | graphical features + CNN | 说明深度模型在固定窗口下可获得强精度，但未直接覆盖本文的协议留出验证主线 |
| 早周期综述 | Yang et al., *Applied Energy* (2024) | review of early-cycle lifetime prediction | review | 可作为本文定位依据：现有研究多关注方法和精度，标准化跨域验证仍不足 |
| 特征工程 + 深度学习 | Zhao et al., *Applied Energy* (2024) | RUL / early-life prediction | feature engineering + sparse autoencoder + Transformer | 与本文一样重视特征，但本文更强调验证链与部署口径 |
| 生成式预训练模型 | Hu et al., *Nature Communications* (2026) | degradation / knee / EOL tasks | generative pre-trained transformer | 代表更强深度学习方向；本文不直接与其做“绝对分数”对抗，而强调轻量、可复现和协议泛化验证 |
| transfer learning / small sample | Lu et al., *Batteries* (2025) | small-sample capacity prediction | multi-feature transfer learning | 可用于说明跨域和小样本问题正在成为主流关注点 |
| hybrid physics-informed | Nascimento et al., *Scientific Reports* (2023) | battery prognosis | hybrid Bayesian physics-informed neural network | 可用于说明另一条研究路线是物理-数据融合；本文属于结构化特征 + 严格验证路线 |

## 三、本项目最稳的比较结论

建议在论文里坚持以下表述，不要轻易改成“全领域 SOTA”：

1. 本项目的**主优势是验证设计**，不是单一模型架构创新。
2. 本项目在以下四个维度形成了较完整的证据链：
   - 跨数据集迁移
   - 留一协议泛化
   - 早周期窗口敏感性
   - 双部署版本稳定性
3. 因为不同论文使用的数据集、寿命定义、输入窗口和指标不一致，**不宜直接声称全面优于所有已有方法**。

## 四、建议写进正文的安全表述

可直接用于 Introduction / Discussion 的表述：

> Existing early-life prediction studies have demonstrated promising performance using handcrafted health indicators, voltage-curve features, convolutional or transformer-based deep models, and hybrid physics-informed frameworks. However, many reported results are still tied to single-dataset evaluation, fixed early-cycle windows, or random-split validation. The present study complements this literature by organizing the evaluation around dataset transfer, leave-one-protocol-out extrapolation, early-window sensitivity, and multi-seed deployment stability.

对应中文：

> 现有早周期寿命预测研究已经在手工健康特征、电压曲线特征、卷积/Transformer 深度模型以及物理-数据融合框架上取得了较好结果。然而，许多工作仍主要报告单数据集、固定早周期窗口或随机划分下的性能。本文的补充贡献在于围绕数据集迁移、留一协议外推、早周期窗口敏感性和多随机种子部署稳定性组织验证。

## 五、当前引用建议

优先保留并在正文中使用这些文献：

- Severson et al., *Nature Energy* (2019): https://doi.org/10.1038/s41560-019-0356-8
- Attia et al., *Nature* (2020): https://doi.org/10.1038/s41586-020-1994-5
- Fei et al., *Energy* (2021): https://doi.org/10.1016/j.energy.2021.120205
- Jiang & Song, *Batteries* (2023): https://doi.org/10.3390/batteries9080413
- He et al., *Applied Energy* (2024): https://doi.org/10.1016/j.apenergy.2023.122048
- Yang et al., *Applied Energy* review (2024): https://doi.org/10.1016/j.apenergy.2024.124171
- Nascimento et al., *Scientific Reports* (2023): https://doi.org/10.1038/s41598-023-33018-0
- Lu et al., *Batteries* (2025): https://doi.org/10.3390/batteries11020062
- Zhao et al., *Applied Energy* (2024): https://doi.org/10.1016/j.apenergy.2023.122325
- Hu et al., *Nature Communications* (2026): https://doi.org/10.1038/s41467-025-66819-0

## 六、审稿风险提醒

如果论文里写成下面这种句子，风险较高：

> Our model achieves better performance than all previous methods.

更稳的写法是：

> Rather than claiming universal superiority under incomparable settings, this study focuses on whether early-cycle lifetime prediction remains useful under cross-dataset transfer, protocol holdout, and deployment-oriented window constraints.
