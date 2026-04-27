# Cover Letter Draft for Scientific Reports

[Date]

Dear Editors,

We are pleased to submit our manuscript entitled **"Early-cycle lithium-ion battery lifetime prediction under dataset and protocol shifts: a validation-focused study"** for consideration as an Article in *Scientific Reports*.

Early prediction of lithium-ion battery lifetime is important for reducing ageing-test duration and accelerating battery screening. However, many predictive models are primarily evaluated under random or single-dataset splits, which may overestimate practical performance when cells are drawn from different datasets or unseen charging protocols. In this work, we develop a reproducible early-cycle lifetime prediction framework and evaluate it under progressively stricter validation settings.

The main contribution of this study is a validation chain that includes within-dataset prediction, cross-dataset transfer, early-window sensitivity, leave-one-protocol-out testing and multi-seed deployment stability. The framework achieved R2 = 0.8589 and MAPE = 10.21% under within-dataset validation. Cross-dataset transfer from FastCharge to Severson reached R2(log10) = 0.8850, while leave-one-protocol-out validation retained R2(log10) = 0.8512 and MAPE = 9.75%. A protocol-aware early-window analysis further showed that 80 cycles were sufficient to enter a robust deployment regime, with only marginal performance gains at 100 cycles.

We believe this manuscript is suitable for *Scientific Reports* because it provides a clear, reproducible and broadly relevant data-driven framework for battery lifetime prediction. The work is intended to be accessible to readers in battery research, applied machine learning and engineering prognostics, and the validation design directly addresses generalization under realistic dataset and protocol shifts.

The manuscript has not been published and is not under consideration elsewhere. All authors have approved the submission. The authors declare no competing interests. Data and code availability statements are included in the manuscript, and the associated processed results and reproducibility materials are available through the public project repository at [https://github.com/johnkonovalova615-alt/battery-lifetime-prediction](https://github.com/johnkonovalova615-alt/battery-lifetime-prediction). A DOI-backed archive will be minted for the final submission snapshot before manuscript submission.

Thank you for considering our manuscript. We look forward to your response.

Sincerely,

[Corresponding Author Name]  
[Affiliation]  
[Email Address]
