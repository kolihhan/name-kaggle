# NTL · 单轮研究
一个单位：推进一个可证伪的改动，或读回一个确切的未决回执。

## Inputs
- 入口：[BRANCH_INDEX.md](BRANCH_INDEX.md) 上的活跃 ref 和实时 HEAD。
- 固定：[RULES.md](RULES.md) 与 [Kaggle Research Lessons V2](https://github.com/kolihhan/kolihhan/blob/main/KAGGLE_RESEARCH_LESSONS.md)。
- 动态：[STATUS.md](STATUS.md) 的当前回执和 Next Queue；只开当前项所指的 Actions、Kaggle 证据或允许使用的验证样本。

## Process
1. 先区分运行中、已受理待查分、最终有分和验证失败。状态不明确只对账，不重复启动。
2. 看同条件失败样本，执行一个与未决操作不冲突的就绪项；记录比较基线、唯一改动、指标和放弃条件。
3. 按既有免费与提交门槛执行；只有确切版本和官方回执能推进相应阶段。

## Output / Check
只更新 [STATUS.md](STATUS.md) 当前段及对应队列项。另一位读者应能从 run/版本回到证据，并区分 .730 参考、作者公开分、我方正式分和同样本实验。证据不足只标未知，不写巡检流水。
