# TMG-TRL 代码发布说明

本目录整理了文本引导的多粒度轨迹表示学习方法：整轨对齐G、多正例空间区间定位S、同路线分段耗时匹配T，以及Random/G/GS/GT/GST消融、两城三项下游任务和冻结模型的S/T直接评估。

- 方法实现：`libcity/model/local_phrase_interval.py`、`libcity/executor/local_alignment_hook.py`、`libcity/model/trajectory_embedding/BERT.py`。
- 最终训练入口：`scripts/run_downstream_ablation_v1.py`。不要把被其导入的旧版上游脚本独立入口误作最终训练协议。
- 冻结模型推理：`bash tools/run_direct_eval.sh 0 1`。四组均做S/T评估，不训练。
- 真实CSV作图：`python tools/plot_direct_eval.py --summary log2/st_direct_eval/mean_sd.csv`，脚本不内嵌实验结果，不生成替代实测的数值。
- 数据目录、监督构建与历史资产要求：`docs/DATA.md`；协议与边界：`docs/REPRODUCIBILITY.md`。

先读英文README安装依赖，再运行：

```bash
python tools/check_release.py
python scripts/selfcheck_downstream_ablation_v1.py
python tools/direct_eval/selftest.py
```

自检使用合成数据，不等于真实模型复现。原始数据、用户信息、checkpoint、训练日志和历史评分文件均未随代码发布。数据和模型恢复后才可运行正式实验；依赖版本清单不是原服务器的精确环境锁定文件。

本发布目录保留START继承的MIT许可证和来源说明。改动原工程路径的部分仅发生于发布副本，并记录在 `docs/SOURCE_MANIFEST.json`。没有修改原START项目，也没有启动真实预训练、微调或下游重跑。

## 最终版精简

发布目录不保留cache2、log2空目录；运行时自动创建。已移除semantic_anchors、LOCO配置、早期独立实验入口和未使用的模型/任务注册。保留的历史命名脚本是最终入口实际导入的辅助模块，旧独立实验main入口已删除。

共享BERT与executor中的部分关闭分支仍随公共实现保留，避免改变checkpoint结构和随机初始化顺序。它们不是单独发布的实验方案。源码精简会改变历史回执的代码指纹；不能把旧回执篡改为新源码指纹。精确复核历史回执请使用原研究工程，当前精简版的真实checkpoint兼容性尚未在服务器验证。
