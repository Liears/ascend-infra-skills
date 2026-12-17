# 算力估算

在仓库根目录运行以下命令。

~~~bash
python skills/ascend-compute-simulation/scripts/model_compute_sim.py --config ./config.json --batch 4 --seq 128
~~~

使用待分析模型的 `config.json`。示例设定批量为 4、序列长度为 128。估算结果描述计算量，实际吞吐需要单独测量。

查看[技能说明](../SKILL.md)。
