# 性能分析

在仓库根目录运行以下命令。

~~~bash
python skills/npu-profiler-analysis/scripts/analyze_profile.py ./ASCEND_PROFILER_OUTPUT --top 10 --json
~~~

将路径换成已导出的性能采集目录。`--top 10` 限制算子表的展示行数。比较两次采集前，请先核对采集窗口和负载。

查看[技能说明](../SKILL.md)。
