# 压测对比

在仓库根目录运行以下命令。

~~~bash
python skills/llm-serving-auto-benchmark/scripts/compare_results.py --template > rows.json
~~~

将输出保存为 `rows.json`，用实测数据替换示例行，再执行下方命令。对比前先核对工作负载与 SLA。

~~~bash
python skills/llm-serving-auto-benchmark/scripts/compare_results.py rows.json
~~~

查看[技能说明](../SKILL.md)。
