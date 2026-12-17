# 容量分析

在仓库根目录运行以下命令。

~~~bash
python skills/llm-serving-capacity-planner/scripts/capacity_analyzer.py server.log --requests 2048 8192 32768 --json
~~~

准备服务启动日志 `server.log`，分别估算三种请求长度下的容量。容量估算无法保证对应并发下的响应时延。

查看[技能说明](../SKILL.md)。
