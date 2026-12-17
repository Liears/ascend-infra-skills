# 本地仓库审计

在仓库根目录运行以下命令。

~~~bash
python skills/ascend-open-source-finder/scripts/audit_repo.py ./candidate --json
~~~

先将候选项目放在 `./candidate`。审计只检查本地文件，适配线索仍需在目标设备上验证。

查看[技能说明](../SKILL.md)。
