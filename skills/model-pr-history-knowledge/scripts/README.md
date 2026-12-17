# 上游历史检索

在仓库根目录运行以下命令。

~~~bash
python skills/model-pr-history-knowledge/scripts/mine_pr_history.py --repo ./upstream --model deepseek-v4 --limit 40
~~~

准备包含提交历史的上游仓库 `./upstream`。浅克隆可能漏掉早期改动。如果没有命中，先核对本地历史和模型别名。

查看[技能说明](../SKILL.md)。
