# 部署文档检查

在仓库根目录运行以下命令。

~~~bash
python skills/model-deployment-runbook/scripts/check_deploy_doc.py ./DEPLOY.md
~~~

将部署手册放在 `./DEPLOY.md`。根据输出逐项检查硬编码路径和缺失章节，修订后重新运行。文档检查通过后仍需在新环境验证部署。

查看[技能说明](../SKILL.md)。
