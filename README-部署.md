# 勇猛之路战报机器人 · Qu605 / QTS 5.2.9

这个包是 **Linux amd64 的 Compose 源码部署包**，包含 Windows 已实测版本的识别器、卡库、图表和常驻连接程序。不是 QPKG，也不是可直接导入的镜像 tar。首次构建需要 NAS 能访问 Docker Hub、Debian 软件源和 PyPI；运行时只需能访问 QQ API 和 QQ 图片服务器。无须路由器端口映射。

## 第一次安装

1. 在 QNAP App Center 安装或启动 Container Station 3。用 File Station 把 ZIP 解压到私有共享文件夹，例如 `/share/Container/qq-battlebot`。确保 `compose.yaml` 在该目录下。
2. 在本地网络通过 SSH 登录 NAS。下面的命令需要有 Docker 和 chown 权限的管理员终端。若实际路径不同，请替换第一行。**不要在聊天中发 AppSecret。**
   
   ```sh
   cd /share/Container/qq-battlebot
   uname -m
   docker compose version
   ```
   
   `uname -m` 应显示 `x86_64`。
3. 在同一目录创建密钥文件。执行命令后，等提示，再输入原来 Windows 版用的 AppSecret 并回车；输入不回显。下面命令只新建密钥，已存在时不会覆盖。
   
   ```sh
   (
     set -eu
     umask 077
     mkdir -p secrets
     chmod 700 secrets
     if [ -e secrets/app_secret ]; then
       printf '%s\n' '密钥文件已存在，未覆盖。'
       exit 0
     fi
     trap 'stty echo' EXIT
     trap 'exit 130' INT TERM
     printf '%s' 'QQ AppSecret（不回显）：'
     stty -echo
     IFS= read -r secret
     stty echo
     printf '\n'
     [ -n "$secret" ]
     printf '%s\n' "$secret" > secrets/app_secret
     unset secret
     chown 12001:12001 secrets/app_secret
     chmod 600 secrets/app_secret
   )
   ```
4. 先构建，再关闭 Windows 上的试算窗口，然后启动容器：
   
   ```sh
   docker compose build
   docker compose up -d
   docker compose logs -f qq-battlebot
   ```
   
   构建内置离线测试；通过后容器才启动。也可以在 Container Station 里看日志。
5. 首次启动时，日志会显示 10 分钟有效的 **配对码**。只在准备绑定的那一个 QQ 群里直接 @机器人发 `配对 日志中的数字`。配对无需引用图片。以 NAS 日志里的「配对成功」为准；机器人不会为了配对主动在群里发消息。超时可重启容器重新取码。这是一次性操作，之后不会再要口令。
6. 群里回复一张完整战报图，@机器人发 **分析**。确认文字、等压图和六边形图都显示。建议再做一次 `docker compose restart` 后复测，验证配对保留。NAS 关机或失去网络时，机器人不可用。

## 日常维护和回退

- 看近期日志：`docker compose logs --tail=50 qq-battlebot`。不会记录群消息、图片链接或密钥；截图和临时绘图不持久化。
- 停止 NAS 版：`docker compose stop`。之后可以临时重开 Windows 版。不要把两边同时运行。
- 使用同一目录和项目名升级：放入新版本源码（保留 secrets），运行 `docker compose up -d --build`。已有的群绑定保存在专用卷里。不要删除数据卷，否则需要重新配对。
- 服务只处理已配对 QQ 群中明确 @ 机器人、引用一张截图并发「分析」的消息。不访问群历史，不挂载 NAS 其他共享目录。
- 镜像内置的是目前的卡库，不能保证最新版游戏所有新卡均可识别。运行不需要 OpenAI API Key。
