# 勇猛之路：二战 · QQ Battlebot

本地识别 1v1、2v2 战报和卡组截图，生成等压对比图和六维火力图。也可作为 QQ 群机器人运行。识别结果受截图清晰度和游戏版本影响，建议核对等级和卡牌。

## 本地出图

使用 Python 3.11 和微软雅黑或 Noto Sans CJK 字体。把截图放在 input/report.png，在仓库根目录打开 Windows PowerShell 执行以下命令。

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    $env:LPI_SKILL_DIR = "$PWD\road-to-valor-lpi"
    New-Item -ItemType Directory -Force outputs
    Set-Location app
    ..\.venv\Scripts\python.exe live_preview.py --dry-run ../input/report.png --out ../outputs

本地模式无需 QQ 凭据。数据足够时生成 lpi.png 和 firepower.png。战报出图会截取并显示原图中的玩家昵称，公开分享前请按需打码。请勿提交原图、日志或调试数据。

## QQ 机器人

在根目录 .env 写入一行 QQ_APP_ID=你的应用ID，按 [部署指南](README-部署.md) 配置 secrets/app_secret 并启动 Compose。机器人通过 QQ 平台接收图片和发送结果。OCR 调试默认关闭，手动启用会保存敏感截图，请谨慎操作。

## 许可

原创代码采用 [MIT](LICENSE) 许可。非官方项目，游戏名称、卡牌美术及游戏素材归原权利人所有，不在 MIT 授权范围内。
