@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "GRADIO_ANALYTICS_ENABLED=False"
where python >nul 2>nul
if errorlevel 1 (
  echo [错误] 未找到 python，请先安装 Python 3.10+ 并加入 PATH。
  pause
  exit /b 1
)
echo 正在启动 MOSS Image Gateway ... 首次加载模型约需 1 分钟。
echo 停止服务请按 Ctrl+C。
python -m moss_gateway %*
if errorlevel 1 (
  echo.
  echo [错误] 网关异常退出，请查看上方日志。
  pause
)
endlocal
