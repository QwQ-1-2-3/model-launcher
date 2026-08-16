# -*- coding: utf-8 -*-
"""一键清理项目多余文件并打包为 exe。

用法：
  1. 双击本文件，或
  2. cmd 执行：py -3 打包exe.py
"""
import shutil
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
BUILD_NAME = "LocalModelLauncher"   # PyInstaller 内部使用 ASCII 名称，避免兼容问题
NAME = "本地模型启动器"

# 项目生成过程中产生的多余/旧版文件
JUNK_FILES = [
    "test.txt",
    "crlf_test.txt",
    "main.py",                 # v1 旧入口，已被 run_app.py 替代
    "run.bat",
    "启动小程序.bat",
    "启动小程序.vbs",
    "打包exe.bat",
    "诊断运行.bat",
    "检查打包环境.bat",
    "诊断.py",                 # 保留 诊断.pyw 即可
    "诊断.log",
    "启动错误.log",
]


def remove(path: Path):
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists() or path.is_symlink():
            path.unlink()
            print(f"  已清理：{path.name}")
    except Exception as exc:
        print(f"  跳过：{path}（{exc}）")


def create_desktop_shortcut(exe: Path):
    """在桌面创建 exe 快捷方式；失败不影响打包结果。"""
    def ps_quote(value):
        return str(value).replace("'", "''")

    try:
        # 用引号避免路径空格/中文问题；单引号路径转义为 PowerShell 的 ''
        ps = (
            f"$ws = New-Object -ComObject WScript.Shell; "
            f"$s = $ws.CreateShortcut($env:USERPROFILE + '\\Desktop\\本地模型启动器.lnk'); "
            f"$s.TargetPath = '{ps_quote(exe)}'; "
            f"$s.WorkingDirectory = '{ps_quote(exe.parent)}'; "
            f"$s.Description = '本地模型启动器 (llama.cpp)'; "
            f"$s.Save()"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
            capture_output=True, timeout=20, check=True,
        )
        print("  已在桌面创建快捷方式：本地模型启动器.lnk")
    except Exception as exc:
        print(f"  桌面快捷方式创建失败（可忽略）：{exc}")


def main():
    print("== 第 1 步：清理项目多余文件 ==")
    for name in JUNK_FILES:
        remove(BASE_DIR / name)
    for name in ("build", "dist", f"{BUILD_NAME}.spec"):
        p = BASE_DIR / name
        if p.exists():
            print(f"  清理旧构建产物：{name}")
            remove(p)

    print("\n== 第 2 步：检查打包依赖 ==")
    for pkg in ("pyinstaller", "pystray", "pillow"):
        try:
            subprocess.run([sys.executable, "-m", "pip", "show", pkg],
                           capture_output=True, check=True)
        except Exception:
            print(f"正在安装 {pkg} ...")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", pkg,
                 "-i", "https://pypi.tuna.tsinghua.edu.cn/simple"]
            )

    print("\n== 第 3 步：打包 exe ==")
    subprocess.check_call([
        sys.executable, "-m", "PyInstaller",
        "-F", "-w", "--noconfirm", "--clean",
        "--name", BUILD_NAME,
        "--collect-submodules", "pystray",
        "--collect-submodules", "PIL",
        "run_app.py",
    ], cwd=str(BASE_DIR))

    dist = BASE_DIR / "dist"
    dist.mkdir(exist_ok=True)
    built_exe = dist / f"{BUILD_NAME}.exe"
    exe = dist / f"{NAME}.exe"
    try:
        if exe.exists():
            exe.unlink()
    except Exception as exc:
        print(f"  旧 exe 删除失败（可忽略）：{exc}")
    if built_exe.exists():
        try:
            built_exe.rename(exe)
            print(f"  已重命名为：{exe.name}")
        except Exception as exc:
            print(f"  exe 重命名失败（可忽略）：{exc}")
            exe = built_exe
    for name in ("models_config.json", "settings.json"):
        src = BASE_DIR / name
        if src.exists():
            shutil.copy2(src, dist / name)
            print(f"  已复制：{name}")

    readme = dist / "使用说明.txt"
    readme.write_text(
        "本地模型启动器（llama.cpp）\n\n"
        "1. 双击 本地模型启动器.exe 启动。\n"
        "2. exe 同目录的 models_config.json 保存模型参数，settings.json 保存皮肤设置。\n"
        "3. logs 目录保存运行日志，reports 目录保存测速/评测报告。\n"
        "4. 建议将整个 dist 文件夹复制到 D:\\model_launcher 之外的独立目录使用。\n",
        encoding="utf-8",
    )

    if not exe.exists():
        print(f"[错误] 未找到打包结果：{exe}")
        input("按回车键退出……")
        return

    print("\n== 第 4 步：创建桌面快捷方式 ==")
    create_desktop_shortcut(exe)

    print(f"\n打包完成：{exe}")
    print("已生成使用说明：dist\\使用说明.txt")
    input("按回车键退出……")


if __name__ == "__main__":
    main()
