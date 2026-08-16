# -*- coding: utf-8 -*-
"""带错误捕获的启动入口：启动失败时写入 启动错误.log 并弹窗提示。"""
import sys
import traceback
from pathlib import Path

if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent
ERROR_LOG = BASE_DIR / "启动错误.log"


def main():
    try:
        from app import main as app_main
        app_main()
    except Exception:
        try:
            ERROR_LOG.write_text(traceback.format_exc(), encoding="utf-8")
        except Exception:
            pass
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(
                0,
                f"程序启动失败，错误已写入：\n{ERROR_LOG}\n\n{traceback.format_exc()[-1500:]}",
                "本地模型启动器 - 启动失败",
                0x10,
            )
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()
