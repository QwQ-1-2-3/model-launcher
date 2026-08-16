# -*- coding: utf-8 -*-
"""双击诊断入口（无控制台窗口）。检查环境并写入 诊断.log，然后尝试启动程序。"""
import sys
import traceback
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LOG = BASE_DIR / "诊断.log"


def main():
    lines = [f"Python: {sys.executable}", f"Version: {sys.version}", ""]
    try:
        import tkinter
        from tkinter import messagebox
        root = tkinter.Tk()
        root.withdraw()
        root.update()
        root.destroy()
        lines.append("[1] tkinter OK")

        import themes, core, app
        lines.append("[2] modules OK")

        LOG.write_text("\n".join(lines), encoding="utf-8")
        messagebox.showinfo("诊断", "环境检查通过，即将启动程序。\n\n如果程序仍未出现，请把 诊断.log 发给助手。")

        from app import main as app_main
        app_main()
        lines.append("[3] app exited normally")
        LOG.write_text("\n".join(lines), encoding="utf-8")
    except Exception:
        lines.append(traceback.format_exc())
        try:
            LOG.write_text("\n".join(lines), encoding="utf-8")
        except Exception:
            pass
        try:
            from tkinter import messagebox
            messagebox.showerror(
                "诊断失败",
                f"错误已写入：\n{LOG}\n\n{traceback.format_exc()[-1500:]}",
            )
        except Exception:
            pass


if __name__ == "__main__":
    main()
