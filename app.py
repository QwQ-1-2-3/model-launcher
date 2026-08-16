# -*- coding: utf-8 -*-
"""本地模型快速启动器 v2 —— 仅限 llama.cpp。"""

import math
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from tkinter import (
    Tk, Frame, Label, Entry, Listbox, Text, Scrollbar, Canvas, Toplevel,
    messagebox, filedialog, colorchooser, simpledialog, ttk, StringVar, BooleanVar,
    END, NORMAL, DISABLED, LEFT, RIGHT, TOP, BOTTOM, BOTH, X, Y, W, E,
)

import core
from themes import THEMES, DEFAULT_THEME, get_theme

# ---------------------------------------------------------------
# 可复用的小组件
# ---------------------------------------------------------------
class ModelLauncherApp:
    def __init__(self, root: Tk):
        self.root = root
        self.root.title("本地模型快速启动器 · llama.cpp")
        self.root.geometry("1180x840")
        self.root.minsize(1000, 720)

        self.settings = core.load_settings()
        self.theme_name = self.settings.get("theme", DEFAULT_THEME)
        if self.theme_name not in THEMES and self.theme_name != "自定义":
            self.theme_name = DEFAULT_THEME
        self.custom_theme = self.settings.get("custom_theme") or None
        if self.theme_name == "自定义" and not isinstance(self.custom_theme, dict):
            self.theme_name = DEFAULT_THEME
        base_theme_name = self.theme_name if self.theme_name != "自定义" else DEFAULT_THEME
        merged_theme = dict(get_theme(base_theme_name))
        if self.theme_name == "自定义" and isinstance(self.custom_theme, dict) and self.custom_theme:
            merged_theme.update(self.custom_theme)
        self.theme = merged_theme
        self.theme_names = list(THEMES.keys())
        if self.custom_theme and "自定义" not in self.theme_names:
            self.theme_names.append("自定义")
        self.tray_available = False
        try:
            import pystray
            from PIL import Image, ImageDraw
            self.pystray = pystray
            self.Image = Image
            self.ImageDraw = ImageDraw
            self.tray_available = True
        except Exception:
            pass
        self.tray_icon = None
        self.models = core.load_models()
        if self.settings.get("import_on_start", True):
            try:
                core.import_launchers()
                self.models = core.load_models()
                self.settings["import_on_start"] = False
                core.save_settings(self.settings)
            except Exception:
                pass
        self.processes = {}
        self.current_id = None
        self._loading = False
        self._closing = False
        self._speed_thread = None
        self._bench_thread = None
        self._tune_thread = None
        self._cancel_tune = threading.Event()
        self._cancel_bench = threading.Event()
        self._tune_stop_requested = False
        self.last_bench_scores = None
        self.tooltip = None
        self._visible_models_cache = []
        self._list_model_ids = []
        self._tray_tip_shown = False
        self._gpu_last = (None, None, None)
        self._gpu_last_time = 0.0
        self._managed_procs = set()  # 调优/评测临时进程注册表，退出时统一清理
        self._log_meta = None

        self.tk_entries = []
        self.tk_texts = []
        self.tk_listboxes = []
        self.tk_canvases = []
        self.tk_combos = []
        self.score_labels = {}

        self._build_vars()
        self._build_ui()
        self.apply_theme()
        self.refresh_model_list()
        if self.models:
            initial_id = self.settings.get("last_model_id", "")
            target = next((m for m in self.models if m.get("id") == initial_id), self.models[0])
            self.select_model_by_id(target["id"])
        else:
            self.load_model_to_ui(None)

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.after(800, self.poll_processes)
        if self.tray_available and self.settings.get("close_to_tray", False):
            self.root.after(1000, self.create_tray_icon)
        if self.settings.get("auto_start", False):
            self.root.after(1200, self.apply_auto_start)

    # ----------------------------------------------------------
    # 变量
    # ----------------------------------------------------------
    def _build_vars(self):
        v = {}
        for name in (
            "name", "exec_path", "model_path", "host", "port",
            "ctx_size", "parallel", "ngl", "flash_attn", "cache_type",
            "threads", "threads_batch", "batch_size", "ubatch_size",
            "temp", "top_p", "top_k", "min_p", "presence_penalty",
            "repeat_penalty", "reasoning", "reasoning_preserve", "api_key",
              "spec_type", "spec_draft_n_max", "draft_p_min",
              "spec_ngram_n_min", "spec_ngram_n_max",
              "n_cpu_moe", "mmap", "mlock", "no_kv_offload",
              "extra_args",
        ):
            v[name] = StringVar(master=self.root)
        self.vars = v

    # ----------------------------------------------------------
    # 主题
    # ----------------------------------------------------------
    def apply_theme(self):
        t = self.theme
        self.root.configure(bg=t["bg"])
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure("App.TFrame", background=t["bg"])
        style.configure("Panel.TFrame", background=t["panel"])
        style.configure("Panel2.TFrame", background=t["panel2"])
        style.configure("Card.TFrame", background=t["card"])
        style.configure("Card2.TFrame", background=t["card2"])

        style.configure("App.TLabel", background=t["bg"], foreground=t["text"], font=("Microsoft YaHei UI", 10))
        style.configure("Panel.TLabel", background=t["panel"], foreground=t["text"], font=("Microsoft YaHei UI", 10))
        style.configure("PanelTitle.TLabel", background=t["panel"], foreground=t["text"], font=("Microsoft YaHei UI", 14, "bold"))
        style.configure("CardTitle.TLabel", background=t["card"], foreground=t["text"], font=("Microsoft YaHei UI", 11, "bold"))
        style.configure("Card.TLabel", background=t["card"], foreground=t["text"], font=("Microsoft YaHei UI", 10))
        style.configure("CardMuted.TLabel", background=t["card"], foreground=t["muted"], font=("Microsoft YaHei UI", 9))
        style.configure("Muted.TLabel", background=t["bg"], foreground=t["muted"], font=("Microsoft YaHei UI", 9))
        style.configure("Hint.TLabel", background=t["panel"], foreground=t["muted"], font=("Microsoft YaHei UI", 9))
        style.configure("TCheckbutton", background=t["panel"], foreground=t["text"],
                        font=("Microsoft YaHei UI", 9))
        style.map("TCheckbutton", background=[("active", t["panel"])])

        style.configure("TEntry", fieldbackground=t["entry_bg"], foreground=t["text"], insertcolor=t["text"],
                        bordercolor=t["border"], lightcolor=t["border"], darkcolor=t["border"], padding=7)
        style.map("TEntry", bordercolor=[("focus", t["accent"])],
                  lightcolor=[("focus", t["accent"])], darkcolor=[("focus", t["accent"])])

        style.configure("TCombobox", fieldbackground=t["entry_bg"], background=t["entry_bg"],
                        foreground=t["text"], bordercolor=t["border"], padding=7)
        style.map("TCombobox", fieldbackground=[("readonly", t["entry_bg"])],
                  foreground=[("readonly", t["text"])], bordercolor=[("focus", t["accent"])])

        style.configure("Accent.TButton", background=t["accent"], foreground="#ffffff",
                        font=("Microsoft YaHei UI", 10, "bold"), borderwidth=0, padding=(18, 10))
        style.map("Accent.TButton", background=[("active", t["accent2"]), ("pressed", t["accent2"])])
        style.configure("Success.TButton", background=t["green2"], foreground="#ffffff",
                        font=("Microsoft YaHei UI", 10, "bold"), borderwidth=0, padding=(16, 10))
        style.map("Success.TButton", background=[("active", t["green"])])
        style.configure("Danger.TButton", background="#4a2020", foreground="#ff9a9a",
                        font=("Microsoft YaHei UI", 10), borderwidth=0, padding=(14, 10))
        style.map("Danger.TButton", background=[("active", "#5d2929")])
        style.configure("Ghost.TButton", background=t["panel2"], foreground=t["text"],
                        font=("Microsoft YaHei UI", 10), borderwidth=0, padding=(14, 10))
        style.map("Ghost.TButton", background=[("active", t["card2"])])

        style.configure("TNotebook", background=t["bg"], borderwidth=0)
        style.configure("TNotebook.Tab", background=t["panel"], foreground=t["muted"],
                        font=("Microsoft YaHei UI", 10, "bold"), padding=(22, 11), borderwidth=0)
        style.map("TNotebook.Tab", background=[("selected", t["accent"])],
                  foreground=[("selected", "#ffffff")])

        style.configure("TProgressbar", background=t["accent"], troughcolor=t["panel2"])

        for w in self.tk_entries:
            try:
                w.configure(bg=t["entry_bg"], fg=t["text"], insertbackground=t["text"],
                            highlightbackground=t["border"], highlightcolor=t["accent"])
            except Exception:
                pass
        for w in self.tk_texts:
            try:
                w.configure(bg=t["log_bg"], fg=t["log_fg"], insertbackground=t["text"])
            except Exception:
                pass
        for w in self.tk_listboxes:
            try:
                w.configure(bg=t["panel2"], fg=t["text"], selectbackground=t["accent"],
                            selectforeground="#ffffff")
            except Exception:
                pass
        for w in self.tk_canvases:
            try:
                w.configure(bg=t["bg"])
            except Exception:
                pass
        if hasattr(self, "status_dot"):
            self.status_canvas.configure(bg=t["bg"])
            self.update_header_status()
        if hasattr(self, "radar_canvas"):
            self.radar_canvas.configure(bg=t["card"])
            if self.last_bench_scores:
                self.draw_radar(self.last_bench_scores)
        self.refresh_model_list()

    def on_theme_changed(self, event=None):
        name = self.theme_var.get()
        self.theme_name = name
        base_name = name if name != "自定义" else DEFAULT_THEME
        self.theme = dict(get_theme(base_name))
        if name == "自定义" and self.custom_theme:
            self.theme.update(self.custom_theme)
        self.settings["theme"] = name
        save_error = ""
        try:
            core.save_settings(self.settings)
        except Exception as exc:
            save_error = f"（皮肤设置保存失败：{exc}）"
        self.apply_theme()
        self.app_status.config(text=f"已切换皮肤：{name}{save_error}")

    def on_custom_theme(self):
        """打开自定义皮肤编辑窗口。"""
        t = self.custom_theme or get_theme(self.theme_name)
        labels = [
            ("窗口背景", "bg"),
            ("侧边栏", "panel"),
            ("卡片", "card"),
            ("强调色", "accent"),
            ("文字", "text"),
            ("辅助文字", "muted"),
        ]
        win = Toplevel(self.root)
        win.title("自定义皮肤")
        win.configure(bg=t.get("bg", self.theme["bg"]))
        win.geometry("430x360")
        win.resizable(False, False)
        values = {key: str(t.get(key, self.theme.get(key, "#000000"))) for _, key in labels}

        rows = []
        for i, (text, key) in enumerate(labels):
            ttk.Label(win, text=text, style="App.TLabel").grid(row=i, column=0, sticky=W, padx=20, pady=8)
            entry = Entry(win, width=14, bg="#ffffff", fg="#000000", insertbackground="#000000")
            entry.insert(0, values[key])
            entry.grid(row=i, column=1, padx=8, pady=8)
            ttk.Button(win, text="选择", style="Ghost.TButton",
                       command=lambda k=key, e=entry: self._pick_color(k, e)).grid(row=i, column=2, padx=8)
            rows.append((key, entry))

        def save_custom():
            theme = {"name": "自定义"}
            for key, entry in rows:
                val = entry.get().strip()
                if not val.startswith("#"):
                    val = "#" + val.lstrip("#")
                if len(val) != 7 or any(c not in "0123456789abcdefABCDEF" for c in val[1:]):
                    messagebox.showerror("颜色格式错误", f"{key} 应为 #RRGGBB 格式（如 #4f8cff）")
                    return
                theme[key] = val
            # 派生其他颜色
            theme.setdefault("panel2", theme["panel"])
            theme.setdefault("card2", theme["card"])
            theme.setdefault("accent2", theme["accent"])
            theme.setdefault("green", "#22c55e")
            theme.setdefault("green2", "#166b3b")
            theme.setdefault("red", "#ef4444")
            theme.setdefault("amber", "#f59e0b")
            theme.setdefault("border", theme["panel2"])
            theme.setdefault("entry_bg", theme["bg"])
            theme.setdefault("log_bg", theme["bg"])
            theme.setdefault("log_fg", theme["muted"])
            theme.setdefault("select_bg", theme["accent"])
            self.custom_theme = theme
            self.settings["custom_theme"] = theme
            self.settings["theme"] = "自定义"
            self.theme_name = "自定义"
            self.theme = theme
            if "自定义" not in self.theme_names:
                self.theme_names.append("自定义")
            self.theme_combo.configure(values=self.theme_names)
            self.theme_var.set("自定义")
            save_error = ""
            try:
                core.save_settings(self.settings)
            except Exception as exc:
                save_error = f"（自定义皮肤保存失败：{exc}）"
            self.apply_theme()
            win.destroy()
            self.app_status.config(text=f"自定义皮肤已保存{save_error}")

        ttk.Button(win, text="保存并应用", style="Accent.TButton", command=save_custom).grid(
            row=len(labels), column=0, columnspan=3, pady=16)

    def _pick_color(self, key, entry):
        initial = entry.get().strip()
        if len(initial) != 7 or not initial.startswith("#") or \
                any(c not in "0123456789abcdefABCDEF" for c in initial[1:]):
            initial = "#000000"
        _, color = colorchooser.askcolor(initial, title="选择颜色")
        if color:
            entry.delete(0, END)
            entry.insert(0, color)

    def _ui_call(self, callback, *args):
        """从后台线程安全地回到 Tk 主线程；窗口关闭后自动忽略。"""
        try:
            self.root.after(0, callback, *args)
        except Exception:
            pass

    # ----------------------------------------------------------
    # 系统设置：开机自启 / 托盘
    # ----------------------------------------------------------
    def on_system_settings_changed(self):
        close_to_tray = bool(self.var_close_tray.get())
        auto_start = bool(self.var_auto_start.get())
        self.settings["close_to_tray"] = close_to_tray and self.tray_available
        self.settings["auto_start"] = auto_start
        try:
            core.save_settings(self.settings)
        except Exception as exc:
            self.app_status.config(text=f"系统设置保存失败：{exc}")
        self.apply_auto_start()
        if not self.settings["close_to_tray"] and self.tray_icon is not None:
            try:
                self.tray_icon.stop()
            except Exception:
                pass
            self.tray_icon = None
        if self.settings["close_to_tray"] and self.tray_available and self.tray_icon is None:
            self.create_tray_icon()

    def _startup_lnk_path(self):
        appdata = os.environ.get("APPDATA", "")
        if not appdata:
            return None
        return Path(appdata) / "Microsoft/Windows/Start Menu/Programs/Startup/本地模型启动器.lnk"

    def _run_powershell_shortcut(self, link, target, arguments=""):
        def ps_quote(value):
            return str(value).replace("'", "''")

        working_dir = str(core.BASE_DIR)
        ps = (
            f"$ws = New-Object -ComObject WScript.Shell; "
            f"$s = $ws.CreateShortcut('{ps_quote(link)}'); "
            f"$s.TargetPath = '{ps_quote(target)}'; "
            f"$s.Arguments = '{ps_quote(arguments)}'; "
            f"$s.WorkingDirectory = '{ps_quote(working_dir)}'; "
            f"$s.Save()"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
            capture_output=True, timeout=20, check=True,
        )

    def apply_auto_start(self):
        if os.name != "nt":
            return
        link = self._startup_lnk_path()
        if link is None:
            return
        try:
            if self.settings.get("auto_start"):
                if getattr(sys, "frozen", False):
                    target = sys.executable
                    arguments = ""
                else:
                    pythonw = Path(sys.executable).with_name("pythonw.exe")
                    target = str(pythonw if pythonw.exists() else Path(sys.executable))
                    arguments = f'"{core.BASE_DIR / "启动小程序.pyw"}"'
                link.parent.mkdir(parents=True, exist_ok=True)
                self._run_powershell_shortcut(str(link), target, arguments)
            else:
                if link.exists():
                    link.unlink()
        except Exception as exc:
            self.app_status.config(text=f"开机自启设置失败：{exc}")

    def _tray_image(self):
        img = self.Image.new("RGB", (64, 64), self.theme["accent"])
        d = self.ImageDraw.Draw(img)
        d.ellipse((8, 8, 56, 56), fill=self.theme["panel2"])
        d.text((20, 18), "L", fill="white")
        return img

    def create_tray_icon(self):
        if not self.tray_available or self.tray_icon is not None:
            return
        try:
            menu = self.pystray.Menu(
                self.pystray.MenuItem("显示主窗口", self._tray_show, default=True),
                self.pystray.MenuItem("退出程序", self._tray_quit),
            )
            icon = self.pystray.Icon("llama_launcher", self._tray_image(), "本地模型启动器", menu)
            icon.run_detached()
            self.tray_icon = icon
        except Exception:
            self.tray_available = False
            if hasattr(self, "close_tray_check"):
                self.close_tray_check.configure(state="disabled")
                self.var_close_tray.set(False)

    def _tray_show(self, icon=None, item=None):
        self._ui_call(self._restore_from_tray)

    def _restore_from_tray(self):
        self.root.deiconify()
        self.root.state("normal")
        self.root.lift()
        self.root.focus_force()

    def _tray_quit(self, icon=None, item=None):
        # pystray 回调在后台线程，切回 Tk 主线程再读取/保存界面变量
        self._ui_call(self._tray_quit_on_main)

    def _tray_quit_on_main(self):
        if self._closing:
            return
        self._closing = True
        self._cancel_tune.set()
        self._cancel_bench.set()
        self.stop_all()
        try:
            self.save_current_model()
            self.settings["theme"] = self.theme_name
            self.settings["last_model_id"] = self.current_id or ""
            core.save_settings(self.settings)
            core.save_models(self.models)
        except Exception:
            pass
        if self.tray_icon is not None:
            try:
                self.tray_icon.stop()
            except Exception:
                pass
        self.root.destroy()

    # ----------------------------------------------------------
    # 界面
    # ----------------------------------------------------------
    def _build_ui(self):
        t = self.theme
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        main = ttk.Frame(self.root, style="App.TFrame")
        main.grid(row=0, column=0, sticky="nsew")

        # ------- 左侧栏 -------
        sidebar = ttk.Frame(main, style="Panel.TFrame", width=360)
        sidebar.pack(side=LEFT, fill=Y)
        sidebar.pack_propagate(False)

        ttk.Label(sidebar, text="本地模型启动器", style="PanelTitle.TLabel").pack(anchor=W, padx=20, pady=(22, 4))
        ttk.Label(sidebar, text="llama.cpp · Local Model Launcher", style="Hint.TLabel").pack(anchor=W, padx=20, pady=(0, 12))

        search_frame = ttk.Frame(sidebar, style="Panel.TFrame")
        search_frame.pack(fill=X, padx=14, pady=(0, 10))
        self.search_var = StringVar(master=self.root)
        self.search_entry = Entry(
            search_frame, textvariable=self.search_var, bg=t["entry_bg"], fg=t["text"],
            insertbackground=t["text"], highlightthickness=1,
            highlightbackground=t["border"], highlightcolor=t["accent"],
            relief="flat", font=("Microsoft YaHei UI", 10),
        )
        self.search_entry.pack(fill=X, ipady=5)
        self.search_entry.bind("<KeyRelease>", self.on_search_models)
        self.tk_entries.append(self.search_entry)

        list_frame = ttk.Frame(sidebar, style="Panel.TFrame")
        list_frame.pack(fill=BOTH, expand=True, padx=14, pady=(0, 12))
        self.model_listbox = Listbox(
            list_frame, bg=t["panel2"], fg=t["text"], selectbackground=t["accent"],
            selectforeground="#ffffff", highlightthickness=0, borderwidth=0,
            font=("Microsoft YaHei UI", 10), activestyle="none", selectmode="extended",
        )
        self.model_listbox.pack(side=LEFT, fill=BOTH, expand=True)
        list_scroll = Scrollbar(list_frame, command=self.model_listbox.yview)
        list_scroll.pack(side=RIGHT, fill=Y)
        self.model_listbox.configure(yscrollcommand=list_scroll.set)
        self.model_listbox.bind("<<ListboxSelect>>", self.on_select_model)
        self.model_listbox.bind("<Double-Button-1>", self.on_list_double_click)
        self.model_listbox.bind("<Motion>", self.on_list_hover)
        self.model_listbox.bind("<Leave>", self.on_list_leave)
        self.tk_listboxes.append(self.model_listbox)

        btn_grid = ttk.Frame(sidebar, style="Panel.TFrame")
        btn_grid.pack(fill=X, padx=14, pady=(0, 8))
        ttk.Button(btn_grid, text="＋ 添加模型", style="Accent.TButton", command=self.on_add_model).pack(
            side=LEFT, fill=X, expand=True, padx=(0, 6))
        ttk.Button(btn_grid, text="－ 删除", style="Danger.TButton", command=self.on_delete_model).pack(side=RIGHT)

        btn_grid2 = ttk.Frame(sidebar, style="Panel.TFrame")
        btn_grid2.pack(fill=X, padx=14, pady=(0, 6))
        ttk.Button(btn_grid2, text="⟳ 导入/刷新启动器", style="Ghost.TButton",
                   command=self.on_import_launchers).pack(side=LEFT, fill=X, expand=True, padx=(0, 6))
        ttk.Button(btn_grid2, text="▶ 批量启动", style="Success.TButton",
                   command=self.on_batch_start).pack(side=RIGHT)

        btn_grid3 = ttk.Frame(sidebar, style="Panel.TFrame")
        btn_grid3.pack(fill=X, padx=14, pady=(0, 8))
        ttk.Button(btn_grid3, text="导出配置", style="Ghost.TButton",
                   command=self.on_export_configs).pack(side=LEFT, fill=X, expand=True, padx=(0, 4))
        ttk.Button(btn_grid3, text="导入配置", style="Ghost.TButton",
                   command=self.on_import_configs).pack(side=LEFT, fill=X, expand=True, padx=4)
        ttk.Button(btn_grid3, text="■ 全部停止", style="Danger.TButton",
                   command=self.on_stop_all).pack(side=RIGHT)

        self.sidebar_summary = ttk.Label(sidebar, text="共 0 个 · 运行 0 个", style="Hint.TLabel")
        self.sidebar_summary.pack(anchor=W, padx=20, pady=(0, 4))
        self.gpu_label = ttk.Label(sidebar, text="GPU：未检测", style="Hint.TLabel")
        self.gpu_label.pack(anchor=W, padx=20, pady=(0, 8))

        ttk.Label(sidebar, text="皮肤设置", style="Hint.TLabel").pack(anchor=W, padx=20, pady=(0, 4))
        self.theme_var = StringVar(master=self.root, value=self.theme_name)
        self.theme_combo = ttk.Combobox(sidebar, textvariable=self.theme_var, state="readonly",
                                        values=self.theme_names, font=("Microsoft YaHei UI", 10))
        self.theme_combo.pack(fill=X, padx=14, pady=(0, 6))
        self.theme_combo.bind("<<ComboboxSelected>>", self.on_theme_changed)
        ttk.Button(sidebar, text="🎨 自定义皮肤", style="Ghost.TButton",
                   command=self.on_custom_theme).pack(fill=X, padx=14, pady=(0, 10))

        self.var_close_tray = BooleanVar(master=self.root, value=bool(self.settings.get("close_to_tray", False)))
        self.close_tray_check = ttk.Checkbutton(
            sidebar, text="关闭时最小化到系统托盘", variable=self.var_close_tray,
            command=self.on_system_settings_changed,
        )
        self.close_tray_check.pack(anchor=W, padx=18, pady=(0, 4))
        if not self.tray_available:
            self.close_tray_check.configure(state="disabled", text="关闭时最小化到托盘（需安装 pystray/pillow）")
            self.var_close_tray.set(False)

        self.var_auto_start = BooleanVar(master=self.root, value=bool(self.settings.get("auto_start", False)))
        self.auto_start_check = ttk.Checkbutton(
            sidebar, text="开机自动启动", variable=self.var_auto_start,
            command=self.on_system_settings_changed,
        )
        self.auto_start_check.pack(anchor=W, padx=18, pady=(0, 14))

        # ------- 右侧 -------
        right = ttk.Frame(main, style="App.TFrame")
        right.pack(side=RIGHT, fill=BOTH, expand=True)

        header = ttk.Frame(right, style="App.TFrame")
        header.pack(fill=X, padx=26, pady=(20, 10))
        self.status_canvas = Canvas(header, width=16, height=16, bg=t["bg"], highlightthickness=0)
        self.status_canvas.pack(side=LEFT, padx=(0, 10))
        self.status_dot = self.status_canvas.create_oval(2, 2, 14, 14, fill=t["muted"], outline="")
        self.tk_canvases.append(self.status_canvas)
        self.header_title = ttk.Label(header, text="未选择模型", style="App.TLabel",
                                      font=("Microsoft YaHei UI", 15, "bold"))
        self.header_title.pack(side=LEFT)
        self.status_text = ttk.Label(header, text="  未运行", style="Muted.TLabel")
        self.status_text.pack(side=LEFT, padx=(14, 0))
        ttk.Button(header, text="💾 保存配置", style="Ghost.TButton", command=self.on_save).pack(side=RIGHT)

        actions = ttk.Frame(right, style="App.TFrame")
        actions.pack(fill=X, padx=26, pady=(0, 8))
        self.btn_start = ttk.Button(actions, text="▶ 启动模型", style="Accent.TButton", command=self.on_start)
        self.btn_start.pack(side=LEFT, padx=(0, 8))
        self.btn_stop = ttk.Button(actions, text="■ 停止模型", style="Danger.TButton", command=self.on_stop)
        self.btn_stop.pack(side=LEFT, padx=(0, 8))
        self.btn_webui = ttk.Button(actions, text="🌐 打开 Web UI", style="Ghost.TButton", command=self.on_open_webui)
        self.btn_webui.pack(side=LEFT, padx=(0, 8))
        self.btn_copy_cmd = ttk.Button(actions, text="📋 复制启动命令", style="Ghost.TButton", command=self.on_copy_command)
        self.btn_copy_cmd.pack(side=LEFT)
        ttk.Label(actions, text="双击左侧模型可快速启动 / 停止", style="Muted.TLabel").pack(side=LEFT, padx=(14, 0))

        self.notebook = ttk.Notebook(right)
        self.notebook.pack(fill=BOTH, expand=True, padx=26, pady=(0, 14))
        self._build_config_tab()
        self._build_advanced_tab()
        self._build_test_tab()
        self._build_log_tab()

        status_bar = ttk.Frame(self.root, style="Panel.TFrame")
        status_bar.grid(row=1, column=0, sticky="ew")
        self.app_status = ttk.Label(status_bar, text="就绪", style="Hint.TLabel")
        self.app_status.pack(side=LEFT, padx=16, pady=5)

    def _section(self, parent, title, side=LEFT, padx=(0, 0)):
        card = ttk.Frame(parent, style="Card.TFrame")
        card.pack(side=side, fill=BOTH, expand=True, padx=padx, pady=8)
        ttk.Label(card, text=title, style="CardTitle.TLabel").pack(anchor=W, padx=18, pady=(14, 4))
        body = ttk.Frame(card, style="Card.TFrame")
        body.pack(fill=BOTH, expand=True, padx=18, pady=(0, 14))
        return card, body

    def _field(self, parent, row, label, var=None, widget=None, colspan=1, kind="entry"):
        ttk.Label(parent, text=label, style="Card.TLabel").grid(
            row=row, column=0, sticky=W, padx=(0, 10), pady=7)
        if kind == "entry":
            w = Entry(parent, textvariable=var, bg=self.theme["entry_bg"], fg=self.theme["text"],
                      insertbackground=self.theme["text"], highlightthickness=1,
                      highlightbackground=self.theme["border"], highlightcolor=self.theme["accent"],
                      relief="flat", font=("Microsoft YaHei UI", 10))
            self.tk_entries.append(w)
            w.grid(row=row, column=1, columnspan=colspan, sticky=W + E, pady=7, ipady=5)
            return w
        else:
            widget.grid(row=row, column=1, columnspan=colspan, sticky=W + E, pady=7, ipady=4)
            return widget

    def _combo(self, parent, var, values, width=None):
        cb = ttk.Combobox(parent, textvariable=var, state="readonly", values=values,
                          font=("Microsoft YaHei UI", 10))
        self.tk_combos.append(cb)
        return cb

    def _build_config_tab(self):
        tab = ttk.Frame(self.notebook, style="App.TFrame")
        self.notebook.add(tab, text="  模型配置  ")

        preset_card = ttk.Frame(tab, style="Card.TFrame")
        preset_card.pack(side="bottom", fill=X, padx=14, pady=(0, 12))
        ttk.Label(preset_card, text="配置方案 Presets（适合 Agent 多场景切换）", style="CardTitle.TLabel").pack(anchor=W, padx=18, pady=(12, 4))
        preset_row = ttk.Frame(preset_card, style="Card.TFrame")
        preset_row.pack(fill=X, padx=18, pady=(0, 12))
        self.preset_var = StringVar(master=self.root)
        self.preset_combo = ttk.Combobox(preset_row, textvariable=self.preset_var, state="readonly", width=34)
        self.preset_combo.pack(side=LEFT, padx=(0, 8))
        ttk.Button(preset_row, text="💾 保存当前为方案", style="Ghost.TButton",
                   command=self.on_save_preset).pack(side=LEFT, padx=4)
        ttk.Button(preset_row, text="应用", style="Accent.TButton",
                   command=self.on_apply_preset).pack(side=LEFT, padx=4)
        ttk.Button(preset_row, text="删除", style="Danger.TButton",
                   command=self.on_delete_preset).pack(side=LEFT, padx=4)

        cols = ttk.Frame(tab, style="App.TFrame")
        cols.pack(fill=BOTH, expand=True, padx=14, pady=(12, 0))

        left = ttk.Frame(cols, style="App.TFrame")
        left.pack(side=LEFT, fill=BOTH, expand=True)
        right = ttk.Frame(cols, style="App.TFrame")
        right.pack(side=LEFT, fill=BOTH, expand=True, padx=(14, 0))

        # 基础信息
        card, body = self._section(left, "基础信息", side=TOP)
        body.columnconfigure(1, weight=1)
        self._field(body, 0, "模型名称", var=self.vars["name"])
        self._field(body, 1, "可执行文件", var=self.vars["exec_path"], colspan=2)
        browse_exec = ttk.Button(body, text="浏览…", style="Ghost.TButton", command=self.on_browse_exec)
        browse_exec.grid(row=1, column=3, sticky=E, padx=(8, 0), pady=7)
        self._field(body, 2, "模型文件", var=self.vars["model_path"], colspan=2)
        browse_model = ttk.Button(body, text="浏览…", style="Ghost.TButton", command=self.on_browse_model)
        browse_model.grid(row=2, column=3, sticky=E, padx=(8, 0), pady=7)
        self._field(body, 3, "监听地址", var=self.vars["host"])
        self._field(body, 4, "端口", var=self.vars["port"])
        self._field(body, 5, "API Key", var=self.vars["api_key"])
        ttk.Label(body, text="提示：仅支持 llama.cpp / llama-server；无鉴权时 API Key 留空。", style="CardMuted.TLabel").grid(
            row=6, column=0, columnspan=4, sticky=W, pady=(8, 0))

        # 显存与上下文
        card, body = self._section(left, "显存与上下文", side=TOP)
        body.columnconfigure(1, weight=1)
        self._field(body, 0, "上下文大小", var=self.vars["ctx_size"])
        self._field(body, 1, "GPU 层数", var=self.vars["ngl"])
        self._field(body, 2, "并行数", var=self.vars["parallel"])
        self._field(body, 3, "Flash Attention", var=self.vars["flash_attn"], widget=self._combo(body, self.vars["flash_attn"], core.ON_OFF), kind="widget")
        self._field(body, 4, "KV Cache 量化", var=self.vars["cache_type"], widget=self._combo(body, self.vars["cache_type"], core.CACHE_OPTIONS), kind="widget")
        ttk.Label(body, text="提示：12GB 显存建议 KV Cache 使用 q4_0 / q8_0。", style="CardMuted.TLabel").grid(
            row=5, column=0, columnspan=2, sticky=W, pady=(8, 0))

        # 线程与批处理
        card, body = self._section(right, "线程与批处理", side=TOP)
        body.columnconfigure(1, weight=1)
        self._field(body, 0, "CPU 线程数", var=self.vars["threads"])
        self._field(body, 1, "批处理线程数", var=self.vars["threads_batch"])
        self._field(body, 2, "batch-size", var=self.vars["batch_size"])
        self._field(body, 3, "ubatch-size", var=self.vars["ubatch_size"])
        ttk.Label(body, text="提示：i9-13900HX 建议 threads=16、threads-batch=32。", style="CardMuted.TLabel").grid(
            row=4, column=0, columnspan=2, sticky=W, pady=(8, 0))

        # 采样参数
        card, body = self._section(right, "采样参数", side=TOP)
        body.columnconfigure(1, weight=1)
        self._field(body, 0, "temperature", var=self.vars["temp"])
        self._field(body, 1, "top-p", var=self.vars["top_p"])
        self._field(body, 2, "top-k", var=self.vars["top_k"])
        self._field(body, 3, "min-p", var=self.vars["min_p"])
        self._field(body, 4, "presence-penalty", var=self.vars["presence_penalty"])
        self._field(body, 5, "repeat-penalty", var=self.vars["repeat_penalty"])
        self._field(body, 6, "推理模式", var=self.vars["reasoning"], widget=self._combo(body, self.vars["reasoning"], core.ON_OFF), kind="widget")
        self._field(body, 7, "保留思考", var=self.vars["reasoning_preserve"], widget=self._combo(body, self.vars["reasoning_preserve"], core.ON_OFF), kind="widget")

    def _build_advanced_tab(self):
        tab = ttk.Frame(self.notebook, style="App.TFrame")
        self.notebook.add(tab, text="  MTP / 高级加速  ")

        cols = ttk.Frame(tab, style="App.TFrame")
        cols.pack(fill=BOTH, expand=True, padx=14, pady=(12, 0))
        left = ttk.Frame(cols, style="App.TFrame")
        left.pack(side=LEFT, fill=BOTH, expand=True)
        right = ttk.Frame(cols, style="App.TFrame")
        right.pack(side=LEFT, fill=BOTH, expand=True, padx=(14, 0))

        # MTP / 投机解码
        card, body = self._section(left, "MTP / 投机解码", side=TOP)
        body.columnconfigure(1, weight=1)
        self._field(body, 0, "投机类型", var=self.vars["spec_type"],
                    widget=self._combo(body, self.vars["spec_type"], core.SPEC_TYPES), kind="widget")
        self._field(body, 1, "草稿 token 数", var=self.vars["spec_draft_n_max"])
        self._field(body, 2, "draft-p-min", var=self.vars["draft_p_min"])
        self._field(body, 3, "ngram 最小匹配", var=self.vars["spec_ngram_n_min"])
        self._field(body, 4, "ngram 最大匹配", var=self.vars["spec_ngram_n_max"])
        ttk.Label(
            body,
            text="提示：draft-mtp 适合自带 MTP 头的 GGUF；ngram-mod 适合中文/结构化重复场景。\n"
                 "实测建议以自动调优和快速测速结果为准。",
            style="CardMuted.TLabel", wraplength=360, justify="left",
        ).grid(row=5, column=0, columnspan=2, sticky=W, pady=(10, 0))

        # 内存映射 / MoE
        card, body = self._section(right, "内存映射 / MoE 优化", side=TOP)
        body.columnconfigure(1, weight=1)
        self._field(body, 0, "MoE 专家放 CPU", var=self.vars["n_cpu_moe"])
        self._field(body, 1, "mmap", var=self.vars["mmap"],
                    widget=self._combo(body, self.vars["mmap"], core.ON_OFF), kind="widget")
        self._field(body, 2, "mlock", var=self.vars["mlock"],
                    widget=self._combo(body, self.vars["mlock"], core.ON_OFF), kind="widget")
        self._field(body, 3, "KV 不卸载到 GPU", var=self.vars["no_kv_offload"],
                    widget=self._combo(body, self.vars["no_kv_offload"], core.ON_OFF), kind="widget")
        ttk.Label(
            body,
            text="提示：32GB 内存 + 12GB 显存通常 mmap=on、mlock=off。\n"
                 "MoE 模型显存不足时可把部分专家放 CPU（如 21）。\n"
                 "KV 不卸载到 GPU 仅在显存严重不足时开启。",
            style="CardMuted.TLabel", wraplength=360, justify="left",
        ).grid(row=4, column=0, columnspan=2, sticky=W, pady=(10, 0))

        extra_card = ttk.Frame(tab, style="Card.TFrame")
        extra_card.pack(fill=X, padx=14, pady=(12, 12))
        ttk.Label(extra_card, text="其他高级启动参数", style="CardTitle.TLabel").pack(anchor=W, padx=18, pady=(12, 2))
        extra_body = ttk.Frame(extra_card, style="Card.TFrame")
        extra_body.pack(fill=X, padx=18, pady=(0, 12))
        extra_body.columnconfigure(1, weight=1)
        self._field(extra_body, 0, "额外参数", var=self.vars["extra_args"])
        ttk.Label(extra_body, text="例如：--jinja --metrics --rope-scaling yarn --rope-scale 2.0",
                  style="CardMuted.TLabel").grid(row=1, column=0, columnspan=2, sticky=W, pady=(8, 0))

    def _build_test_tab(self):
        tab = ttk.Frame(self.notebook, style="App.TFrame")
        self.notebook.add(tab, text="  测速 / 调优 / 评测  ")
        self.test_tab = tab
        self.test_tab_index = self.notebook.index(tab)

        columns = ttk.Frame(tab, style="App.TFrame")
        columns.pack(fill=BOTH, expand=True, padx=14, pady=12)

        left = ttk.Frame(columns, style="App.TFrame")
        left.pack(side=LEFT, fill=BOTH, expand=False)
        right = ttk.Frame(columns, style="App.TFrame")
        right.pack(side=LEFT, fill=BOTH, expand=True, padx=(14, 0))

        # 快速测速
        card, body = self._section(left, "⚡ 快速测速", side=TOP, padx=(0, 0))
        self.btn_test_speed = ttk.Button(body, text="开始快速测速", style="Success.TButton", command=self.on_quick_speed)
        self.btn_test_speed.pack(fill=X, pady=(0, 8))
        self.speed_labels = {}
        for key in ("生成速度", "提示处理", "耗时", "生成 token 数"):
            row = ttk.Frame(body, style="Card.TFrame")
            row.pack(fill=X, pady=4)
            ttk.Label(row, text=key, style="Card.TLabel").pack(side=LEFT)
            lab = ttk.Label(row, text="—", style="Card.TLabel", font=("Microsoft YaHei UI", 10, "bold"))
            lab.pack(side=RIGHT)
            self.speed_labels[key] = lab
        ttk.Label(body, text="仅发送 1 次短请求，用于日常快速检查。", style="CardMuted.TLabel").pack(anchor=W, pady=(6, 0))

        # 自动调优
        card, body = self._section(left, "🎯 一键自动调优", side=TOP, padx=(0, 0))
        self.btn_test_tune = ttk.Button(body, text="开始自动调优", style="Accent.TButton", command=self.on_auto_tune)
        self.btn_test_tune.pack(fill=X, pady=(0, 6))
        mode_row = ttk.Frame(body, style="Card.TFrame")
        mode_row.pack(fill=X, pady=(0, 6))
        ttk.Label(mode_row, text="调优模式", style="Card.TLabel").pack(side=LEFT, padx=(0, 8))
        self.tune_mode_var = StringVar(master=self.root, value="标准")
        self.tune_mode_combo = ttk.Combobox(mode_row, textvariable=self.tune_mode_var, state="readonly",
                                            values=["快速", "标准", "全面"], width=10)
        self.tune_mode_combo.pack(side=LEFT)
        ttk.Label(mode_row, text="快速≈5-10分钟 · 标准≈15-25分钟 · 全面≈20-40分钟",
                  style="CardMuted.TLabel").pack(side=LEFT, padx=8)
        self.tune_progress = ttk.Progressbar(body, maximum=100, mode="determinate")
        self.tune_progress.pack(fill=X, pady=6)
        self.tune_status = ttk.Label(body, text="按本机硬件与社区建议生成候选；标准/全面模式扫描上下文、MTP、思考、KV、MoE、线程、ngl、batch、FlashAttention、mmap、KV卸载。",
                                     style="CardMuted.TLabel", wraplength=330, justify="left")
        self.tune_status.pack(anchor=W, pady=(4, 0))
        self.tune_result = ttk.Label(body, text="", style="Card.TLabel", wraplength=330, justify="left")
        self.tune_result.pack(anchor=W, pady=(8, 0))

        # 全面评测
        card, body = self._section(right, "🧭 全方位性能评测", side=TOP, padx=(0, 0))
        top = ttk.Frame(body, style="Card.TFrame")
        top.pack(fill=X)
        self.btn_test_bench = ttk.Button(top, text="开始全方位评测", style="Accent.TButton", command=self.on_benchmark)
        self.btn_test_bench.pack(side=LEFT, padx=(0, 10))
        self.bench_progress = ttk.Progressbar(top, maximum=100, mode="determinate")
        self.bench_progress.pack(side=LEFT, fill=X, expand=True, pady=2)
        self.bench_status = ttk.Label(body, text="对生成速度、提示处理、响应延迟、输出质量、稳定性 5 个维度进行评分。",
                                      style="CardMuted.TLabel", wraplength=620, justify="left")
        self.bench_status.pack(anchor=W, pady=(8, 8))

        result_area = ttk.Frame(body, style="Card.TFrame")
        result_area.pack(fill=BOTH, expand=True)
        self.radar_canvas = Canvas(result_area, width=380, height=360, bg=self.theme["card"], highlightthickness=0)
        self.radar_canvas.pack(side=LEFT, padx=(0, 18), pady=6)
        self.tk_canvases.append(self.radar_canvas)
        score_panel = ttk.Frame(result_area, style="Card.TFrame")
        score_panel.pack(side=LEFT, fill=BOTH, expand=True)
        for name in ("生成速度", "提示处理", "响应延迟", "输出质量", "稳定性", "综合评分"):
            row = ttk.Frame(score_panel, style="Card.TFrame")
            row.pack(fill=X, pady=5)
            ttk.Label(row, text=name, style="Card.TLabel").pack(side=LEFT)
            lab = ttk.Label(row, text="—", style="Card.TLabel", font=("Microsoft YaHei UI", 12, "bold"))
            lab.pack(side=RIGHT)
            self.score_labels[name] = lab
        ttk.Label(score_panel, text="综合评分 = 生成30% + 提示15% + 延迟15% + 质量25% + 稳定15%",
                  style="CardMuted.TLabel", wraplength=320, justify="left").pack(anchor=W, pady=(6, 0))

    def _build_log_tab(self):
        tab = ttk.Frame(self.notebook, style="Panel.TFrame")
        self.notebook.add(tab, text="  运行日志  ")

        toolbar = ttk.Frame(tab, style="Panel.TFrame")
        toolbar.pack(fill=X, padx=16, pady=(12, 8))
        ttk.Label(toolbar, text="当前模型运行日志（每 2 秒自动刷新）", style="Panel.TLabel").pack(side=LEFT)
        ttk.Button(toolbar, text="打开日志文件", style="Ghost.TButton", command=self.on_open_log).pack(side=RIGHT)

        self.log_text = Text(
            tab, bg=self.theme["log_bg"], fg=self.theme["log_fg"], insertbackground=self.theme["text"],
            highlightthickness=0, borderwidth=0, font=("Consolas", 10), wrap="none", state=DISABLED,
        )
        self.tk_texts.append(self.log_text)
        y_scroll = Scrollbar(tab, command=self.log_text.yview)
        x_scroll = Scrollbar(tab, command=self.log_text.xview, orient="horizontal")
        self.log_text.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        y_scroll.pack(side=RIGHT, fill=Y, padx=(0, 14), pady=(0, 12))
        x_scroll.pack(side="bottom", fill=X, padx=14, pady=(0, 8))
        self.log_text.pack(fill=BOTH, expand=True, padx=(14, 0), pady=(0, 12))

    # ----------------------------------------------------------
    # 模型列表与编辑
    # ----------------------------------------------------------
    @staticmethod
    def _short_name(name):
        name = str(name or "未命名").strip()
        if len(name) <= 34:
            return name
        return name[:20] + " … " + name[-12:]

    def _visible_models(self):
        q = getattr(self, "search_var", None)
        q = q.get().strip().lower() if q else ""
        if not q:
            return list(self.models)
        return [
            m for m in self.models
            if q in str(m.get("name") or "").lower()
            or q in str(m.get("port") or "").lower()
            or q in str(m.get("model_path") or "").lower()
        ]

    def refresh_model_list(self):
        selected_id = self.current_id
        visible = self._visible_models()
        self._visible_models_cache = visible
        self._list_model_ids = [str(m.get("id")) for m in visible]
        self.model_listbox.delete(0, END)
        selected_index = None
        running_count = 0
        for i, m in enumerate(visible):
            running = self.is_running(m.get("id"))
            if running:
                running_count += 1
            prefix = "●  " if running else "○  "
            self.model_listbox.insert(END, prefix + self._short_name(m.get("name") or "未命名"))
            self.model_listbox.itemconfig(i, fg=(self.theme["green"] if running else self.theme["text"]))
            if selected_id and m.get("id") == selected_id:
                selected_index = i
        if selected_index is not None:
            self.model_listbox.selection_clear(0, END)
            self.model_listbox.selection_set(selected_index)
            self.model_listbox.see(selected_index)
        if hasattr(self, "sidebar_summary"):
            self.sidebar_summary.config(text=f"共 {len(self.models)} 个 · 显示 {len(visible)} 个 · 运行 {running_count} 个")
        self.update_header_status()
        self.update_action_buttons()

    def on_search_models(self, event=None):
        self.refresh_model_list()

    def on_list_hover(self, event):
        idx = self.model_listbox.nearest(event.y)
        if idx < 0 or idx >= len(self._list_model_ids):
            self._hide_tooltip()
            return
        model_id = self._list_model_ids[idx]
        m = self.get_model(model_id)
        if m is None:
            return
        running = "运行中" if self.is_running(model_id) else "已停止"
        self._show_tooltip(f"{m.get('name') or '未命名'}\n端口：{m.get('port') or '默认'} ｜ 状态：{running}\n{m.get('model_path') or '未设置模型文件'}")

    def on_list_leave(self, event=None):
        self._hide_tooltip()

    def _show_tooltip(self, text):
        if self.tooltip is None:
            self.tooltip = Toplevel(self.root)
            self.tooltip.withdraw()
            self.tooltip.overrideredirect(True)
            self.tooltip.attributes("-topmost", True)
            self.tooltip_label = Label(
                self.tooltip, text="", justify="left",
                bg=self.theme["panel2"], fg=self.theme["text"],
                relief="solid", bd=1, padx=8, pady=6,
                font=("Microsoft YaHei UI", 9), wraplength=420,
            )
            self.tooltip_label.pack()
        else:
            self.tooltip_label.configure(bg=self.theme["panel2"], fg=self.theme["text"])
        self.tooltip_label.configure(text=text)
        x = self.root.winfo_pointerx() + 16
        y = self.root.winfo_pointery() + 16
        self.tooltip.geometry(f"+{x}+{y}")
        self.tooltip.deiconify()

    def _hide_tooltip(self):
        if self.tooltip is not None:
            try:
                self.tooltip.withdraw()
            except Exception:
                pass

    def is_running(self, model_id):
        p = self.processes.get(model_id)
        return p is not None and p.poll() is None

    def select_model_by_id(self, model_id):
        visible = self._visible_models()
        for i, m in enumerate(visible):
            if m.get("id") == model_id:
                self.model_listbox.selection_clear(0, END)
                self.model_listbox.selection_set(i)
                self.model_listbox.see(i)
                self.load_model_to_ui(m)
                return
        # 目标模型可能被搜索过滤了：清空搜索后重试
        if getattr(self, "search_var", None) and self.search_var.get().strip():
            self.search_var.set("")
            self.refresh_model_list()
            visible = self._visible_models()
            for i, m in enumerate(visible):
                if m.get("id") == model_id:
                    self.model_listbox.selection_clear(0, END)
                    self.model_listbox.selection_set(i)
                    self.model_listbox.see(i)
                    self.load_model_to_ui(m)
                    return
        self.load_model_to_ui(None)

    def on_select_model(self, event=None):
        if self._loading:
            return
        sel = self.model_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        if idx >= len(self._visible_models_cache):
            return
        self.save_current_model()
        self.load_model_to_ui(self._visible_models_cache[idx])

    def on_list_double_click(self, event=None):
        if self.current_id is None:
            return
        if self.is_running(self.current_id):
            self.on_stop()
        else:
            self.on_start()

    def load_model_to_ui(self, m):
        self._loading = True
        self.current_id = m.get("id") if m else None
        if m is None:
            self.header_title.config(text="未选择模型")
            for key, val in core.DEFAULT_MODEL.items():
                if key in self.vars:
                    self.vars[key].set(str(val))
            self.vars["name"].set("")
        else:
            self.header_title.config(text=m.get("name") or "未命名")
            for key in core.DEFAULT_MODEL.keys():
                if key in self.vars:
                    self.vars[key].set(str(m.get(key) or ""))
        self._loading = False
        self._log_meta = None
        self.update_header_status()
        self.refresh_log_view()
        self.update_action_buttons()
        self.refresh_preset_combo()

    def save_current_model(self):
        if self._loading or self.current_id is None:
            return None
        m = self.get_model(self.current_id)
        if m is None:
            return None
        for key in self.vars:
            m[key] = self.vars[key].get().strip()
        m["name"] = m.get("name") or "未命名"
        m["exec_path"] = m.get("exec_path") or core.DEFAULT_SERVER
        m["host"] = m.get("host") or "127.0.0.1"
        try:
            core.save_models(self.models)
            return True
        except Exception as exc:
            self.app_status.config(text=f"配置保存失败：{exc}")
            return False

    def on_save(self):
        if self.save_current_model() is False:
            return
        self.refresh_model_list()
        self.app_status.config(text="配置已保存")
        self.root.after(2000, lambda: self.app_status.config(text="就绪"))

    # ---------------- 配置方案 Presets ----------------
    def refresh_preset_combo(self):
        if not hasattr(self, "preset_combo"):
            return
        if self.current_id is None:
            self.preset_combo.configure(values=[])
            self.preset_var.set("")
            return
        m = self.get_model(self.current_id)
        presets = m.get("presets") if isinstance(m, dict) else None
        if not isinstance(presets, dict):
            presets = {}
            if m is not None:
                m["presets"] = presets
        names = list(presets.keys())
        self.preset_combo.configure(values=names)
        self.preset_var.set(names[0] if names else "")

    def on_save_preset(self):
        self.save_current_model()
        if self.current_id is None:
            return
        m = self.get_model(self.current_id)
        if m is None:
            return
        name = simpledialog.askstring("保存配置方案", "请输入方案名称（例如：Agent-64K / 质量优先 / 极速）:", parent=self.root)
        name = (name or "").strip()
        if not name:
            return
        if name in (m.get("presets") or {}) and not messagebox.askyesno(
                "覆盖方案", f"方案「{name}」已存在，是否覆盖？"):
            return
        snapshot = {k: self.vars[k].get().strip() for k in self.vars}
        m.setdefault("presets", {})[name] = snapshot
        try:
            core.save_models(self.models)
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        self.refresh_preset_combo()
        self.preset_var.set(name)
        self.app_status.config(text=f"配置方案已保存：{name}")

    def on_apply_preset(self):
        name = self.preset_var.get().strip()
        if not name or self.current_id is None:
            messagebox.showinfo("提示", "请先选择要应用的配置方案。")
            return
        m = self.get_model(self.current_id)
        if m is None:
            return
        data = (m.get("presets") or {}).get(name)
        if not data:
            messagebox.showwarning("提示", "方案不存在。")
            return
        for k, v in data.items():
            if k in self.vars:
                self.vars[k].set(str(v))
        self.header_title.config(text=self.vars["name"].get() or "未命名")
        self.app_status.config(text=f"已应用配置方案：{name}")
        self.save_current_model()
        self.refresh_model_list()

    def on_delete_preset(self):
        name = self.preset_var.get().strip()
        if not name or self.current_id is None:
            return
        m = self.get_model(self.current_id)
        if m is None:
            return
        if not messagebox.askyesno("删除配置方案", f"确定删除方案「{name}」吗？"):
            return
        m.setdefault("presets", {}).pop(name, None)
        try:
            core.save_models(self.models)
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        self.refresh_preset_combo()
        self.app_status.config(text=f"已删除配置方案：{name}")

    def on_add_model(self):
        self.save_current_model()
        m = dict(core.DEFAULT_MODEL)
        m["id"] = core.new_model_id()
        m["name"] = f"模型 {len(self.models) + 1}"
        ports = []
        for x in self.models:
            try:
                ports.append(int(str(x.get("port") or "")))
            except ValueError:
                pass
        port = 8080 if not ports else max(ports) + 1
        if port > 65535 or core.port_in_use(port):
            port = core.acquire_free_port()
        m["port"] = str(port)
        self.models.append(m)
        try:
            core.save_models(self.models)
        except Exception as exc:
            messagebox.showerror("保存失败", f"添加模型后保存配置失败：{exc}")
            self.models = self.models[:-1]
            return
        if getattr(self, "search_var", None):
            self.search_var.set("")
        self.refresh_model_list()
        self.select_model_by_id(m["id"])
        self.app_status.config(text=f"已添加模型：{m['name']}")

    def on_delete_model(self):
        if (self._tune_thread and self._tune_thread.is_alive()) or \
                (self._bench_thread and self._bench_thread.is_alive()):
            messagebox.showinfo("提示", "调优/评测任务进行中，请等待完成或先点击「■ 全部停止」后再删除模型。")
            return
        if self.current_id is None:
            messagebox.showinfo("提示", "请先选择要删除的模型。")
            return
        m = self.get_model(self.current_id)
        if m is None:
            return
        running = self.is_running(self.current_id)
        if not messagebox.askyesno("删除确认", f"确定删除模型「{m.get('name')}」吗？" + ("\n该模型正在运行，将先停止。" if running else "")):
            return
        if running:
            core.stop_process(self.processes.pop(self.current_id, None))
        self.models = [x for x in self.models if x.get("id") != self.current_id]
        self.current_id = None
        try:
            core.save_models(self.models)
        except Exception as exc:
            messagebox.showerror("保存失败", f"删除模型后保存配置失败：{exc}")
        self.refresh_model_list()
        self.load_model_to_ui(None)
        self.app_status.config(text="模型已删除")

    def get_model(self, model_id):
        for m in self.models:
            if m.get("id") == model_id:
                return m
        return None

    def on_browse_exec(self):
        path = filedialog.askopenfilename(title="选择 llama-server.exe", filetypes=[("llama.cpp server", "llama-server.exe"), ("可执行文件", "*.exe"), ("所有文件", "*.*")])
        if path:
            self.vars["exec_path"].set(path)

    def on_browse_model(self):
        path = filedialog.askopenfilename(title="选择 GGUF 模型文件", filetypes=[("GGUF 模型", "*.gguf"), ("所有文件", "*.*")])
        if path:
            self.vars["model_path"].set(path)

    def on_open_webui(self):
        self.save_current_model()
        if self.current_id is None:
            return
        m = self.get_model(self.current_id)
        if m is None:
            return
        host = core._normalize_host(m.get("host"))
        port = str(m.get("port") or "8080")
        url = f"http://{host}:{port}"
        try:
            webbrowser.open(url)
            self.app_status.config(text=f"已打开浏览器：{url}")
        except Exception as exc:
            messagebox.showerror("打开失败", str(exc))

    def on_copy_command(self):
        self.save_current_model()
        if self.current_id is None:
            return
        m = self.get_model(self.current_id)
        if m is None:
            return
        err = self._validate_model_config(m, check_port=False)
        if err:
            messagebox.showerror("无法复制", err)
            return
        try:
            cmd_text = core.cmd_to_display(core.build_command(m))
            self.root.clipboard_clear()
            self.root.clipboard_append(cmd_text)
            self.app_status.config(text="启动命令已复制到剪贴板")
        except Exception as exc:
            messagebox.showerror("复制失败", str(exc))

    def update_action_buttons(self):
        has_model = self.current_id is not None
        running = has_model and self.is_running(self.current_id)
        tune_busy = bool(self._tune_thread and self._tune_thread.is_alive())
        bench_busy = bool(self._bench_thread and self._bench_thread.is_alive())
        speed_busy = bool(self._speed_thread and self._speed_thread.is_alive())
        busy = tune_busy or bench_busy
        self.btn_start.configure(state="normal" if has_model and not running and not busy else "disabled")
        self.btn_stop.configure(state="normal" if running else "disabled")
        self.btn_webui.configure(state="normal" if has_model else "disabled")
        self.btn_copy_cmd.configure(state="normal" if has_model else "disabled")
        btn_speed = getattr(self, "btn_test_speed", None)
        if btn_speed is not None:
            btn_speed.configure(state="normal" if has_model and not busy and not speed_busy else "disabled")
        for btn in (getattr(self, "btn_test_tune", None), getattr(self, "btn_test_bench", None)):
            if btn is not None:
                btn.configure(state="normal" if has_model and not busy and not speed_busy else "disabled")

    # ----------------------------------------------------------
    # 导入启动器
    # ----------------------------------------------------------
    def on_import_launchers(self):
        if (self._tune_thread and self._tune_thread.is_alive()) or \
                (self._bench_thread and self._bench_thread.is_alive()):
            messagebox.showinfo("提示", "调优/评测任务进行中，请等待完成后再导入启动器配置。")
            return
        self.save_current_model()
        try:
            added, updated = core.import_launchers()
        except Exception as exc:
            messagebox.showerror("导入失败", f"读取启动器失败：{exc}")
            return
        self.models = core.load_models()
        self.refresh_model_list()
        if self.current_id:
            self.select_model_by_id(self.current_id)
        elif self.models:
            self.select_model_by_id(self.models[0]["id"])
        msg = []
        if added:
            msg.append("新增模型：" + "、".join(added))
        if updated:
            msg.append("已刷新参数：" + "、".join(updated))
        if not msg:
            msg.append("未在启动器中发现新的 llama-server 配置。")
        self.app_status.config(text="；".join(msg)[:160])
        messagebox.showinfo("导入完成", "\n".join(msg))

    def on_export_configs(self):
        self.save_current_model()
        path = filedialog.asksaveasfilename(
            title="导出模型配置",
            defaultextension=".json",
            initialfile="models_config_export.json",
            filetypes=[("JSON 配置", "*.json"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            core.save_json(Path(path), self.models)
            self.app_status.config(text=f"配置已导出：{path}")
            messagebox.showinfo("导出成功", f"已导出 {len(self.models)} 个模型配置到：\n{path}")
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))

    def on_import_configs(self):
        if (self._tune_thread and self._tune_thread.is_alive()) or \
                (self._bench_thread and self._bench_thread.is_alive()):
            messagebox.showinfo("提示", "调优/评测任务进行中，请等待完成或先点击「■ 全部停止」后再导入配置。")
            return
        path = filedialog.askopenfilename(
            title="导入模型配置",
            filetypes=[("JSON 配置", "*.json"), ("所有文件", "*.*")],
        )
        if not path:
            return
        data = core.load_json(Path(path), None)
        if isinstance(data, dict):
            data = [data] if data else []
        if not isinstance(data, list):
            messagebox.showerror("导入失败", "配置文件格式错误：应为 JSON 数组或单个模型对象。")
            return
        clean = []
        for item in data:
            if not isinstance(item, dict):
                continue
            m = dict(core.DEFAULT_MODEL)
            m.update(item)
            for key, default in core.DEFAULT_MODEL.items():
                value = m.get(key)
                if value is None:
                    m[key] = default
                elif isinstance(value, float) and value.is_integer():
                    m[key] = str(int(value))
                elif not isinstance(value, str):
                    m[key] = str(value)
            m["extra_args"] = str(m.get("extra_args") or "")
            if not str(m.get("id") or "").strip():
                m["id"] = core.new_model_id()
            m["id"] = core.safe_id(m["id"])
            try:
                core._normalize_advanced_fields(m)
            except Exception:
                pass
            m["name"] = str(m.get("name") or "").strip()
            if not m["name"]:
                m["name"] = Path(str(m.get("model_path") or "")).stem or f"模型 {len(clean) + 1}"
            clean.append(m)
        if not clean:
            messagebox.showerror("导入失败", "未找到有效模型配置。")
            return
        # 导入文件内部也可能存在重复 id，先消除，避免进程/日志/报告冲突
        imported_ids = set()
        for m in clean:
            while str(m.get("id") or "").lower() in imported_ids:
                m["id"] = core.new_model_id()
            imported_ids.add(str(m.get("id") or "").lower())
        replace = messagebox.askyesno("导入方式", f"检测到 {len(clean)} 个模型配置。\n\n选择“是”=替换当前全部模型；\n选择“否”=追加到当前列表。")
        if replace:
            running_count = sum(1 for p in self.processes.values() if p.poll() is None)
            if running_count:
                if not messagebox.askyesno(
                        "导入配置",
                        f"当前有 {running_count} 个模型正在运行。\n替换全部配置前需要先停止这些模型，是否继续？"):
                    return
                self.stop_all()
                self.refresh_model_list()
            self.models = clean
        else:
            existing_ids = {str(m.get("id") or "").lower() for m in self.models}
            for m in clean:
                if str(m.get("id") or "").lower() in existing_ids:
                    m["id"] = core.new_model_id()
                existing_ids.add(str(m.get("id") or "").lower())
                self.models.append(m)
        try:
            core.save_models(self.models)
        except Exception as exc:
            messagebox.showerror("导入失败", f"配置保存失败：{exc}")
            return
        self.refresh_model_list()
        if self.models:
            self.select_model_by_id(self.models[0]["id"])
        self.app_status.config(text=f"已导入 {len(clean)} 个模型配置")
        messagebox.showinfo("导入完成", f"已导入 {len(clean)} 个模型配置。")

    def auto_import_launchers(self):
        if self._closing:
            return
        try:
            added, updated = core.import_launchers()
            self.settings["import_on_start"] = False
            core.save_settings(self.settings)
            if added or updated:
                self.models = core.load_models()
                self.refresh_model_list()
                if self.current_id:
                    self.select_model_by_id(self.current_id)
                elif self.models:
                    self.select_model_by_id(self.models[0]["id"])
                self.app_status.config(text="已自动从启动器同步模型参数")
        except Exception as exc:
            self.app_status.config(text=f"启动器自动导入失败：{exc}")

    # ----------------------------------------------------------
    # 启动 / 停止
    # ----------------------------------------------------------
    def _validate_model_config(self, m, check_port=True):
        """启动前的基础校验；通过返回 None，否则返回错误提示。"""
        exe = os.path.expandvars(str(m.get("exec_path") or core.DEFAULT_SERVER).strip().strip('"'))
        model = os.path.expandvars(str(m.get("model_path") or "").strip().strip('"'))
        if not model:
            return "模型文件不能为空，请先在「模型配置」页选择 GGUF 文件。"
        try:
            model_path = Path(model).expanduser()
            if not model_path.is_file():
                base_candidate = core.BASE_DIR / model_path
                if not base_candidate.is_file():
                    return f"模型文件不存在或不是文件：{model}"
                model_path = base_candidate
            model_path = model_path.resolve()
        except OSError:
            return f"模型路径无效：{model}"
        if not model_path.is_file():
            return f"模型文件不存在或不是文件：{model}"
        # 把 %VAR% / ~ 展开后的实际路径写回，避免 llama-server 收到无法识别的变量
        m["model_path"] = str(model_path)
        if not exe:
            return "llama-server 路径不能为空。"
        m["exec_path"] = exe
        if os.path.dirname(exe):
            exe_path = Path(exe)
            if not exe_path.is_absolute():
                base_candidate = core.BASE_DIR / exe_path
                if base_candidate.is_file():
                    exe_path = base_candidate
                elif exe_path.is_file():
                    try:
                        exe_path = exe_path.resolve()
                    except OSError:
                        return f"llama-server 路径无效：{exe}"
                else:
                    return f"llama-server 不存在或不是文件：{exe}"
            elif not exe_path.is_file():
                return f"llama-server 不存在或不是文件：{exe}"
            m["exec_path"] = str(exe_path)
        elif not (core.BASE_DIR / exe).is_file() and not (Path.cwd() / exe).is_file() \
                and shutil.which(exe) is None:
            return f"未找到 llama-server：{exe}（请填写完整路径或加入 PATH）"
        port_raw = str(m.get("port") or "8080").strip()
        if port_raw:
            if not port_raw.isdigit() or not (1 <= int(port_raw) <= 65535):
                return f"端口无效：{port_raw}（应为 1-65535 的数字）"
            if check_port:
                port = int(port_raw)
                host_check = core._normalize_host(m.get("host"))
                if core.port_in_use(port, host_check):
                    return f"端口 {port} 已被占用"
        return None

    def _start_model_process(self, m, wait_ready=True):
        """启动单个模型进程；成功返回 True，失败返回错误字符串。"""
        if self.is_running(m.get("id")):
            return True, None
        err = self._validate_model_config(m)
        if err:
            return False, err
        if m.get("id") == self.current_id:
            self.vars["model_path"].set(str(m.get("model_path") or ""))
            self.vars["exec_path"].set(str(m.get("exec_path") or ""))
        try:
            cmd = core.build_command(m)
            core.LOG_DIR.mkdir(exist_ok=True)
            log_path = core.LOG_DIR / f"{m.get('id')}.log"
            proc = core.start_process(cmd, log_path)
        except Exception as exc:
            return False, str(exc)
        self.processes[m.get("id")] = proc
        self.log_line(f"已启动：{core.cmd_to_display(cmd, mask=m.get('api_key'))}")
        self.app_status.config(text=f"正在启动：{m.get('name')}  (PID: {proc.pid})")
        self.refresh_model_list()
        self.update_header_status()
        if wait_ready:
            threading.Thread(target=self._wait_ready_worker, args=(m,), daemon=True).start()
        return True, None

    def on_start(self):
        self.save_current_model()
        if self.current_id is None:
            messagebox.showinfo("提示", "请先添加或选择一个模型。")
            return
        m = self.get_model(self.current_id)
        if m is None:
            return
        if self.is_running(self.current_id):
            messagebox.showinfo("提示", f"模型「{m.get('name')}」已在运行中。")
            return
        ok, err = self._start_model_process(m)
        if not ok:
            messagebox.showerror("启动失败", err)

    def on_batch_start(self):
        if (self._tune_thread and self._tune_thread.is_alive()) or \
                (self._bench_thread and self._bench_thread.is_alive()):
            messagebox.showinfo("提示", "调优/评测任务进行中，请等待完成后再批量启动模型。")
            return
        self.save_current_model()
        selected = list(self.model_listbox.curselection())
        if not selected:
            messagebox.showinfo("提示", "请先在左侧列表中勾选一个或多个模型（Ctrl/Shift 多选）。")
            return
        models_to_start = [self._visible_models_cache[i] for i in selected if i < len(self._visible_models_cache)]
        if not models_to_start:
            return
        if not messagebox.askyesno("批量启动", f"确定启动选中的 {len(models_to_start)} 个模型吗？"):
            return
        started, failed = [], []
        for m in models_to_start:
            ok, err = self._start_model_process(m)
            if ok:
                started.append(m.get("name"))
            else:
                failed.append(f"{m.get('name')}：{err}")
        self.refresh_model_list()
        msg = [f"已启动 {len(started)} 个：{', '.join(started)}"]
        if failed:
            msg.append("失败：" + "；".join(failed))
        self.app_status.config(text="；".join(msg)[:180])
        messagebox.showinfo("批量启动结果", "\n".join(msg))

    def _wait_ready_worker(self, m):
        proc = self.processes.get(m.get("id"))
        if proc is None:
            return
        try:
            def on_progress(elapsed):
                used, total, util = core.get_gpu_memory()
                self._ui_call(self._set_loading_status, m, elapsed, used, total)

            ok, why = core.wait_health(str(m.get("port") or "8080"), proc, timeout=180,
                                       progress_cb=on_progress,
                                       host=str(m.get("host") or "127.0.0.1"))
            # 期间用户可能已手动停止/删除/重启该模型，旧线程不再更新状态
            if self.processes.get(m.get("id")) is not proc:
                return
            if ok:
                self._ui_call(self._set_ready_status, m)
            elif proc.poll() is not None:
                self._ui_call(self._set_start_failed_status, m, why)
            else:
                # 进程仍存活但 180 秒内未就绪：提示用户而不是永远停留在“正在加载”
                self._ui_call(self._set_start_timeout_status, m, why)
        except Exception as exc:
            self._ui_call(self._set_start_failed_status, m, f"等待就绪异常：{exc}")

    def _set_loading_status(self, m, elapsed, used, total):
        if self._closing or self.get_model(m.get("id")) is None:
            return
        gpu = ""
        if used is not None and total:
            gpu = f"  |  GPU {used / 1024:.1f}/{total / 1024:.1f} GB"
        self.app_status.config(text=f"正在加载模型：{m.get('name')}  {elapsed:.0f}s{gpu}")
        self._update_gpu_label(used, total, None)

    def _set_ready_status(self, m):
        if self._closing or self.get_model(m.get("id")) is None:
            return
        host = core._normalize_host(m.get("host"))
        url = f"http://{host}:{m.get('port') or '8080'}"
        self.app_status.config(text=f"已就绪：{m.get('name')}  ({url})")

    def _set_start_failed_status(self, m, why):
        if self._closing or self.get_model(m.get("id")) is None:
            return
        self.app_status.config(text=f"启动失败：{m.get('name')}：{why}")

    def _set_start_timeout_status(self, m, why):
        if self._closing or self.get_model(m.get("id")) is None:
            return
        self.app_status.config(
            text=f"启动超时：{m.get('name')}：{why}。进程仍在运行，可查看日志确认是否只是加载较慢。"
        )

    def on_stop(self):
        self.save_current_model()
        if self.current_id is None:
            return
        m = self.get_model(self.current_id)
        if m is None:
            return
        if not self.is_running(self.current_id):
            messagebox.showinfo("提示", f"模型「{m.get('name')}」当前未运行。")
            return
        self.log_line("正在停止……")
        core.stop_process(self.processes.pop(self.current_id, None))
        self.app_status.config(text=f"已停止：{m.get('name')}")
        self.log_line("已停止")
        self.refresh_model_list()

    def stop_all(self):
        for model_id in list(self.processes.keys()):
            core.stop_process(self.processes.pop(model_id, None))
        for proc in list(self._managed_procs):
            core.stop_process(proc)
        self._managed_procs.clear()

    def on_stop_all(self):
        running_models = [p for p in self.processes.values() if p.poll() is None]
        running_managed = [p for p in self._managed_procs if p.poll() is None]
        tune_busy = bool(self._tune_thread and self._tune_thread.is_alive())
        bench_busy = bool(self._bench_thread and self._bench_thread.is_alive())
        total = len(running_models) + len(running_managed)
        task_count = int(tune_busy) + int(bench_busy)
        if total == 0 and task_count == 0:
            messagebox.showinfo("提示", "当前没有正在运行的模型或调优/评测任务。")
            return
        extra = ""
        if tune_busy:
            extra = "\n自动调优任务也将被取消。"
        elif bench_busy:
            extra = "\n全面评测任务也将被取消。"
        prompt = (f"确定停止 {total} 个正在运行的模型/任务吗？{extra}"
                  if total else f"确定取消正在进行的调优/评测任务吗？{extra}")
        if not messagebox.askyesno("全部停止", prompt):
            return
        # 先取消后台循环，避免 stop_all 停掉当前进程后线程又启动下一轮候选
        if tune_busy:
            self._cancel_tune.set()
            self._tune_stop_requested = True
        if bench_busy:
            self._cancel_bench.set()
        self.stop_all()
        self.app_status.config(text="已停止全部模型/任务")
        self.refresh_model_list()

    def poll_processes(self):
        if self._closing:
            return
        changed = False
        for model_id, p in list(self.processes.items()):
            if p.poll() is not None:
                rc = p.returncode
                self.processes.pop(model_id, None)
                m = self.get_model(model_id)
                name = m.get("name") if m else model_id
                self.log_line(f"进程结束：{name}  (返回码 {rc})", model_id=model_id)
                if self.current_id == model_id:
                    self.app_status.config(text=f"模型已退出：{name}（返回码 {rc}）")
                changed = True
        if changed:
            self.refresh_model_list()
        else:
            self.update_header_status()
        if self.processes or time.time() - self._gpu_last_time > 10:
            self._gpu_last = core.get_gpu_memory()
            self._gpu_last_time = time.time()
        self._update_gpu_label(*self._gpu_last)
        self.refresh_log_view()
        self.root.after(2000, self.poll_processes)

    def _update_gpu_label(self, used=None, total=None, util=None):
        if not hasattr(self, "gpu_label"):
            return
        if used is None or total is None:
            self.gpu_label.config(text="GPU：未检测")
            return
        if not total:
            self.gpu_label.config(text="GPU：显存总量未知")
            return
        util_text = f" ｜ 负载 {util}%" if util is not None else ""
        self.gpu_label.config(text=f"GPU：{used / 1024:.1f} / {total / 1024:.1f} GB{util_text}")

    def update_header_status(self):
        t = self.theme
        if self.current_id is None:
            self.status_canvas.itemconfig(self.status_dot, fill=t["muted"])
            self.status_text.config(text="  未运行")
            return
        if self.is_running(self.current_id):
            self.status_canvas.itemconfig(self.status_dot, fill=t["green"])
            self.status_text.config(text="  运行中")
        else:
            self.status_canvas.itemconfig(self.status_dot, fill=t["red"])
            self.status_text.config(text="  已停止")

    # ----------------------------------------------------------
    # 日志
    # ----------------------------------------------------------
    def log_line(self, text, model_id=None):
        if model_id is None:
            model_id = self.current_id
        if model_id is None:
            return
        core.LOG_DIR.mkdir(exist_ok=True)
        log_path = core.LOG_DIR / f"{model_id}.log"
        try:
            proc = self.processes.get(model_id)
            if proc is None or proc.poll() is not None:
                core.rotate_log(log_path)
            with open(log_path, "a", encoding="utf-8", errors="replace") as f:
                f.write(f"[{time.strftime('%H:%M:%S')}] {text}\n")
        except Exception:
            pass

    def refresh_log_view(self):
        if self.current_id is None:
            self._set_log_text("")
            return
        log_path = core.LOG_DIR / f"{self.current_id}.log"
        try:
            st = log_path.stat()
        except OSError:
            self._log_meta = None
            self._set_log_text("（暂无日志）")
            return
        meta = (st.st_size, st.st_mtime_ns)
        if meta == getattr(self, "_log_meta", None):
            return
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            self._set_log_text("\n".join(lines[-300:]))
            self._log_meta = meta
        except Exception:
            self._set_log_text("（无法读取日志）")

    def _set_log_text(self, text):
        self.log_text.configure(state=NORMAL)
        self.log_text.delete("1.0", END)
        if text:
            self.log_text.insert("1.0", text)
        self.log_text.configure(state=DISABLED)

    def on_open_log(self):
        if self.current_id is None:
            return
        core.LOG_DIR.mkdir(exist_ok=True)
        log_path = core.LOG_DIR / f"{self.current_id}.log"
        if not log_path.exists():
            log_path.write_text("", encoding="utf-8")
        try:
            if os.name == "nt":
                os.startfile(str(log_path))
            else:
                subprocess.Popen(["xdg-open", str(log_path)])
        except Exception as exc:
            messagebox.showerror("打开日志失败", str(exc))

    # ----------------------------------------------------------
    # 快速测速
    # ----------------------------------------------------------
    def on_quick_speed(self):
        if self._speed_thread and self._speed_thread.is_alive():
            messagebox.showinfo("提示", "快速测速正在进行中，请稍候。")
            return
        self.save_current_model()
        if self.current_id is None:
            messagebox.showinfo("提示", "请先选择一个模型。")
            return
        m = self.get_model(self.current_id)
        if m is None:
            return
        if not self.is_running(self.current_id):
            if not messagebox.askyesno("快速测速", "该模型当前未运行。\n如果服务已在外部启动，仍可测速。是否继续？"):
                return
        self.app_status.config(text="正在快速测速……")
        self._speed_thread = threading.Thread(target=self._quick_speed_worker, args=(m,), daemon=True)
        self._speed_thread.start()
        self.update_action_buttons()

    def _quick_speed_worker(self, m):
        try:
            proc = self.processes.get(m.get("id"))
            if proc is not None and proc.poll() is None:
                ok, why = core.wait_health(str(m.get("port") or "8080"), proc, timeout=180,
                                           host=str(m.get("host") or "127.0.0.1"))
                if not ok:
                    raise RuntimeError(f"模型尚未就绪：{why}")
            r = core.quick_speed_test(m)
            self._ui_call(self._show_speed_result, r)
        except Exception as exc:
            self._ui_call(self._show_speed_error, str(exc))
        finally:
            self._speed_thread = None

    def _show_speed_result(self, r):
        self.speed_labels["生成速度"].config(text=f"{r['gen_tps']:.2f} tok/s")
        self.speed_labels["提示处理"].config(text=f"{r['prompt_tps']:.2f} tok/s")
        self.speed_labels["耗时"].config(text=f"{r['elapsed']:.2f} s")
        self.speed_labels["生成 token 数"].config(text=str(r["completion_tokens"]))
        self.app_status.config(text="快速测速完成")
        self.notebook.select(self.test_tab_index)
        self.update_action_buttons()

    def _show_speed_error(self, err):
        self.app_status.config(text="快速测速失败")
        self.update_action_buttons()
        messagebox.showerror("快速测速失败", f"测速请求失败：\n{err}\n\n请确认模型已启动且端口正确。")

    # ----------------------------------------------------------
    # 一键自动调优
    # ----------------------------------------------------------
    def on_auto_tune(self):
        self.save_current_model()
        if self.current_id is None:
            messagebox.showinfo("提示", "请先选择一个模型。")
            return
        m = self.get_model(self.current_id)
        if m is None:
            return
        if self._tune_thread and self._tune_thread.is_alive():
            messagebox.showinfo("提示", "自动调优正在进行中。")
            return
        if self._speed_thread and self._speed_thread.is_alive():
            messagebox.showinfo("提示", "快速测速正在进行中，请稍候再开始调优。")
            return
        err = self._validate_model_config(m, check_port=False)
        if err:
            messagebox.showerror("无法调优", err)
            return

        # 调优依据：本机硬件快照 + llama.cpp 社区优质建议
        try:
            hw = core.hardware_snapshot()
        except Exception as exc:
            hw = {
                "cpu_logical": os.cpu_count() or 8,
                "cpu_physical": os.cpu_count() or 8,
                "ram_mb": 0,
                "gpu_name": "",
                "gpu_vram_mb": 0,
                "model_size_gb": 0,
            }
            hw["_hw_error"] = str(exc)
        try:
            rec = core.community_recommendation(m, hw)
        except Exception as exc:
            rec = {"recommended": {}, "reasons": [f"硬件检测/建议生成失败：{exc}"]}
        basis_lines = [
            f"CPU：{hw.get('cpu_logical')} 逻辑核 / {hw.get('cpu_physical')} 物理核",
            f"GPU：{hw.get('gpu_name') or '未检测到'}，显存 {hw.get('gpu_vram_mb') or 0} MiB",
            f"模型：{hw.get('model_size_gb') or '未知'} GB",
            "",
            "社区建议：",
        ]
        if hw.get("_hw_error"):
            basis_lines.append(f"· 硬件检测失败：{hw.get('_hw_error')}")
        basis_lines += [f"· {r}" for r in rec.get("reasons", [])]
        basis_lines.append(
            "· 评分标准：生成速度40% + 输出质量25% + 上下文20% + 提示处理15%；质量分由完整性、覆盖度、多样性、结构理由组成"
        )
        rec_v = rec.get("recommended", {})
        if rec_v:
            basis_lines.append(
                f"· 推荐参数：ctx={rec_v.get('ctx_size')}, threads={rec_v.get('threads')}/{rec_v.get('threads_batch')}, "
                f"ngl={rec_v.get('ngl')}, cache={rec_v.get('cache_type')}, batch={rec_v.get('batch_size')}/{rec_v.get('ubatch_size')}"
            )
            basis_lines.append(
                "· 扫描维度：上下文 / MTP / 思考 / KV Cache / MoE / 线程 / GPU 层数 / batch / FlashAttention / mmap / KV卸载"
            )
        basis_text = "\n".join(basis_lines)

        tune_mode = getattr(self, "tune_mode_var", None)
        tune_mode = tune_mode.get() if tune_mode else "标准"
        if tune_mode not in ("快速", "标准", "全面"):
            tune_mode = "标准"
        mode_time = {"快速": "5–10 分钟", "标准": "15–25 分钟", "全面": "20–40 分钟（含复测）"}
        was_running = self.is_running(self.current_id)
        if was_running:
            question = f"自动调优需要反复启动/停止模型。\n当前模式：{tune_mode}（约 {mode_time[tune_mode]}）。\n当前模型正在运行，是否先停止它，并在调优结束后用最佳配置重启？"
        else:
            question = f"当前模式：{tune_mode}（约 {mode_time[tune_mode]}）。\n将反复启动/停止该模型，是否开始？"
        if not messagebox.askyesno("自动调优依据", f"{basis_text}\n\n{question}"):
            return
        if was_running:
            core.stop_process(self.processes.pop(self.current_id, None))
            self.refresh_model_list()

        self._cancel_tune.clear()
        self._tune_stop_requested = False
        self.tune_progress["value"] = 0
        self.tune_result.config(text="")
        self.tune_status.config(text=f"调优模式：{tune_mode}；候选参数已按本机硬件与社区建议生成。")
        self.notebook.select(self.test_tab_index)
        self._tune_thread = threading.Thread(target=self._auto_tune_worker, args=(m, was_running, hw, tune_mode), daemon=True)
        self._tune_thread.start()
        self.update_action_buttons()

    def _auto_tune_worker(self, m, was_running, hw=None, tune_mode="标准"):
        repeats = 2 if tune_mode == "全面" else 1
        best_overrides = {}
        best_result = None
        total = 0
        tested = 0
        errors = []

        try:
            candidates = core.generate_tune_candidates(m, hw, mode=tune_mode)
            total = max(1, len(candidates))
            for idx, cand in enumerate(candidates):
                if self._cancel_tune.is_set() or self._closing:
                    break
                self._ui_call(self._set_tune_status,
                              f"[{idx + 1}/{total}] 正在测试：{cand['label']} ……")
                merged = dict(best_overrides)
                merged.update(cand["overrides"])
                try:
                    port = core.acquire_free_port()
                    log_path = core.LOG_DIR / f"tune_{m.get('id')}_{idx}.log"
                    result = core.run_tune_candidate(
                        m, merged, port, log_path, hw, repeats=repeats,
                        cancel_event=self._cancel_tune, proc_tracker=self._managed_procs)
                except Exception as exc:
                    errors.append(f"{cand['label']}：{exc}")
                    self._ui_call(self._set_tune_result, f"✗ {cand['label']}：{exc}")
                    self._ui_call(self._set_tune_progress, (idx + 1) / total * 100)
                    tested += 1
                    continue
                if result.get("ok"):
                    if best_result is None or result["score"] > best_result["score"]:
                        best_result = result
                        best_overrides = dict(merged)
                    coverage = (result.get("quality_detail") or {}).get("coverage", 0)
                    self._ui_call(self._set_tune_result,
                                  f"✓ {cand['label']}：生成 {result['gen_tps']:.2f} tok/s，"
                                  f"提示 {result['prompt_tps']:.1f} tok/s，质量 {result.get('quality', 0):.0f}（覆盖 {coverage:.0f}）{' ⚠' if result.get('quality', 0) < 20 else ''}，"
                                  f"综合分 {result['score']:.2f}")
                else:
                    errors.append(f"{cand['label']}：{result.get('error','失败')}")
                    self._ui_call(self._set_tune_result,
                                  f"✗ {cand['label']}：{result.get('error','失败')}")
                self._ui_call(self._set_tune_progress, (idx + 1) / total * 100)
                tested += 1
        except Exception as exc:
            errors.append(str(exc))
        finally:
            if self._cancel_tune.is_set() or self._closing:
                self._ui_call(self._finish_tune_cancelled, m, was_running)
            elif best_result is None:
                self._ui_call(self._finish_tune_failed, m, errors, was_running)
            else:
                if tune_mode != "快速":
                    try:
                        # 对最佳配置做一次复测验证，降低单次采样波动
                        port = core.acquire_free_port()
                        verify_log = core.LOG_DIR / f"tune_{m.get('id')}_verify.log"
                        verify = core.run_tune_candidate(
                            m, best_overrides, port, verify_log, hw, repeats=1,
                            cancel_event=self._cancel_tune, proc_tracker=self._managed_procs)
                        if verify.get("ok"):
                            best_result["validated"] = True
                            for key in ("gen_tps", "prompt_tps", "quality", "score"):
                                best_result[key] = round((float(best_result.get(key, 0)) + float(verify.get(key, 0))) / 2.0, 2)
                        else:
                            best_result["validated"] = False
                    except Exception:
                        best_result["validated"] = False
                else:
                    best_result["validated"] = False
                # 统一用原始指标重新计算综合分，避免复测平均旧分数导致权重失真
                score_info = core.calculate_tune_score(
                    best_result["gen_tps"], best_result["prompt_tps"],
                    best_result["quality"], best_result.get("ctx_size", 0))
                best_result.update({
                    "score": score_info["score"],
                    "gen_score": score_info["gen_score"],
                    "prompt_score": score_info["prompt_score"],
                    "ctx_score": score_info["ctx_score"],
                    "quality_score": score_info["quality_score"],
                    "score_weights": score_info["weights"],
                })
                try:
                    rec = core.community_recommendation(m, hw)
                    core.REPORT_DIR.mkdir(exist_ok=True)
                    report_path = core.REPORT_DIR / f"tune_{m.get('id')}_{time.strftime('%Y%m%d_%H%M%S')}.json"
                    core.save_json(report_path, {
                        "model": m.get("name"),
                        "model_path": m.get("model_path"),
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "hardware": hw,
                        "community_recommendation": rec,
                        "best_overrides": best_overrides,
                        "best_result": best_result,
                        "candidates_total": total,
                          "candidates_tested": tested,
                        "errors": errors,
                    })
                    best_result["report_path"] = str(report_path)
                except Exception:
                    best_result["report_path"] = ""
                if self._cancel_tune.is_set() or self._closing:
                    self._ui_call(self._finish_tune_cancelled, m, was_running)
                else:
                    self._ui_call(self._finish_tune_success, m, best_overrides, best_result, was_running)

    def _set_tune_progress(self, value):
        self.tune_progress["value"] = value

    def _set_tune_status(self, text):
        self.tune_status.config(text=text)
        self.app_status.config(text=text)

    def _set_tune_result(self, text):
        self.tune_result.config(text=text)

    def _finish_tune_cancelled(self, m, was_running):
        self._tune_thread = None
        self.tune_progress["value"] = 100
        self.tune_status.config(text="自动调优已取消。")
        self.app_status.config(text="自动调优已取消")
        if was_running and not self._closing and not self._tune_stop_requested:
            self._restart_model(m)
        self.update_action_buttons()

    def _finish_tune_failed(self, m, errors, was_running):
        if self._cancel_tune.is_set() or self._closing:
            self._finish_tune_cancelled(m, was_running)
            return
        self._tune_thread = None
        self.tune_progress["value"] = 100
        self.tune_status.config(text="自动调优失败。")
        self.tune_result.config(text="\n".join(errors[-6:]) or "没有候选配置测试成功。")
        self.app_status.config(text="自动调优失败")
        if was_running:
            self._restart_model(m)
        self.update_action_buttons()

    def _finish_tune_success(self, m, overrides, result, was_running):
        if self._cancel_tune.is_set() or self._closing:
            self._finish_tune_cancelled(m, was_running)
            return
        self._tune_thread = None
        old_threads = m.get("threads")
        old_ngl = m.get("ngl")
        old_batch = m.get("batch_size")
        old_ubatch = m.get("ubatch_size")
        for k, v in overrides.items():
            m[k] = v
        preset_name = f"自动调优 {time.strftime('%m-%d %H:%M:%S')}"
        snapshot = {k: str(m.get(k) or "") for k in self.vars}
        m.setdefault("presets", {})[preset_name] = snapshot
        try:
            core.save_models(self.models)
        except Exception as exc:
            self.app_status.config(text=f"调优参数保存失败：{exc}")
        self.load_model_to_ui(m)
        self.refresh_model_list()
        self.tune_progress["value"] = 100
        self.tune_status.config(text="自动调优完成，已保存最佳参数。")
        report_path = result.get("report_path", "")
        if result.get("validated"):
            verify_text = "复测通过"
        elif result.get("repeats", 1) > 1:
            verify_text = "已多次采样"
        else:
            verify_text = "快速模式未复测"
        qd = result.get("quality_detail") or {}
        quality_warning = "\n⚠ 质量分偏低，综合分已被封顶；建议查看调优日志或稍后重测。" if result.get("quality", 0) < 20 else ""
        self.tune_result.config(
            text=f"最佳成绩：生成 {result['gen_tps']:.2f} tok/s，提示 {result['prompt_tps']:.1f} tok/s，"
                 f"质量 {result.get('quality', 0):.0f}"
                   f"（完整 {qd.get('completeness', 0):.0f} / 覆盖 {qd.get('coverage', 0):.0f}）\n"
                   f"评分：速度 {result.get('gen_score', 0):.0f} + 质量 {result.get('quality_score', 0):.0f}"
                   f" + 上下文 {result.get('ctx_score', 0):.0f} + 提示 {result.get('prompt_score', 0):.0f}"
                   f" = 综合 {result['score']:.2f}"
                 f"（{verify_text}）\n"
                 f"原参数 → threads={old_threads}, ngl={old_ngl}, batch={old_batch}/{old_ubatch}\n"
                 f"最佳参数 → {overrides}\n"
                 f"调优报告：{report_path or '未保存'}{quality_warning}")
        self.app_status.config(text="自动调优完成，已保存最佳参数")
        if was_running:
            self._restart_model(m)
        self.update_action_buttons()
        messagebox.showinfo("自动调优完成", self.tune_result.cget("text"))

    def _restart_model(self, m):
        if self.is_running(m.get("id")):
            return
        ok, err = self._start_model_process(m)
        if not ok:
            self.app_status.config(text=f"自动重启失败：{err}")
            messagebox.showerror("重启失败", err)
            self.refresh_model_list()
            return
        self.app_status.config(text=f"已用最佳配置重启：{m.get('name')}")
        self.log_line("已用自动调优后的最佳配置重启")

    # ----------------------------------------------------------
    # 全方位评测
    # ----------------------------------------------------------
    def on_benchmark(self):
        self.save_current_model()
        if self.current_id is None:
            messagebox.showinfo("提示", "请先选择一个模型。")
            return
        m = self.get_model(self.current_id)
        if m is None:
            return
        if self._bench_thread and self._bench_thread.is_alive():
            messagebox.showinfo("提示", "全面评测正在进行中。")
            return
        if self._speed_thread and self._speed_thread.is_alive():
            messagebox.showinfo("提示", "快速测速正在进行中，请稍候再开始评测。")
            return
        stop_after = False
        if not self.is_running(self.current_id):
            if not messagebox.askyesno("全面评测", "评测需要模型正在运行。是否现在启动模型？\n评测完成后会自动停止该模型。"):
                return
            stop_after = True
            ok, err = self._start_model_process(m, wait_ready=False)
            if not ok:
                messagebox.showerror("启动失败", err)
                return
        self._cancel_bench.clear()
        self.bench_progress["value"] = 0
        self.bench_status.config(text="正在启动模型并等待就绪……" if stop_after else "正在评测：0%")
        self.notebook.select(self.test_tab_index)
        self._bench_thread = threading.Thread(
            target=self._benchmark_worker, args=(m, stop_after), daemon=True)
        self._bench_thread.start()
        self.update_action_buttons()

    def _benchmark_worker(self, m, stop_after):
        try:
            proc = self.processes.get(m.get("id"))
            if proc is not None:
                ok, why = core.wait_health(str(m.get("port") or "8080"), proc, timeout=300,
                                           host=str(m.get("host") or "127.0.0.1"))
                if not ok:
                    raise RuntimeError(f"模型启动超时：{why}")
            report = core.run_benchmark(m, progress_cb=lambda p: self._ui_call(self._set_bench_progress, p),
                                        cancel_event=self._cancel_bench)
            if report is None:
                self._ui_call(self._set_bench_cancelled)
                return
            self._ui_call(self._show_benchmark_report, report)
        except Exception as exc:
            self._ui_call(self._show_benchmark_error, str(exc))
        finally:
            if stop_after and self.is_running(m.get("id")):
                core.stop_process(self.processes.pop(m.get("id"), None))
                self._ui_call(self.refresh_model_list)

    def _set_bench_progress(self, value):
        self.bench_progress["value"] = value
        self.bench_status.config(text=f"正在评测：{value:.0f}%")

    def _set_bench_cancelled(self):
        self._bench_thread = None
        self.bench_status.config(text="评测已取消。")
        self.app_status.config(text="全面评测已取消")
        self.update_action_buttons()

    def _show_benchmark_report(self, report):
        if self._cancel_bench.is_set() or self._closing:
            self._set_bench_cancelled()
            return
        self._bench_thread = None
        self.bench_progress["value"] = 100
        self.bench_status.config(text="评测完成。")
        scores = report["scores"]
        for name, lab in self.score_labels.items():
            if name in scores:
                lab.config(text=str(scores[name]))
        self.last_bench_scores = {k: v for k, v in scores.items() if k != "综合评分"}
        self.draw_radar(self.last_bench_scores)
        metrics = report["metrics"]
        self.app_status.config(text=f"全面评测完成：综合评分 {scores['综合评分']}")
        self.update_action_buttons()
        messagebox.showinfo(
            "全面评测结果",
            f"模型：{report['model']}\n"
            f"评级：{report.get('grade', '未知')}\n\n"
            f"综合评分：{scores['综合评分']}\n"
            f"生成速度：{scores['生成速度']} 分（{metrics['gen_tps']} tok/s）\n"
            f"提示处理：{scores['提示处理']} 分（{metrics['prompt_tps']} tok/s）\n"
            f"响应延迟：{scores['响应延迟']} 分（{metrics.get('avg_sec_per_token', 0)} s/token）\n"
            f"输出质量：{scores['输出质量']} 分（正确性 {metrics.get('correctness', 0)}）\n"
            f"稳定性：{scores['稳定性']} 分（{metrics['success']}）\n\n"
            f"报告已保存：{report.get('report_path') or '未保存'}",
        )

    def _show_benchmark_error(self, err):
        self._bench_thread = None
        self.bench_status.config(text="评测失败。")
        self.app_status.config(text="全面评测失败")
        self.update_action_buttons()
        messagebox.showerror("全面评测失败", str(err))

    def draw_radar(self, scores):
        canvas = self.radar_canvas
        canvas.delete("all")
        t = self.theme
        w = 380
        h = 360
        cx, cy = w / 2, h / 2
        r = 120
        dims = list(scores.keys())
        n = len(dims)
        if n == 0:
            return
        angle0 = -math.pi / 2

        def point(i, rr):
            a = angle0 + i * 2 * math.pi / n
            return cx + rr * math.cos(a), cy + rr * math.sin(a)

        for level in (0.25, 0.5, 0.75, 1.0):
            pts = []
            for i in range(n):
                pts.extend(point(i, r * level))
            canvas.create_polygon(pts, outline=t["border"], fill="", width=1)
        for i in range(n):
            x, y = point(i, r)
            canvas.create_line(cx, cy, x, y, fill=t["border"], width=1)
            lx, ly = point(i, r + 26)
            canvas.create_text(lx, ly, text=dims[i], fill=t["text"], font=("Microsoft YaHei UI", 9))
        vals = []
        for i, name in enumerate(dims):
            vals.append(max(0, min(100, float(scores.get(name, 0)))))
            x, y = point(i, r * vals[-1] / 100.0)
            canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=t["accent"], outline="")
            canvas.create_text(x, y - 12, text=str(round(vals[-1])), fill=t["text"],
                               font=("Microsoft YaHei UI", 9, "bold"))
        pts = []
        for i in range(n):
            pts.extend(point(i, r * vals[i] / 100.0))
        canvas.create_polygon(pts, fill=t["accent"], outline=t["accent"], width=2, stipple="gray50")
        canvas.create_polygon(pts, outline=t["accent"], width=3, fill="")

    # ----------------------------------------------------------
    # 退出
    # ----------------------------------------------------------
    def on_closing(self):
        if self._closing:
            return
        try:
            self.save_current_model()
        except Exception:
            pass
        if self.settings.get("close_to_tray", False) and self.tray_available:
            self.root.withdraw()
            if self.tray_icon is None:
                self.create_tray_icon()
            if self.tray_icon is not None:
                if not self._tray_tip_shown:
                    self._tray_tip_shown = True
                    messagebox.showinfo("已最小化到托盘", "程序仍在后台运行。\n\n点击系统托盘中的「本地模型启动器」图标可重新打开；\n右键图标可退出程序。")
                return
            self.root.deiconify()
        busy = (self._tune_thread and self._tune_thread.is_alive()) or \
               (self._bench_thread and self._bench_thread.is_alive())
        if busy:
            if not messagebox.askyesno("退出", "测速 / 调优 / 评测任务仍在后台运行。\n确定停止并退出吗？"):
                return
            self._cancel_tune.set()
            self._cancel_bench.set()
        running_models = [p for p in self.processes.values() if p.poll() is None]
        if running_models:
            if not messagebox.askyesno("退出", f"仍有 {len(running_models)} 个模型在运行。\n\n是否停止所有模型并退出？"):
                return
        self._closing = True
        self.stop_all()
        try:
            self.settings["theme"] = self.theme_name
            self.settings["last_model_id"] = self.current_id or ""
            core.save_settings(self.settings)
            core.save_models(self.models)
        except Exception:
            pass
        if self.tray_icon is not None:
            try:
                self.tray_icon.stop()
            except Exception:
                pass
            self.tray_icon = None
        self.root.destroy()


def main():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = Tk()
    app = ModelLauncherApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
