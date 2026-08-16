# -*- coding: utf-8 -*-
"""llama.cpp 本地模型启动器核心逻辑：
配置读写、启动命令构造、启动器导入、测速、自动调优、全方位性能评测。
"""
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent

CONFIG_PATH = BASE_DIR / "models_config.json"
SETTINGS_PATH = BASE_DIR / "settings.json"
LOG_DIR = BASE_DIR / "logs"
REPORT_DIR = BASE_DIR / "reports"

DEFAULT_SERVER = r"E:\LLAMA\llama\llama-server.exe"
DEFAULT_LAUNCHER_SEARCH_PATHS = [
    Path.home() / "Desktop",
    Path.home() / "OneDrive" / "Desktop",
    Path(r"C:\Users\W\Desktop"),
    Path(r"E:\LLAMA\Models"),
]

DEFAULT_MODEL = {
    "id": "",
    "name": "",
    "exec_path": DEFAULT_SERVER,
    "model_path": "",
    "host": "127.0.0.1",
    "port": "8080",
    "ctx_size": "32768",
    "parallel": "1",
    "ngl": "99",
    "flash_attn": "on",
    "cache_type": "q8_0",
    "reasoning": "off",
    "reasoning_preserve": "off",
    "api_key": "",
    "spec_type": "off",
    "spec_draft_n_max": "6",
    "draft_p_min": "0.75",
    "spec_ngram_n_min": "2",
    "spec_ngram_n_max": "5",
    "n_cpu_moe": "",
    "mmap": "on",
    "mlock": "off",
    "no_kv_offload": "off",
    "threads": "16",
    "threads_batch": "32",
    "batch_size": "2048",
    "ubatch_size": "512",
    "temp": "0.8",
    "top_p": "0.9",
    "top_k": "40",
    "min_p": "0.05",
    "presence_penalty": "0.0",
    "repeat_penalty": "1.1",
    "extra_args": "",
}

CACHE_OPTIONS = ["q8_0", "q4_0", "q5_0", "q6_K", "f16"]
ON_OFF = ["on", "off"]
SPEC_TYPES = ["off", "draft-mtp", "ngram", "ngram-mod"]
ADVANCED_FIELDS = [
    "spec_type", "spec_draft_n_max", "draft_p_min",
    "spec_ngram_n_min", "spec_ngram_n_max",
    "n_cpu_moe", "mmap", "mlock", "no_kv_offload",
]


# ---------------------------------------------------------------
# 配置读写
# ---------------------------------------------------------------
def load_json(path: Path, default):
    path = Path(path)
    if not path.exists() or not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        # 配置文件损坏时把原文件改名备份，避免被后续保存覆盖后无法恢复
        try:
            os.replace(path, path.with_name(f"{path.name}.broken-{time.strftime('%Y%m%d_%H%M%S')}"))
        except Exception:
            pass
        return default


def save_json(path: Path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)  # 原子替换，避免写一半损坏配置


_WINDOWS_RESERVED_NAMES = (
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def safe_id(value):
    """把任意 id 清洗为可用于文件名/路径的安全标识，防止路径穿越。"""
    s = re.sub(r"[^A-Za-z0-9._-]", "_", str(value or ""))[:32].strip(".").strip()
    if s.upper() in _WINDOWS_RESERVED_NAMES or s.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
        s = f"model_{s}"
    return s or "model"


_ADVANCED_VALUE_FLAGS = {
    "--spec-type", "--spec",
    "--spec-draft-n-max", "--draft-p-min",
    "--spec-ngram-mod-n-min", "--spec-ngram-n-min",
    "--spec-ngram-mod-n-max", "--spec-ngram-n-max",
    "--n-cpu-moe", "-ncmoe",
}
_ADVANCED_BOOL_FLAGS = {"--no-mmap", "--mlock", "--no-kv-offload", "-nkvo"}


def _quote_extra_token(t):
    return f'"{t}"' if (" " in t or "\t" in t) else t


def _normalize_advanced_fields(m):
    """把旧配置 extra_args 里的 MTP / MoE / mmap 等主流参数迁移到独立字段。

    只移除已经迁移的高级参数，其它参数（含线程、采样等）仍保留在
    extra_args 中，避免旧配置被静默改坏。
    """
    extra = str(m.get("extra_args") or "").strip()
    if not extra:
        return
    try:
        tokens = split_extra_args(extra)
        parsed = _parse_llama_command([DEFAULT_SERVER, "-m", "dummy.gguf"] + tokens)
        if parsed:
            explicit = parsed.get("_explicit") or set()
            for key in ADVANCED_FIELDS:
                if key in explicit:
                    m[key] = parsed.get(key, DEFAULT_MODEL.get(key, ""))
            kept = []
            i = 0
            while i < len(tokens):
                low = tokens[i].lower()
                if low in _ADVANCED_BOOL_FLAGS:
                    i += 1
                    continue
                if low in _ADVANCED_VALUE_FLAGS:
                    i = min(len(tokens), i + 2)
                    continue
                kept.append(tokens[i])
                i += 1
            m["extra_args"] = " ".join(_quote_extra_token(t) for t in kept)
    except Exception:
        pass


def load_models():
    data = load_json(CONFIG_PATH, [])
    if isinstance(data, dict):
        data = [data] if data else []
    elif not isinstance(data, list):
        data = []
    models = []
    seen_ids = set()
    if isinstance(data, list):
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            m = dict(DEFAULT_MODEL)
            m.update(item)
            for key, default in DEFAULT_MODEL.items():
                value = m.get(key)
                if value is None:
                    m[key] = default
                elif isinstance(value, float) and value.is_integer():
                    m[key] = str(int(value))
                elif not isinstance(value, str):
                    m[key] = str(value)
            m["extra_args"] = str(m.get("extra_args") or "")
            _normalize_advanced_fields(m)
            if not str(m.get("id") or "").strip():
                m["id"] = uuid.uuid4().hex[:8]
            m["id"] = safe_id(m["id"])
            # 防止手工编辑/导入产生重复 id，避免进程、日志、报告互相覆盖；
            # Windows 文件系统不区分大小写，因此按小写去重
            while m["id"].lower() in seen_ids:
                m["id"] = uuid.uuid4().hex[:8]
            seen_ids.add(m["id"].lower())
            m["name"] = str(m.get("name") or "").strip()
            if not m["name"]:
                stem = Path(str(m.get("model_path") or "")).stem.strip()
                m["name"] = stem or f"模型 {len(models) + 1}"
            models.append(m)
    return models


def save_models(models):
    CONFIG_PATH.parent.mkdir(exist_ok=True)
    save_json(CONFIG_PATH, models)


def load_settings():
    data = load_json(SETTINGS_PATH, {})
    if not isinstance(data, dict):
        data = {}
    settings = dict(data)
    settings.update({
        "theme": data.get("theme", "暗夜蓝"),
        "import_on_start": data.get("import_on_start", True),
        "last_model_id": data.get("last_model_id", ""),
        "close_to_tray": bool(data.get("close_to_tray", False)),
        "auto_start": bool(data.get("auto_start", False)),
        "custom_theme": data.get("custom_theme") or None,
    })
    return settings


def save_settings(settings):
    SETTINGS_PATH.parent.mkdir(exist_ok=True)
    save_json(SETTINGS_PATH, settings)


def new_model_id():
    return uuid.uuid4().hex[:8]


# ---------------------------------------------------------------
# 启动命令
# ---------------------------------------------------------------
def split_extra_args(extra):
    """按平台习惯拆分额外参数，Windows 下保留反斜杠路径和引号。"""
    if not extra:
        return []
    if os.name == "nt":
        return [t.strip('"') for t in re.findall(r'"[^"]*"|[^\s]+', extra)]
    import shlex
    try:
        return shlex.split(extra)
    except Exception:
        return extra.split()


def build_command(m, port_override=None):
    exe = os.path.expanduser(os.path.expandvars(str(m.get("exec_path") or "").strip().strip('"'))) or DEFAULT_SERVER
    cmd = [exe]
    model_path = os.path.expanduser(os.path.expandvars(str(m.get("model_path") or "").strip().strip('"')))
    if model_path:
        cmd += ["-m", model_path]
    host = str(m.get("host") or "").strip()
    if "://" in host:
        host = host.split("://", 1)[1]
    host = host.rstrip("/")
    # 兼容把端口写进监听地址的旧配置
    if host.count(":") == 1:
        maybe_port = host.rsplit(":", 1)[1]
        if maybe_port.isdigit():
            host = host.rsplit(":", 1)[0]
    if host:
        cmd += ["--host", host]
    port = str(port_override if port_override else m.get("port") or "").strip()
    if port:
        cmd += ["--port", port]
    for key, flag in (
        ("ctx_size", "-c"),
        ("parallel", "--parallel"),
        ("ngl", "-ngl"),
        ("threads", "--threads"),
        ("threads_batch", "--threads-batch"),
        ("batch_size", "--batch-size"),
        ("ubatch_size", "--ubatch-size"),
        ("temp", "--temp"),
        ("top_p", "--top-p"),
        ("top_k", "--top-k"),
        ("min_p", "--min-p"),
        ("presence_penalty", "--presence-penalty"),
        ("repeat_penalty", "--repeat-penalty"),
    ):
        val = str(m.get(key) or "").strip()
        if val:
            cmd += [flag, val]
    flash_attn = str(m.get("flash_attn") or "").strip().lower()
    if flash_attn:
        cmd += ["--flash-attn", "on" if flash_attn in ("1", "true", "on", "yes") else "off"]
    cache_type = str(m.get("cache_type") or "").strip()
    if cache_type:
        cmd += ["--cache-type-k", cache_type, "--cache-type-v", cache_type]
    if str(m.get("reasoning") or "").strip().lower() in ("1", "true", "on", "yes"):
        cmd += ["--reasoning", "on"]
    if str(m.get("reasoning_preserve") or "").strip().lower() in ("1", "true", "on", "yes"):
        cmd += ["--reasoning-preserve"]
    api_key = str(m.get("api_key") or "").strip()
    if api_key:
        cmd += ["--api-key", api_key]

    spec_type = str(m.get("spec_type") or "off").strip().lower()
    if spec_type and spec_type != "off" and spec_type != "none":
        cmd += ["--spec-type", spec_type]
        draft_n = str(m.get("spec_draft_n_max") or "").strip()
        if draft_n and spec_type in ("draft-mtp", "draft-model"):
            cmd += ["--spec-draft-n-max", draft_n]
        draft_p = str(m.get("draft_p_min") or "").strip()
        if draft_p and spec_type in ("draft-mtp", "draft-model"):
            cmd += ["--draft-p-min", draft_p]
        if spec_type == "ngram-mod":
            for key, flag in (("spec_ngram_n_min", "--spec-ngram-mod-n-min"),
                              ("spec_ngram_n_max", "--spec-ngram-mod-n-max")):
                val = str(m.get(key) or "").strip()
                if val:
                    cmd += [flag, val]
        elif spec_type == "ngram":
            for key, flag in (("spec_ngram_n_min", "--spec-ngram-n-min"),
                              ("spec_ngram_n_max", "--spec-ngram-n-max")):
                val = str(m.get(key) or "").strip()
                if val:
                    cmd += [flag, val]

    n_cpu_moe = str(m.get("n_cpu_moe") or "").strip()
    if n_cpu_moe:
        cmd += ["--n-cpu-moe", n_cpu_moe]
    if str(m.get("mmap") or "on").strip().lower() in ("off", "false", "0", "no"):
        cmd += ["--no-mmap"]
    if str(m.get("mlock") or "off").strip().lower() in ("on", "true", "1", "yes"):
        cmd += ["--mlock"]
    if str(m.get("no_kv_offload") or "off").strip().lower() in ("on", "true", "1", "yes"):
        cmd += ["--no-kv-offload"]

    extra = str(m.get("extra_args") or "").strip()
    if extra:
        cmd += split_extra_args(extra)
    return cmd


def cmd_to_display(cmd, mask=None):
    text = subprocess.list2cmdline(cmd) if os.name == "nt" else " ".join(cmd)
    if mask:
        text = text.replace(str(mask), "***")
    return text


# ---------------------------------------------------------------
# 启动器导入（自动读取桌面/模型目录的 bat，支持 GBK）
# ---------------------------------------------------------------
def _read_text_auto(path: Path):
    data = path.read_bytes()
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        try:
            return data.decode("utf-16")
        except Exception:
            pass
    for enc in ("utf-8-sig", "gbk", "utf-8"):
        try:
            return data.decode(enc)
        except Exception:
            continue
    return data.decode("utf-8", errors="replace")


def _tokenize_windows(line):
    # 兼容带空格的 Windows 路径，保留反斜杠
    return [t.strip('"') for t in re.findall(r'"[^"]*"|[^\s]+', line)]


def _parse_llama_command(tokens):
    """把 llama-server 启动命令解析成模型配置字段。

    返回字典以默认值为底，并额外携带 ``_explicit`` 键（集合），
    记录命令中显式出现过的字段，供导入时只更新这些字段，
    避免覆盖用户未在启动器中指定的自定义参数。
    """
    m = dict(DEFAULT_MODEL)
    explicit = set()

    def setf(key, value):
        m[key] = value
        explicit.add(key)

    exe_idx = None
    for i, tok in enumerate(tokens):
        exe_candidate = tok[1:] if tok.startswith("@") and len(tok) > 1 else tok
        if exe_candidate.lower().endswith("llama-server.exe"):
            # 优先选择带路径的 token，避免把 start 命令的窗口标题误判为可执行文件
            if "/" in exe_candidate or "\\" in exe_candidate or ":" in exe_candidate:
                exe_idx = i
                break
            if exe_idx is None:
                exe_idx = i
    if exe_idx is None:
        return None
    exe_token = tokens[exe_idx]
    setf("exec_path", exe_token[1:] if exe_token.startswith("@") and len(exe_token) > 1 else exe_token)
    args = tokens[exe_idx + 1:]
    consumed = set()
    extras = []

    def value_at(i):
        if i + 1 < len(args):
            consumed.add(i + 1)
            return args[i + 1]
        return ""

    for i, tok in enumerate(args):
        if i in consumed:
            continue
        low = tok.lower()
        if low in ("-m", "--model", "-model"):
            setf("model_path", value_at(i))
        elif low in ("--host", "-host", "--hostname"):
            setf("host", value_at(i))
        elif low in ("--port", "-port"):
            setf("port", value_at(i))
        elif low in ("-c", "--ctx-size", "--context-size", "-n-c"):
            setf("ctx_size", value_at(i))
        elif low in ("--parallel", "-np", "--n-parallel"):
            setf("parallel", value_at(i))
        elif low in ("-ngl", "--n-gpu-layers", "--gpu-layers", "-ng"):
            setf("ngl", value_at(i))
        elif low in ("-fa", "--flash-attn", "--flash_attn"):
            setf("flash_attn", "on")
            if i + 1 < len(args) and args[i + 1].lower() in ("on", "off", "true", "false", "0", "1"):
                consumed.add(i + 1)
                setf("flash_attn", "on" if args[i + 1].lower() in ("on", "true", "1") else "off")
        elif low in ("-ctk", "--cache-type-k"):
            setf("cache_type", value_at(i))
        elif low in ("-ctv", "--cache-type-v"):
            setf("cache_type", value_at(i))
        elif low in ("-t", "--threads", "--n-threads"):
            setf("threads", value_at(i))
        elif low in ("-tb", "--threads-batch"):
            setf("threads_batch", value_at(i))
        elif low in ("-b", "--batch-size"):
            setf("batch_size", value_at(i))
        elif low in ("-ub", "--ubatch-size"):
            setf("ubatch_size", value_at(i))
        elif low in ("--temp", "--temperature"):
            setf("temp", value_at(i))
        elif low in ("--top-p"):
            setf("top_p", value_at(i))
        elif low in ("--top-k"):
            setf("top_k", value_at(i))
        elif low in ("--min-p"):
            setf("min_p", value_at(i))
        elif low in ("--presence-penalty"):
            setf("presence_penalty", value_at(i))
        elif low in ("--repeat-penalty"):
            setf("repeat_penalty", value_at(i))
        elif low in ("--api-key"):
            setf("api_key", value_at(i))
        elif low in ("--spec-type", "--spec"):
            setf("spec_type", value_at(i))
        elif low in ("--spec-draft-n-max"):
            setf("spec_draft_n_max", value_at(i))
        elif low in ("--draft-p-min"):
            setf("draft_p_min", value_at(i))
        elif low in ("--spec-ngram-mod-n-min", "--spec-ngram-n-min"):
            setf("spec_ngram_n_min", value_at(i))
        elif low in ("--spec-ngram-mod-n-max", "--spec-ngram-n-max"):
            setf("spec_ngram_n_max", value_at(i))
        elif low in ("--n-cpu-moe", "-ncmoe"):
            setf("n_cpu_moe", value_at(i))
        elif low in ("--no-mmap"):
            setf("mmap", "off")
        elif low in ("--mlock"):
            setf("mlock", "on")
        elif low in ("--no-kv-offload", "-nkvo"):
            setf("no_kv_offload", "on")
        elif low in ("--reasoning"):
            setf("reasoning", "on")
            if i + 1 < len(args) and args[i + 1].lower() in ("on", "off", "true", "false", "0", "1"):
                consumed.add(i + 1)
                setf("reasoning", "on" if args[i + 1].lower() in ("on", "true", "1") else "off")
        elif low in ("--reasoning-preserve"):
            setf("reasoning_preserve", "on")
        else:
            extras.append(tok)
    if extras:
        setf("extra_args", " ".join(_quote_extra_token(t) for t in extras))
    if not str(m.get("model_path") or "").strip():
        return None
    m["_explicit"] = explicit
    return m


def parse_launcher_file(path: Path):
    """解析单个 bat/cmd 文件，返回发现的所有 llama-server 启动配置。"""
    try:
        text = _read_text_auto(path)
    except Exception:
        return []
    variables = {}
    for name, val in re.findall(r'(?im)^\s*set\s+"?([A-Za-z_][A-Za-z0-9_]*)"?\s*=\s*(.+?)\s*$', text):
        variables[name.upper()] = val.strip().strip('"')
    bat_dir = str(path.resolve().parent) + "\\"
    found = []
    for line in text.splitlines():
        stripped_line = line.strip()
        if not stripped_line:
            continue
        # 跳过 REM / :: 注释，避免把注释里的示例命令误导入
        if stripped_line.startswith(":") or stripped_line.startswith("::"):
            continue
        low_line = stripped_line.lstrip("@").strip().lower()
        if low_line == "rem" or low_line.startswith("rem ") or low_line.startswith("rem\t"):
            continue
        if low_line.startswith("echo ") or low_line.startswith("echo.") or low_line == "echo":
            continue
        # 展开 %~dp0 和 %VAR% 变量；变量值含空格时若原行未加引号则自动补引号
        expanded = line.replace("%~dp0", bat_dir)
        for _ in range(3):
            def _expand_var(ma):
                val = variables.get(ma.group(1).upper(), ma.group(0))
                if any(ch.isspace() for ch in val):
                    before = expanded[ma.start() - 1] if ma.start() > 0 else ""
                    after = expanded[ma.end()] if ma.end() < len(expanded) else ""
                    if before != '"' and after != '"':
                        return f'"{val}"'
                return val

            new_line = re.sub(r"%([A-Za-z_][A-Za-z0-9_]*)%", _expand_var, expanded)
            if new_line == expanded:
                break
            expanded = new_line
        if "llama-server.exe" not in expanded.lower():
            continue
        tokens = _tokenize_windows(expanded.strip())
        cfg = _parse_llama_command(tokens)
        if cfg:
            cfg["source_file"] = str(path)
            found.append(cfg)
    return found


def _merge_extra_args(old_extra, new_extra):
    """合并额外参数：new 中出现的开关替换 old 中的同名开关，其余 old 参数保留。"""
    old_tokens = split_extra_args(str(old_extra or ""))
    new_tokens = split_extra_args(str(new_extra or ""))
    result = list(old_tokens)
    i = 0
    while i < len(new_tokens):
        tok = new_tokens[i]
        if not tok.startswith("-"):
            result.append(tok)
            i += 1
            continue
        flag_low = tok.lower()
        j = 0
        while j < len(result):
            if result[j].lower() == flag_low:
                if j + 1 < len(result) and not result[j + 1].startswith("-"):
                    del result[j:j + 2]
                else:
                    del result[j]
                continue
            j += 1
        result.append(tok)
        if i + 1 < len(new_tokens) and not new_tokens[i + 1].startswith("-"):
            result.append(new_tokens[i + 1])
            i += 1
        i += 1
    return " ".join(_quote_extra_token(t) for t in result)


def import_launchers(search_paths=None):
    """扫描启动器文件，返回 (新增配置列表, 更新配置列表)。"""
    paths = []
    for p in (search_paths or DEFAULT_LAUNCHER_SEARCH_PATHS):
        p = Path(p)
        try:
            if p.is_dir():
                paths.extend(sorted([x for x in p.iterdir() if x.suffix.lower() in (".bat", ".cmd")]))
            elif p.is_file():
                paths.append(p)
        except Exception:
            continue
    parsed = []
    seen_files = set()
    for p in paths:
        key = str(p).lower()
        if key in seen_files:
            continue
        seen_files.add(key)
        parsed.extend(parse_launcher_file(p))

    # 每个模型路径保留第一条启动命令（通常是推荐配置）
    unique = {}
    for cfg in parsed:
        mp = str(cfg.get("model_path") or "").lower()
        if mp and mp not in unique:
            cfg["name"] = Path(cfg["model_path"]).stem or f"模型 {len(unique) + 1}"
            unique[mp] = cfg
    models = load_models()
    added, updated = [], []
    by_path = {}
    for m in models:
        mp = str(m.get("model_path") or "").lower()
        if mp:
            by_path[mp] = m
    for mp, cfg in unique.items():
        if mp in by_path:
            old = by_path[mp]
            explicit = cfg.get("_explicit") or set()
            for k in explicit:
                if k not in ("id", "name", "source_file", "extra_args"):
                    old[k] = cfg.get(k, old.get(k))
            old["extra_args"] = _merge_extra_args(old.get("extra_args"), cfg.get("extra_args"))
            old["name"] = old.get("name") or cfg.get("name")
            updated.append(old["name"])
        else:
            cfg.pop("source_file", None)
            cfg.pop("_explicit", None)
            cfg["id"] = new_model_id()
            models.append(cfg)
            added.append(cfg.get("name"))
    save_models(models)
    return added, updated


# ---------------------------------------------------------------
# 进程管理
# ---------------------------------------------------------------
def rotate_log(log_path, max_bytes=2 * 1024 * 1024, backups=3):
    """日志自动轮转：超过 max_bytes 时滚动保留 backups 份。"""
    try:
        log_path = Path(log_path)
        if not log_path.exists() or log_path.stat().st_size < max_bytes:
            return
        for i in range(backups - 1, 0, -1):
            src = log_path.with_name(f"{log_path.name}.{i}")
            dst = log_path.with_name(f"{log_path.name}.{i + 1}")
            if src.exists():
                if dst.exists():
                    dst.unlink()
                src.rename(dst)
        bak = log_path.with_name(f"{log_path.name}.1")
        if bak.exists():
            bak.unlink()
        log_path.rename(bak)
    except Exception:
        pass


def start_process(cmd, log_path):
    log_path.parent.mkdir(exist_ok=True)
    rotate_log(log_path)
    f = open(log_path, "a", encoding="utf-8", errors="replace")
    try:
        cmd = list(cmd)
        # 相对路径优先按程序所在目录解析；否则按当前工作目录解析为绝对路径，
        # 避免把 CWD 当作启动子进程时的 cwd 后相对路径失效
        if cmd and not Path(cmd[0]).is_absolute():
            local_candidate = BASE_DIR / Path(cmd[0])
            if local_candidate.is_file():
                cmd[0] = str(local_candidate)
            else:
                cwd_candidate = Path(cmd[0]).resolve()
                if cwd_candidate.is_file():
                    cmd[0] = str(cwd_candidate)
        exe_parent = Path(cmd[0]).resolve().parent
    except Exception:
        exe_parent = BASE_DIR
    if not exe_parent.exists():
        exe_parent = BASE_DIR
    kwargs = dict(stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                  cwd=str(exe_parent), env=os.environ.copy())
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(cmd, **kwargs)
    finally:
        f.close()
    return proc


def stop_process(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True, timeout=10)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        else:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def wait_health(port, proc, timeout=180, progress_cb=None, cancel_event=None, host="127.0.0.1"):
    # 跟随模型配置的监听地址，避免只监听局域网 IP / IPv6 时健康检查永远失败
    url = f"http://{_normalize_host(host)}:{port}/health"
    deadline = time.time() + timeout
    start = time.time()
    while time.time() < deadline:
        if cancel_event is not None and cancel_event.is_set():
            return False, "已取消"
        if proc.poll() is not None:
            return False, f"进程提前退出（返回码 {proc.returncode}）"
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return True, "ok"
        except Exception:
            pass
        if progress_cb:
            try:
                progress_cb(time.time() - start)
            except Exception:
                pass
        time.sleep(1.0)
    return False, f"等待 /health 超时（{timeout}s）"


# ---------------------------------------------------------------
# HTTP 推理请求
# ---------------------------------------------------------------
def _normalize_host(host):
    host = str(host or "127.0.0.1").strip()
    if "://" in host:
        host = host.split("://", 1)[1]
    host = host.rstrip("/")
    # 兼容用户误把端口写进监听地址的情况（如 127.0.0.1:8080）
    if host.count(":") == 1:
        maybe_port = host.rsplit(":", 1)[1]
        if maybe_port.isdigit():
            host = host.rsplit(":", 1)[0]
    if host in ("0.0.0.0", "localhost"):
        return "127.0.0.1"
    if host in ("::", "[::]"):
        return "[::1]"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return host


def llama_chat(host, port, prompt, max_tokens=128, model_name="local-model", timeout=600, api_key=""):
    host = _normalize_host(host)
    url = f"http://{host}:{port}/v1/chat/completions"
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 40,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers=headers, method="POST")
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {exc.reason}\n{detail[:400]}")
    except (TimeoutError, socket.timeout):
        raise RuntimeError(f"请求超时（{timeout}s）：{url}")
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接 {url}：{exc.reason}")
    elapsed = max(1e-6, time.time() - start)
    data = json.loads(body)
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"返回缺少 choices：{body[:300]}")
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    reasoning_content = message.get("reasoning_content") or message.get("reasoning") or ""
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tps = timings.get("prompt_per_second")
    gen_tps = timings.get("predicted_per_second")
    try:
        prompt_tps_value = float(prompt_tps)
    except Exception:
        prompt_tps_value = 0.0
    try:
        gen_tps_value = float(gen_tps)
    except Exception:
        gen_tps_value = 0.0
    if prompt_tps_value <= 0 and prompt_tokens:
        prompt_tps = prompt_tokens / max(0.01, elapsed)
    if gen_tps_value <= 0 and completion_tokens:
        gen_tps = completion_tokens / max(0.01, elapsed)
    return {
        "url": url,
        "content": content,
        "reasoning_content": reasoning_content,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_tps": float(prompt_tps or 0),
        "gen_tps": float(gen_tps or 0),
        "elapsed": elapsed,
    }


def quick_speed_test(m):
    host = str(m.get("host") or "127.0.0.1").strip()
    port = str(m.get("port") or "8080").strip()
    prompt = "请用一句话介绍你自己，并简单说明你能做什么。"
    return llama_chat(host, port, prompt, max_tokens=96, model_name=m.get("name") or "local-model",
                      api_key=str(m.get("api_key") or ""))


def find_free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


def acquire_free_port(attempts=5):
    """获取一个当前未被占用的端口（尽量缩小 find_free_port 的竞态窗口）。"""
    for _ in range(max(1, int(attempts))):
        port = find_free_port()
        if not port_in_use(port):
            return port
    return find_free_port()


def port_in_use(port, host="127.0.0.1"):
    try:
        host = str(host or "127.0.0.1").strip().strip("[]")
        with socket.create_connection((host, int(port)), timeout=1.5):
            return True
    except Exception:
        return False


# ---------------------------------------------------------------
# 自动调优
# ---------------------------------------------------------------
def _int_or(value, default):
    try:
        return int(str(value).strip())
    except Exception:
        return default


def _capture_stdout(cmd, timeout=6):
    kwargs = dict(capture_output=True, text=True, timeout=timeout)
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        return subprocess.run(cmd, **kwargs).stdout.strip()
    except Exception:
        return ""


def get_gpu_memory():
    """返回 (used_mb, total_mb, utilization_pct)；无 NVIDIA GPU 返回 (None, None, None)。"""
    out = _capture_stdout(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"],
        timeout=4,
    )
    if not out:
        return None, None, None
    try:
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        used = int(float(parts[0])) if parts[0] else None
        total = int(float(parts[1])) if parts[1] else None
        util = int(float(parts[2])) if len(parts) > 2 and parts[2] else None
        return used, total, util
    except Exception:
        return None, None, None


def hardware_snapshot():
    """采集本机 CPU / 内存 / GPU 显存信息，用于生成社区建议调优参数。"""
    logical = os.cpu_count() or 8
    physical = logical
    ram_mb = 0
    try:
        import psutil
        physical = psutil.cpu_count(logical=False) or physical
        vm = psutil.virtual_memory()
        ram_mb = int(vm.total // (1024 * 1024))
    except Exception:
        # Intel 大小核平台没有 psutil 时，社区经验值：混合架构用约一半逻辑核跑推理
        if logical >= 20:
            physical = max(8, logical // 2)
        elif logical >= 8:
            physical = logical

    gpu_name = ""
    gpu_vram_mb = 0
    nvidia = _capture_stdout(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
    )
    if nvidia:
        first = nvidia.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 2:
            gpu_name = parts[0]
            try:
                gpu_vram_mb = int(float(parts[1]))
            except Exception:
                pass

    model_size_gb = 0
    return {
        "cpu_logical": logical,
        "cpu_physical": physical,
        "ram_mb": ram_mb,
        "gpu_name": gpu_name,
        "gpu_vram_mb": gpu_vram_mb,
        "model_size_gb": model_size_gb,
    }


def _model_size_gb(m):
    try:
        p = Path(os.path.expandvars(str(m.get("model_path") or "").strip().strip('"'))).expanduser()
        if not p.is_file():
            p = BASE_DIR / p
        if p.is_file():
            return round(p.stat().st_size / (1024 ** 3), 2)
    except Exception:
        pass
    return 0.0


def community_recommendation(m, hw=None):
    """结合本机硬件与 llama.cpp 社区优质实践，给出推荐参数与候选范围。"""
    hw = hw or hardware_snapshot()
    logical = int(hw.get("cpu_logical") or os.cpu_count() or 8)
    physical = int(hw.get("cpu_physical") or logical)
    vram = int(hw.get("gpu_vram_mb") or 0)
    model_gb = _model_size_gb(m)
    hw["model_size_gb"] = model_gb
    reasons = []

    # CPU 线程：社区建议 Intel 大小核平台 threads≈16、threads-batch≈32；
    # 其他平台用物理核心，批处理线程用逻辑核心。
    if logical >= 32:
        t, tb = 16, 32
        reasons.append(f"检测到 {logical} 逻辑核，采用社区建议 threads=16 / threads-batch=32（混合架构避免大小核争抢）")
    elif logical >= 20:
        t, tb = max(8, min(16, physical)), min(32, logical)
        reasons.append(f"检测到 {logical} 逻辑核，建议 threads={t} / threads-batch={tb}")
    else:
        t, tb = max(4, physical), min(logical, max(4, physical * 2))
        reasons.append(f"检测到 {logical} 逻辑核，建议 threads={t} / threads-batch={tb}")

    cache_type = "q4_0"
    flash_attn = "on"
    ngl = _int_or(m.get("ngl"), 99)
    batch, ubatch = 2048, 512
    if vram:
        if vram <= 12288:
            cache_type = "q4_0"
            batch, ubatch = 2048, 512
            reasons.append(f"检测到 {vram} MiB 显存（≤12GB），社区建议 KV Cache q4_0，batch 2048 / ubatch 512")
        else:
            cache_type = "q8_0"
            batch, ubatch = 4096, 1024
            reasons.append(f"检测到 {vram} MiB 显存（>12GB），可尝试 KV Cache q8_0，batch 4096 / ubatch 1024")
        if model_gb > 0:
            usable = max(1024, vram * 0.85 - 768)
            ratio = min(1.0, usable / (model_gb * 1.35))
            est = int(ratio * 99)
            est = max(1, min(99, est))
            reasons.append(
                f"模型文件 {model_gb} GB；按 85% 显存可用量估算，社区经验建议 ngl≈{est}"
                f"（实测再以 {max(1, est - 4)} / {est} / {min(99, est + 4)} 三点扫描）"
            )
            ngl = est
    else:
        flash_attn = "off"
        reasons.append("未检测到 NVIDIA GPU，采用 CPU 推理（ngl=0）")
        ngl = 0

    recommended = {
        "threads": str(t),
        "threads_batch": str(tb),
        "ngl": str(ngl),
        "cache_type": cache_type,
        "flash_attn": flash_attn,
        "batch_size": str(batch),
        "ubatch_size": str(ubatch),
        "ctx_size": str(_int_or(m.get("ctx_size"), 32768)),
        "spec_type": str(m.get("spec_type") or "off"),
        "n_cpu_moe": str(m.get("n_cpu_moe") or ""),
        "reasoning": str(m.get("reasoning") or "off"),
        "reasoning_preserve": str(m.get("reasoning_preserve") or "off"),
    }
    reasons.append("上下文长度、MTP/思考、KV Cache、MoE 卸载、线程、FlashAttention、mmap、KV offload 等维度将纳入候选扫描")
    return {"hardware": hw, "recommended": recommended, "reasons": reasons}


def _add_candidate(candidates, seen, label, stage, overrides):
    overrides = dict(overrides or {})
    key = json.dumps(overrides, ensure_ascii=False, sort_keys=True)
    if key in seen:
        return
    seen.add(key)
    candidates.append({"label": label, "stage": stage, "overrides": overrides})


def generate_tune_candidates(m, hw=None, mode="标准"):
    """智能全面调优候选生成。

    采用“综合配置画像 + 单维度局部扫描”策略：
    1) 先测试 4 个社区画像（当前基线 / 社区推荐 / 极速 / 质量）；
    2) 在最佳画像基础上，逐维扫描上下文、MTP/思考、KV、MoE、线程、ngl、batch；
    3) 标准/全面模式额外扫描 Flash Attention、mmap、KV offload。

    mode: 快速 / 标准 / 全面
    """
    hw = hw or hardware_snapshot()
    rec = community_recommendation(m, hw)
    recommended = rec["recommended"]
    logical = int(hw.get("cpu_logical") or os.cpu_count() or 8)
    physical = int(hw.get("cpu_physical") or logical)
    vram = int(hw.get("gpu_vram_mb") or 0)
    cur_threads = _int_or(m.get("threads"), physical)
    cur_ngl = _int_or(m.get("ngl"), 0 if not vram else 99)
    cur_ctx = _int_or(m.get("ctx_size"), 32768)
    cur_batch = _int_or(m.get("batch_size"), 2048)
    cur_ubatch = _int_or(m.get("ubatch_size"), 512)
    rec_threads = _int_or(recommended["threads"], physical)
    rec_ngl = _int_or(recommended["ngl"], cur_ngl)
    rec_ctx = _int_or(recommended["ctx_size"], cur_ctx)
    rec_batch = _int_or(recommended["batch_size"], 2048)
    rec_ubatch = _int_or(recommended["ubatch_size"], 512)
    include_extra = mode in ("标准", "全面")
    deep = mode == "全面"
    max_n = 3 if deep else 2
    candidates = []
    seen = set()

    # ---------- 综合配置画像 ----------
    _add_candidate(candidates, seen, "当前配置基线", "画像", {})

    community_profile = {
        k: recommended[k]
        for k in ("cache_type", "flash_attn", "threads", "threads_batch",
                  "ngl", "batch_size", "ubatch_size", "ctx_size")
        if recommended.get(k)
    }
    _add_candidate(candidates, seen, "社区推荐综合画像", "画像", community_profile)

    speed_profile = {
        "reasoning": "off",
        "reasoning_preserve": "off",
        "spec_type": str(m.get("spec_type") or "off"),  # 保留 MTP 投机加速
    }
    _add_candidate(candidates, seen, "极速画像（关思考/保留MTP）", "画像", speed_profile)

    quality_profile = {
        "reasoning": "on",
        "reasoning_preserve": "on",
        "spec_type": "off",
    }
    _add_candidate(candidates, seen, "质量画像（开思考/关MTP）", "画像", quality_profile)

    # ---------- 上下文长度扫描 ----------
    ctx_pool = [cur_ctx, rec_ctx, 32768, 49152, 65536, 98304]
    if deep:
        ctx_pool.append(131072)
    ctx_opts = []
    for v in ctx_pool:
        if 4096 <= v <= 262144 and v not in ctx_opts:
            ctx_opts.append(v)
    for ctx in ctx_opts[:4 if deep else 3]:
        _add_candidate(candidates, seen, f"上下文 {ctx}", "上下文", {"ctx_size": str(ctx)})

    # ---------- KV Cache 量化 ----------
    kv_pool = [str(m.get("cache_type") or ""), recommended.get("cache_type", ""),
               "q4_0", "q8_0"]
    if deep:
        kv_pool.append("f16")
    kv_opts = []
    for v in kv_pool:
        v = str(v or "").strip()
        if v and v not in kv_opts:
            kv_opts.append(v)
    for kv in kv_opts[:max_n]:
        _add_candidate(candidates, seen, f"KV Cache {kv}", "KV", {"cache_type": kv})

    # ---------- MoE 优化 ----------
    model_text = f"{str(m.get('name') or '')} {str(m.get('model_path') or '')}".lower()
    moe_likely = any(tag in model_text for tag in ("moe", "a3b", "a2b", "mixtral", "deepseek"))
    if moe_likely or str(m.get("n_cpu_moe") or "") or str(recommended.get("n_cpu_moe") or ""):
        moe_pool = [str(m.get("n_cpu_moe") or ""), recommended.get("n_cpu_moe", ""), "", "21"]
        if deep:
            moe_pool.append("42")
        moe_opts = []
        for v in moe_pool:
            v = str(v or "").strip()
            if v not in moe_opts:
                moe_opts.append(v)
        for v in moe_opts[:max_n]:
            label = f"MoE 专家放 CPU {v}" if v else "MoE 全部放 GPU"
            _add_candidate(candidates, seen, label, "MoE", {"n_cpu_moe": v})

    # ---------- MTP / 思考补充扫描 ----------
    cur_spec = str(m.get("spec_type") or "off").strip().lower()
    mtp_likely = "mtp" in model_text or cur_spec == "draft-mtp"
    mtp_think_opts = [
        {"spec_type": str(m.get("spec_type") or "off"), "reasoning": str(m.get("reasoning") or "off")},
        {"spec_type": "off", "reasoning": "off"},
    ]
    if mtp_likely or deep:
        mtp_think_opts.append({"spec_type": "draft-mtp", "reasoning": "off"})
    if deep:
        mtp_think_opts.append({"spec_type": "ngram", "reasoning": "off"})
    for idx, ov in enumerate(mtp_think_opts):
        _add_candidate(candidates, seen, f"MTP/思考组合 {idx + 1}", "MTP思考", ov)

    # ---------- 线程 ----------
    thread_pool = [rec_threads, cur_threads, max(4, physical // 2),
                   min(logical, max(4, physical))]
    if deep:
        thread_pool.append(max(1, rec_threads - 2))
        thread_pool.append(min(logical, rec_threads + 2))
    thread_opts = []
    for v in thread_pool:
        if 1 <= v <= max(4, logical) and v not in thread_opts:
            thread_opts.append(v)
    if not thread_opts:
        thread_opts = [max(4, physical // 2), physical]
    for t in thread_opts[:max_n]:
        _add_candidate(candidates, seen, f"线程数 {t}", "线程",
                       {"threads": str(t), "threads_batch": str(min(logical, max(4, t * 2)))})

    # ---------- GPU 层数 ----------
    ngl_pool = [rec_ngl, cur_ngl, max(1, rec_ngl - 4), min(99, rec_ngl + 4), 0]
    if deep:
        ngl_pool += [max(1, rec_ngl - 8), min(99, rec_ngl + 8)]
    ngl_opts = []
    for v in ngl_pool:
        if v not in ngl_opts:
            ngl_opts.append(v)
    for ngl in ngl_opts[:max_n]:
        _add_candidate(candidates, seen, f"GPU 层数 {ngl}", "GPU", {"ngl": str(ngl)})

    # ---------- batch / ubatch ----------
    batch_pool = [(rec_batch, rec_ubatch), (cur_batch, cur_ubatch), (1024, 256), (4096, 1024)]
    if deep:
        batch_pool.append((8192, 2048))
    batch_opts = []
    for b, ub in batch_pool:
        if (b, ub) not in batch_opts:
            batch_opts.append((b, ub))
    for b, ub in batch_opts[:max_n]:
        _add_candidate(candidates, seen, f"batch {b} / ubatch {ub}", "batch",
                       {"batch_size": str(b), "ubatch_size": str(ub)})

    # ---------- 标准/全面模式扩展扫描 ----------
    if include_extra:
        if vram:
            flash_on = str(m.get("flash_attn") or "on").strip().lower() in ("on", "1", "true", "yes")
            flash_label = "Flash Attention off" if flash_on else "Flash Attention on"
            _add_candidate(candidates, seen, flash_label, "FlashAttention",
                           {"flash_attn": "off" if flash_on else "on"})

        mmap_on = str(m.get("mmap") or "on").strip().lower() not in ("off", "false", "0", "no")
        _add_candidate(candidates, seen,
                       "mmap off" if mmap_on else "mmap on", "内存映射",
                       {"mmap": "off" if mmap_on else "on"})

        kv_offload_on = str(m.get("no_kv_offload") or "off").strip().lower() in ("on", "true", "1", "yes")
        _add_candidate(candidates, seen,
                       "KV 不卸载到 GPU" if not kv_offload_on else "KV 全部放 GPU", "KV卸载",
                       {"no_kv_offload": "on" if not kv_offload_on else "off"})

    if mode == "快速":
        limits = {"画像": 3, "上下文": 1, "KV": 1, "MoE": 1,
                  "MTP思考": 1, "线程": 1, "GPU": 1, "batch": 1}
        counts = {}
        quick = []
        for c in candidates:
            stage = c.get("stage", "其他")
            counts[stage] = counts.get(stage, 0) + 1
            if counts[stage] <= limits.get(stage, 2):
                quick.append(c)
        return quick
    return candidates


def hardware_text(hw):
    cpu = f"{hw.get('cpu_logical')} 逻辑核 / {hw.get('cpu_physical')} 物理核"
    gpu = hw.get("gpu_name") or "未检测到 NVIDIA GPU"
    vram = hw.get("gpu_vram_mb") or 0
    ram = hw.get("ram_mb") or 0
    model_gb = hw.get("model_size_gb") or 0
    parts = [f"CPU：{cpu}"]
    parts.append(f"GPU：{gpu}，显存 {vram} MiB" if vram else f"GPU：{gpu}")
    if ram:
        parts.append(f"内存：{ram / 1024:.0f} GB")
    if model_gb:
        parts.append(f"模型文件：{model_gb} GB")
    return "；".join(parts)


def build_tune_prompt(m, hw=None):
    """根据部署机器的真实硬件配置生成调优提示词。"""
    hw = hw or hardware_snapshot()
    hw["model_size_gb"] = _model_size_gb(m)
    return (
        f"你当前部署在以下硬件环境：{hardware_text(hw)}。\n"
        "请用编号列表给出三条最适合当前环境的 llama.cpp 部署优化建议，"
        "每条包含“建议参数 + 理由”，并至少覆盖上下文长度、KV Cache 量化、"
        "线程/batch、MTP 或 MoE 卸载中的三项。"
    )


def build_benchmark_prompts(m, hw=None):
    """评测提示词根据部署机器真实配置动态生成（第一题为硬件适配题）。"""
    hw = hw or hardware_snapshot()
    hw["model_size_gb"] = _model_size_gb(m)
    dynamic = (
        "硬件适配问答",
        f"你当前运行在以下硬件环境：{hardware_text(hw)}。\n"
        "请针对该配置给出最适合的 llama.cpp 部署方案，并解释这样设置的原因。",
        160,
        "text",
        r"显存|上下文|KV|线程|batch|MTP|MoE|GPU",
    )
    return [dynamic] + [p for p in BENCH_PROMPTS if p[0] != "通用问答"]


TUNE_QUALITY_TERMS = ("上下文", "KV", "线程", "batch", "MTP", "MoE", "显存", "ngl", "cache", "mmap")


def _tune_quality_metrics(content, reasoning_content=""):
    """调优输出质量评估（规则化，稳定、可解释）。

    质量分由四部分构成：
    - 完整性 30%：最终回答是否达到足够长度（推理模式允许更长的思考过程）；
    - 覆盖度 40%：是否覆盖至少 3 个关键调优维度；
    - 多样性 15%：去除空白后的二元组多样性；
    - 结构/理由 15%：是否出现编号、建议、理由等结构化表达。
    如果最终 content 为空，即使有 reasoning_content，也会按 45% 折扣惩罚，
    避免“只思考不回答”的候选拿到高分。
    """
    content = str(content or "").strip()
    reasoning = str(reasoning_content or "").strip()
    final_missing = not content
    text = content or reasoning
    if not text:
        return 0.0, {
            "completeness": 0.0, "coverage": 0.0, "diversity": 0.0,
            "structure": 0.0, "final_missing": True,
            "matched_terms": [], "text_len": 0,
        }

    chars = re.sub(r"\s+", "", text)
    target_len = 240 if final_missing else 180
    completeness = max(0.0, min(100.0, len(text) / target_len * 100.0))

    matched_terms = [term for term in TUNE_QUALITY_TERMS if term.lower() in text.lower()]
    coverage = max(0.0, min(100.0, len(matched_terms) / 3.0 * 100.0))

    if len(chars) >= 20:
        bigrams = [chars[i:i + 2] for i in range(len(chars) - 1)]
        unique_ratio = len(set(bigrams)) / max(1, len(bigrams))
        diversity = max(0.0, min(100.0, (unique_ratio - 0.25) / 0.75 * 100.0))
    else:
        diversity = 0.0

    structure_hits = len(re.findall(
        r"(?m)^\s*(?:[1-3][.、)]|[-*•])|建议|推荐|理由|因为|因此|方案",
        text,
    ))
    structure = max(0.0, min(100.0, structure_hits * 25.0))

    quality = completeness * 0.30 + coverage * 0.40 + diversity * 0.15 + structure * 0.15
    if final_missing:
        quality *= 0.45
    quality = max(0.0, min(100.0, quality))

    return quality, {
        "completeness": round(completeness, 1),
        "coverage": round(coverage, 1),
        "diversity": round(diversity, 1),
        "structure": round(structure, 1),
        "final_missing": final_missing,
        "matched_terms": matched_terms,
        "text_len": len(text),
    }


def calculate_tune_score(gen_tps, prompt_tps, quality, ctx_size):
    """自动调优综合评分标准（满分 100）。

    权重：生成速度 40% + 输出质量 25% + 上下文 20% + 提示处理 15%。
    速度基准：40 tok/s 约等于满分（线性封顶）；上下文按 98304 封顶；
    提示处理按 1200 tok/s 封顶。
    质量低于 20 分时，综合分最高不超过 69，防止“质量 0 分仍拿 85 分”的虚高。
    """
    gen_score = max(0.0, min(100.0, float(gen_tps) / 40.0 * 100.0))
    prompt_score = max(0.0, min(100.0, float(prompt_tps) / 1200.0 * 100.0))
    ctx_score = max(0.0, min(100.0, float(ctx_size) / 98304.0 * 100.0))
    quality = max(0.0, min(100.0, float(quality)))
    score = (gen_score * 0.40 + quality * 0.25 + ctx_score * 0.20 + prompt_score * 0.15)
    if quality < 20.0:
        score = min(score, 69.0)
    return {
        "score": round(score, 2),
        "gen_score": round(gen_score, 1),
        "quality_score": round(quality, 1),
        "ctx_score": round(ctx_score, 1),
        "prompt_score": round(prompt_score, 1),
        "weights": {
            "生成速度": 0.40,
            "输出质量": 0.25,
            "上下文": 0.20,
            "提示处理": 0.15,
        },
    }


def run_tune_candidate(m, overrides, port, log_path, hw=None, repeats=1,
                       cancel_event=None, proc_tracker=None):
    cfg = dict(m)
    cfg.update(overrides)
    hw = hw or hardware_snapshot()
    hw["model_size_gb"] = _model_size_gb(cfg)
    host = _normalize_host(cfg.get("host"))
    if cancel_event is not None and cancel_event.is_set():
        return {"ok": False, "error": "已取消", "score": -1}
    cmd = build_command(cfg, port_override=str(port))
    proc = start_process(cmd, log_path)
    if proc_tracker is not None:
        proc_tracker.add(proc)
    try:
        ok, why = wait_health(port, proc, timeout=240, cancel_event=cancel_event, host=host)
        if not ok:
            return {"ok": False, "error": why, "score": -1}
        # 用不同提示词预热一次，避免正式测试吃到 KV 缓存导致 prompt 速度虚高
        try:
            llama_chat(host, port, "请回复：预热完成。", max_tokens=16, timeout=300,
                       api_key=str(cfg.get("api_key") or ""))
        except Exception:
            pass
        base_prompt = build_tune_prompt(cfg, hw)
        reasoning_on = str(cfg.get("reasoning") or "").strip().lower() in ("on", "1", "true", "yes")
        # 推理模式会消耗大量思考 token；给足预算，避免 content 为空导致质量分误判为 0
        max_tokens = 384 if reasoning_on else 192
        samples = []
        quality_details = []
        for rep in range(max(1, int(repeats))):
            if cancel_event is not None and cancel_event.is_set():
                return {"ok": False, "error": "已取消", "score": -1}
            prompt = base_prompt if rep == 0 else f"{base_prompt}\n[采样轮次 {rep + 1}]"
            r = llama_chat(host, port, prompt, max_tokens=max_tokens, timeout=300,
                           api_key=str(cfg.get("api_key") or ""))
            quality, detail = _tune_quality_metrics(r.get("content"), r.get("reasoning_content"))
            samples.append((r, quality))
            quality_details.append(detail)
        gen_tps = sum(s[0]["gen_tps"] for s in samples) / len(samples)
        prompt_tps = sum(s[0]["prompt_tps"] for s in samples) / len(samples)
        quality = sum(s[1] for s in samples) / len(samples)
        elapsed = sum(s[0]["elapsed"] for s in samples) / len(samples)
        ctx = _int_or(cfg.get("ctx_size"), 32768)
        avg_detail = {
            "completeness": sum(d.get("completeness", 0.0) for d in quality_details) / len(quality_details),
            "coverage": sum(d.get("coverage", 0.0) for d in quality_details) / len(quality_details),
            "diversity": sum(d.get("diversity", 0.0) for d in quality_details) / len(quality_details),
            "structure": sum(d.get("structure", 0.0) for d in quality_details) / len(quality_details),
            "final_missing": any(d.get("final_missing") for d in quality_details),
            "matched_terms": sorted({t for d in quality_details for t in d.get("matched_terms", [])}),
            "text_len": int(sum(d.get("text_len", 0) for d in quality_details) / len(quality_details)),
        }
        score_info = calculate_tune_score(gen_tps, prompt_tps, quality, ctx)
        return {
            "ok": True,
            "score": score_info["score"],
            "gen_score": score_info["gen_score"],
            "prompt_score": score_info["prompt_score"],
            "ctx_score": score_info["ctx_score"],
            "quality_score": score_info["quality_score"],
            "score_weights": score_info["weights"],
            "gen_tps": gen_tps,
            "prompt_tps": prompt_tps,
            "quality": quality,
            "quality_detail": avg_detail,
            "ctx_size": ctx,
            "elapsed": elapsed,
            "repeats": len(samples),
            "error": "",
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "score": -1}
    finally:
        stop_process(proc)
        if proc_tracker is not None:
            proc_tracker.discard(proc)


# ---------------------------------------------------------------
# 全方位性能评测
# ---------------------------------------------------------------
BENCH_PROMPTS = [
    ("通用问答", "请用中文介绍你自己，并列出你最擅长的三类任务，简洁回答。", 110, "text", r"擅长|任务|帮助"),
    ("逻辑推理", "一个房间里有三个开关，对应隔壁房间的三盏灯。你只能进隔壁房间一次，如何确定每个开关对应哪盏灯？请简要推理。", 128, "text", r"开关|灯|温度"),
    ("数学计算", "一个水池，甲管12小时注满，乙管18小时注满，丙管24小时排空。三管齐开，多少小时注满？请给出计算过程和答案。", 128, "text", r"72\s*/\s*7|10\.29|10\.3|7"),
    ("中文表达", "请用一段优美的话描写雨后的江南小镇，不超过150字。", 128, "text", r"雨|江南|小镇|石板|巷"),
    ("结构化输出", "请只输出一个JSON对象，包含字段：姓名、年龄、城市、职业、兴趣（数组）。不要输出其他内容。", 128, "json", None),
]


def _median(values):
    vals = sorted([float(v) for v in values if v is not None and v > 0])
    if not vals:
        return 0.0
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2.0


def _clamp(v, lo=0, hi=100):
    return max(lo, min(hi, float(v)))


def _text_quality_metrics(content):
    if not content:
        return 0.0, 0.0
    completeness = _clamp(len(content) / 30.0 * 100.0)
    chars = re.sub(r"\s+", "", content)
    if not chars:
        return completeness, 0.0
    bigrams = [chars[i:i + 2] for i in range(len(chars) - 1)]
    if not bigrams:
        return completeness, 0.0
    unique_ratio = len(set(bigrams)) / len(bigrams)
    uniqueness = _clamp(unique_ratio * 100.0)
    return completeness, uniqueness


def _extract_json_content(content):
    """从模型输出中稳健提取 JSON：直接解析 -> 去代码围栏 -> 截取首个 JSON 对象/数组。"""
    text = (content or "").strip()
    if not text:
        raise ValueError("empty content")
    try:
        json.loads(text)
        return True
    except Exception:
        pass
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
        try:
            json.loads(text)
            return True
        except Exception:
            pass
    m = re.search(r"\{.*\}|\[.*\]", content or "", re.S)
    if m:
        try:
            json.loads(m.group(0))
            return True
        except Exception:
            pass
    return False


def _score_grade(score):
    if score >= 85:
        return "优秀"
    if score >= 70:
        return "良好"
    if score >= 55:
        return "一般"
    return "待优化"


def run_benchmark(m, progress_cb=None, cancel_event=None):
    """对选中的模型执行多维度评测，返回评分报告。"""
    host = str(m.get("host") or "127.0.0.1").strip()
    port = str(m.get("port") or "8080").strip()
    model_name = m.get("name") or "local-model"
    api_key = str(m.get("api_key") or "")

    if cancel_event and cancel_event.is_set():
        return None

    # 正式评测前先做一次极短请求，消除首次加载/缓存带来的波动
    try:
        llama_chat(host, port, "请回复：OK", max_tokens=8, model_name=model_name,
                   timeout=120, api_key=api_key)
    except Exception:
        pass

    prompts = build_benchmark_prompts(m)
    results = []
    for idx, (title, prompt, max_tokens, kind, check_pattern) in enumerate(prompts):
        if cancel_event and cancel_event.is_set():
            return None
        try:
            r = llama_chat(host, port, prompt, max_tokens=max_tokens, model_name=model_name, timeout=900,
                           api_key=api_key)
            completeness, uniqueness = _text_quality_metrics(r["content"])
            json_ok = None
            if kind == "json":
                json_ok = _extract_json_content(r["content"])
            rule_ok = None
            if check_pattern:
                rule_ok = bool(re.search(check_pattern, r["content"], re.I))
            r.update({
                "title": title,
                "kind": kind,
                "completeness": completeness,
                "uniqueness": uniqueness,
                "json_ok": json_ok,
                "rule_ok": rule_ok,
            })
            results.append(r)
        except Exception as exc:
            results.append({"title": title, "ok": False, "error": str(exc)})
        if progress_cb:
            progress_cb((idx + 1) / len(prompts) * 100)

    if cancel_event and cancel_event.is_set():
        return None
    ok_results = [r for r in results if "content" in r]
    if not ok_results:
        raise RuntimeError("所有评测请求均失败，无法生成报告。请确认模型已启动且端口正确。")

    success_count = len(ok_results)
    total = len(prompts)
    prompt_tps = _median([r["prompt_tps"] for r in ok_results])
    gen_tps = _median([r["gen_tps"] for r in ok_results])
    avg_wall = sum(r["elapsed"] for r in ok_results) / success_count
    avg_sec_per_token = sum(
        r["elapsed"] / max(1, r["completion_tokens"]) for r in ok_results
    ) / success_count
    completeness = sum(r["completeness"] for r in ok_results) / success_count
    uniqueness = sum(r["uniqueness"] for r in ok_results) / success_count
    json_ok_count = sum(1 for r in ok_results if r.get("json_ok") is True)
    json_tested = sum(1 for r in ok_results if r.get("json_ok") is not None)
    rule_tested = [r for r in ok_results if r.get("rule_ok") is not None]
    correctness = sum(1 for r in rule_tested if r.get("rule_ok")) / max(1, len(rule_tested)) * 100.0

    gen_score = _clamp(gen_tps / 15.0 * 100.0)
    prompt_score = _clamp(prompt_tps / 500.0 * 100.0)
    # 按“每生成 1 token 所需秒数”衡量响应延迟：约 0.14s/token(7t/s) 得高分
    latency_score = _clamp(100.0 - avg_sec_per_token * 60.0)
    if json_tested:
        quality_base = completeness * 0.30 + uniqueness * 0.20 + correctness * 0.20 + \
                       (json_ok_count / json_tested) * 30.0
    else:
        quality_base = completeness * 0.40 + uniqueness * 0.25 + correctness * 0.35
    quality_score = _clamp(quality_base)
    stability_score = success_count / total * 100.0

    total_score = (gen_score * 0.30 + prompt_score * 0.15 + latency_score * 0.15 +
                   quality_score * 0.25 + stability_score * 0.15)
    grade = _score_grade(total_score)

    report = {
        "model": model_name,
        "model_path": m.get("model_path"),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "grade": grade,
        "scores": {
            "生成速度": round(gen_score, 1),
            "提示处理": round(prompt_score, 1),
            "响应延迟": round(latency_score, 1),
            "输出质量": round(quality_score, 1),
            "稳定性": round(stability_score, 1),
            "综合评分": round(total_score, 1),
        },
        "metrics": {
            "gen_tps": round(gen_tps, 2),
            "prompt_tps": round(prompt_tps, 2),
            "avg_wall_seconds": round(avg_wall, 2),
            "avg_sec_per_token": round(avg_sec_per_token, 3),
            "avg_completeness": round(completeness, 1),
            "avg_uniqueness": round(uniqueness, 1),
            "correctness": round(correctness, 1),
            "success": f"{success_count}/{total}",
        },
        "items": results,
    }
    try:
        REPORT_DIR.mkdir(exist_ok=True)
        path = REPORT_DIR / f"performance_{m.get('id')}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        save_json(path, report)
        report["report_path"] = str(path)
    except Exception:
        report["report_path"] = ""
    return report
