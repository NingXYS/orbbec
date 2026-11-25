"""隔离加载 PyOrbbecSDK v2.x，避免与 Astra/DC1 用的 v1 `pyorbbecsdk` 抢同一导入名。

v1 是 site-packages / third_party/pyorbbecsdk-v1 里的顶层扩展模块；
v2 优先从 ORBBEC_SDK_V2_ROOT 或 /home/ning/Yolo/.venv（v2.10.6）加载，
无对应目录时回退 third_party/pyorbbecsdk2/。
同一进程只能加载其中一个：open_camera 按 backend 二选一。
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Optional

from common.paths import ROOT

LOGGER = logging.getLogger("graspnet_orbbec.capture.sdk_v2")

YOLO_VENV_V2_ROOT = Path("/home/ning/Yolo/.venv/lib/python3.10/site-packages")
V2_ROOT = ROOT / "third_party" / "pyorbbecsdk2"
V2_PKG = V2_ROOT / "pyorbbecsdk"
V2_LIB = V2_PKG / "libOrbbecSDK.so.2"

_CACHED: Optional[ModuleType] = None


def _resolve_v2_root() -> Path:
    """按优先级定位 PyOrbbecSDK v2 根目录。"""
    candidates: list[Path] = []
    env_root = os.environ.get("ORBBEC_SDK_V2_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    candidates.append(YOLO_VENV_V2_ROOT)
    candidates.append(V2_ROOT)
    for candidate in candidates:
        if (candidate / "pyorbbecsdk" / "__init__.py").exists():
            return candidate
    raise RuntimeError(
        f"未找到 PyOrbbecSDK v2：已检查 {[str(c) for c in candidates]}。"
        "请确认 /home/ning/Yolo/.venv 或执行 bash scripts/install_pyorbbecsdk2.sh"
    )


def _preload_native_libs(v2_pkg: Path) -> None:
    """先把 v2 的 SONAME 装进进程，避免 LD_LIBRARY_PATH 里的 v1 libOrbbecSDK 抢先。"""
    lib_dir = str(v2_pkg)
    old = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [p for p in old.split(os.pathsep) if p]
    if lib_dir not in parts:
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([lib_dir] + parts)
    v2_lib = v2_pkg / "libOrbbecSDK.so.2"
    if v2_lib.exists():
        ctypes.CDLL(str(v2_lib), mode=ctypes.RTLD_GLOBAL)


def _is_v2_module(mod: ModuleType, expected_root: Optional[Path] = None) -> bool:
    loc = str(getattr(mod, "__file__", "") or "")
    if "pyorbbecsdk-v1" in loc:
        return False
    major = getattr(mod, "get_version_major", None)
    if callable(major):
        try:
            if int(major()) == 2:
                return True
        except Exception:
            pass
    if "pyorbbecsdk2" in loc:
        return True
    if expected_root is not None and loc:
        try:
            return Path(loc).resolve().is_relative_to(expected_root.resolve())
        except Exception:
            return False
    return False


def import_sdk_v2() -> ModuleType:
    """导入 PyOrbbecSDK v2，返回 `pyorbbecsdk` 模块对象。"""
    global _CACHED
    if _CACHED is not None:
        return _CACHED

    v2_root = _resolve_v2_root()
    existing = sys.modules.get("pyorbbecsdk")
    if existing is not None:
        if _is_v2_module(existing, v2_root):
            _CACHED = existing
            return existing
        raise RuntimeError(
            "当前进程已加载 PyOrbbecSDK v1，无法再加载 v2。"
            "请只打开一种相机（camera.backend=gemini305 / gemini336l 或 astra），并重启进程。"
        )

    v2_pkg = v2_root / "pyorbbecsdk"
    _preload_native_libs(v2_pkg)
    if str(v2_root) not in sys.path:
        sys.path.insert(0, str(v2_root))
    import pyorbbecsdk as ob  # noqa: WPS433  隔离路径后的首次导入

    loc = str(getattr(ob, "__file__", "") or "")
    if not _is_v2_module(ob, v2_root):
        raise RuntimeError(f"导入到了错误的 pyorbbecsdk：{loc}（期望 {v2_root}）")
    ver = getattr(ob, "__version__", None)
    if not ver and hasattr(ob, "get_version_major"):
        ver = f"{ob.get_version_major()}.{ob.get_version_minor()}.{ob.get_version_patch()}"
    LOGGER.info("已加载 PyOrbbecSDK v2 %s  (%s)", ver or "?", loc)
    _CACHED = ob
    return ob
