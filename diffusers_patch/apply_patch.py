#!/usr/bin/env python
"""
KnowChange Diffusers Patch Installer
=================================
Automatically install ControlTextNetModel patch into diffusers.

Usage:
    python apply_patch.py

After installation, use:
    from diffusers import ControlTextNetModel
    from diffusers.models.controlnets import ControlTextNetModel
"""

from __future__ import print_function
import os
import sys
import shutil
from pathlib import Path


# ─────────────────────────────────────────────
# 1. Find diffusers installation path
# ─────────────────────────────────────────────
def find_diffusers_path():
    import diffusers as d
    return Path(d.__file__).parent


def get_diffusers_version():
    import diffusers
    return diffusers.__version__


# ─────────────────────────────────────────────
# 2. Path setup
# ─────────────────────────────────────────────
def get_paths(diffusers_root):
    return {
        "controlnet_file": diffusers_root / "models" / "controlnets" / "controlnet_textCov.py",
        "controlnets_init": diffusers_root / "models" / "controlnets" / "__init__.py",
        "models_init": diffusers_root / "models" / "__init__.py",
        "diffusers_init": diffusers_root / "__init__.py",
    }


# ─────────────────────────────────────────────
# 3. Patch constants
# ─────────────────────────────────────────────

CONTROLNETS_INIT_ADD = '    from .controlnet_textCov import ControlTextNetModel'


# ─────────────────────────────────────────────
# 4. Helper functions
# ─────────────────────────────────────────────

def patch_file(filepath, marker, new_line, after=None):
    """Add a line to a file if it does not already exist."""
    if not filepath.exists():
        print("  [WARN] File not found: " + str(filepath))
        return False

    content = filepath.read_text(encoding="utf-8")

    if new_line.strip() in content:
        print("  [SKIP] Already patched: " + filepath.name)
        return True

    lines = content.split("\n")
    insert_idx = None

    for i, line in enumerate(lines):
        if marker in line:
            insert_idx = i + 1
            break

    if insert_idx is None:
        print("  [WARN] Marker not found: " + marker + " in " + filepath.name)
        return False

    lines.insert(insert_idx, new_line)
    filepath.write_text("\n".join(lines), encoding="utf-8")
    print("  [OK]   Patched: " + filepath.name)
    return True


def patch_models_init(filepath):
    """Patch models/__init__.py, add _import_structure entry."""
    if not filepath.exists():
        print("  [WARN] File not found: " + str(filepath))
        return False

    content = filepath.read_text(encoding="utf-8")
    marker = '    _import_structure["controlnets.multicontrolnet_union"] = ["MultiControlNetUnionModel"]'
    new_entry = '    _import_structure["controlnets.controlnet_textCov"] = ["ControlTextNetModel"]'

    if new_entry.strip() in content:
        print("  [SKIP] Already patched: " + filepath.name)
        return True

    lines = content.split("\n")
    insert_idx = None
    for i, line in enumerate(lines):
        if marker in line:
            insert_idx = i + 1
            break

    if insert_idx is None:
        print("  [WARN] Marker not found in: " + filepath.name)
        return False

    lines.insert(insert_idx, new_entry)
    filepath.write_text("\n".join(lines), encoding="utf-8")
    print("  [OK]   Patched: " + filepath.name)
    return True


def patch_diffusers_init(filepath):
    """Patch diffusers/__init__.py, add lazy import entry."""
    if not filepath.exists():
        print("  [WARN] File not found: " + str(filepath))
        return False

    content = filepath.read_text(encoding="utf-8")
    marker = '    "models": [],'
    new_entry = '    "models.controlnets.controlnet_textCov": ["ControlTextNetModel"],'

    if new_entry.strip() in content:
        print("  [SKIP] Already patched: " + filepath.name)
        return True

    lines = content.split("\n")
    insert_idx = None
    for i, line in enumerate(lines):
        if line.strip() == marker.strip():
            insert_idx = i + 1
            break

    if insert_idx is None:
        print("  [WARN] Marker not found in: " + filepath.name)
        return False

    lines.insert(insert_idx, new_entry)
    filepath.write_text("\n".join(lines), encoding="utf-8")
    print("  [OK]   Patched: " + filepath.name)
    return True


# ─────────────────────────────────────────────
# 5. Main install function
# ─────────────────────────────────────────────

def install():
    print("=" * 60)
    print("KnowChange Diffusers Patch Installer")
    print("=" * 60)

    diffusers_root = find_diffusers_path()
    version = get_diffusers_version()
    print()
    print("[*] diffusers version: " + version)
    print("[*] diffusers path:    " + str(diffusers_root))
    print()

    paths = get_paths(diffusers_root)

    # Check source file
    source_py = Path(__file__).parent / "controlnet_textCov.py"
    if not source_py.exists():
        print("[ERROR] Source file not found: controlnet_textCov.py")
        print("        Please ensure it exists in: " + str(source_py))
        return False

    # Step 1: Copy model file
    print("[1/4] Copying controlnet_textCov.py ...")
    dest = paths["controlnet_file"]
    if dest.exists():
        print("  [WARN] Will overwrite existing file")
    shutil.copy2(source_py, dest)
    print("  [OK]   -> " + str(dest.relative_to(diffusers_root)))

    # Step 2: Patch controlnets/__init__.py
    print()
    print("[2/4] Patching controlnets/__init__.py ...")
    patch_file(
        paths["controlnets_init"],
        marker='from .controlnet_union import ControlNetUnionModel',
        new_line=CONTROLNETS_INIT_ADD,
        after='from .controlnet_union import ControlNetUnionModel'
    )

    # Step 3: Patch models/__init__.py
    print()
    print("[3/4] Patching models/__init__.py ...")
    patch_models_init(paths["models_init"])

    # Step 4: Patch diffusers/__init__.py
    print()
    print("[4/4] Patching diffusers/__init__.py ...")
    patch_diffusers_init(paths["diffusers_init"])

    print()
    print("=" * 60)
    print("[SUCCESS] Patch installed!")
    print("=" * 60)
    print()
    print("You can now import:")
    print("  from diffusers import ControlTextNetModel")
    print("  from diffusers.models.controlnets import ControlTextNetModel")
    print()
    print("To uninstall: python apply_patch.py --uninstall")
    print("Or reinstall diffusers: pip install --force-reinstall diffusers")
    return True


def uninstall():
    """Remove the patch."""
    print("=" * 60)
    print("KnowChange Diffusers Patch Uninstaller")
    print("=" * 60)
    print()

    diffusers_root = find_diffusers_path()
    paths = get_paths(diffusers_root)

    if paths["controlnet_file"].exists():
        paths["controlnet_file"].unlink()
        print("[DEL] Removed: " + paths["controlnet_file"].name)
    else:
        print("[SKIP] File not found: " + paths["controlnet_file"].name)

    print()
    print("[!] Note: __init__.py changes require manual restoration")
    print("    Reinstall diffusers: pip install --force-reinstall diffusers")


if __name__ == "__main__":
    if "--uninstall" in sys.argv:
        uninstall()
    else:
        install()
