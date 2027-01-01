"""Verify zero `sorry` / `native_decide` / custom `axiom` declarations, `-DwarningAsError=true`,
Lean 4.36.0 kernel axioms, and safe `torch.load(..., weights_only=True)` usage in `jepa-lossy-multimodal`."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ALLOWED_AXIOMS = {"propext", "Quot.sound", "Classical.choice"}
SORRY_RE = re.compile(r"\b(sorry|admit)\b")
NATIVE_DECIDE_RE = re.compile(r"\bnative_decide\b")
CUSTOM_AXIOM_RE = re.compile(r"^\s*axiom\s+", re.MULTILINE)
NESTED_BLOCK_COMMENT_RE = re.compile(r"/-((?:(?!/\-|\-/).)*)-/", re.DOTALL)

AUDITED_DECLARATIONS: list[tuple[str, str, str]] = [
    (
        "Theorem 1 (Lossy Multimodal Intersection-Complement Factorization, Curved-Gravity Residualization & Blackout Invariance)",
        "LossyMultimodalProof.lean",
        "LossyMultimodalJEPA.theorem1_lossy_multimodal_intersection_complement_verified",
    ),
    (
        "Theorem 2 (v0.3.0 Alive-Frame Huber Clipping, Post-Lift Payload Tare & 200 Hz <=8 N Force-Admittance Guard)",
        "LossyMultimodalProof.lean",
        "LossyMultimodalJEPA.theorem2_v030_huber_tare_and_force_reflex_verified",
    ),
    (
        "Theorem 3 (v0.4.0 Sim-to-Real Open X-Embodiment Substep Averaging Blindness & JEPA 1-Step Spike Anticipation)",
        "LossyMultimodalProof.lean",
        "LossyMultimodalJEPA.theorem3_v040_sim2real_substep_anticipation_verified",
    ),
    (
        "Theorem 4 (v0.5.0 Precision-Gated Residual Spike Forecaster & Multi-Step Collar-Funnel Latent World-Model MPC)",
        "LossyMultimodalProof.lean",
        "LossyMultimodalJEPA.theorem4_v050_gate_anchored_residual_and_horizon_mpc_verified",
    ),
]


def strip_lean_comments(src: str) -> str:
    text = src
    while True:
        nxt = NESTED_BLOCK_COMMENT_RE.sub("", text)
        if nxt == text:
            break
        text = nxt
    return re.sub(r"--.*$", "", text, flags=re.MULTILINE)


def find_lake_executable() -> str | None:
    lake = shutil.which("lake")
    if lake:
        return lake
    elan_lake = Path.home() / ".elan" / "bin" / ("lake.exe" if os.name == "nt" else "lake")
    return str(elan_lake) if elan_lake.exists() else None


def resolve_toolchain_arg(lean_dir: Path, lake_bin: str) -> list[str]:
    tc_file = lean_dir / "lean-toolchain"
    if not tc_file.exists():
        return []
    pinned = tc_file.read_text(encoding="utf-8").strip()
    toolchains_dir = Path.home() / ".elan" / "toolchains"
    normalized = pinned.replace("/", "--").replace(":", "---")
    if (toolchains_dir / normalized).exists() or (toolchains_dir / pinned).exists():
        return []
    for alias in ("lean4-v4.36.0", "stable"):
        if (toolchains_dir / alias).exists():
            ver = subprocess.run([lake_bin, f"+{alias}", "--version"], capture_output=True, text=True, check=False)
            if "4.36.0" in (ver.stdout + ver.stderr):
                return [f"+{alias}"]
    return []


def audit_torch_load_safety(repo_root: Path) -> list[str]:
    unsafe_hits: list[str] = []
    for sub in ("src", "benchmarks", "scripts", "tests"):
        folder = repo_root / sub
        if not folder.exists():
            continue
        for py in sorted(folder.rglob("*.py")):
            if py.name == "verify_lean_zero_sorry.py":
                continue
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "load"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "torch"
                ):
                    has_safe_kw = any(
                        kw.arg == "weights_only" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                        for kw in node.keywords
                    )
                    if not has_safe_kw:
                        unsafe_hits.append(f"{py.relative_to(repo_root)}:{node.lineno}:torch.load without weights_only=True")
    return unsafe_hits


def parse_per_decl_axioms(output: str) -> dict[str, list[str]]:
    per_decl: dict[str, list[str]] = {}
    for m_none in re.finditer(r"'([^'\r\n]+)'\s+does not depend on any axioms", output):
        per_decl[m_none.group(1)] = []
    for m_dep in re.finditer(r"'([^'\r\n]+)'\s+depends on axioms:\s*\[([^\]]*)\]", output, flags=re.DOTALL):
        per_decl[m_dep.group(1)] = [a.strip() for a in m_dep.group(2).split(",") if a.strip()]
    return per_decl


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    lean_dir = repo_root / "lean"
    lean_files = sorted(p for p in lean_dir.glob("*.lean") if p.name != "lakefile.lean")

    sorry_hits, native_hits, axiom_hits = [], [], []
    for lf in lean_files:
        cleaned = strip_lean_comments(lf.read_text(encoding="utf-8"))
        sorry_hits.extend(f"{lf.name}:{m.group(0)}" for m in SORRY_RE.finditer(cleaned))
        native_hits.extend(f"{lf.name}:{m.group(0)}" for m in NATIVE_DECIDE_RE.finditer(cleaned))
        axiom_hits.extend(f"{lf.name}:{m.group(0).strip()}" for m in CUSTOM_AXIOM_RE.finditer(cleaned))

    lake_bin = find_lake_executable()
    if lake_bin is None:
        raise RuntimeError("lake executable not found")
    tc_args = resolve_toolchain_arg(lean_dir, lake_bin)
    subprocess.run([lake_bin, *tc_args, "build"], cwd=str(lean_dir), check=True, capture_output=True, text=True)

    probe_lines = [f"import {Path(fn).stem}" for _, fn, _ in AUDITED_DECLARATIONS]
    probe_lines.extend([f"#print axioms {decl}" for _, _, decl in AUDITED_DECLARATIONS])
    with tempfile.NamedTemporaryFile(mode="w", suffix=".lean", dir=str(lean_dir), delete=False, encoding="utf-8") as tmp:
        tmp.write("\n".join(probe_lines) + "\n")
        tmp_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            [lake_bin, *tc_args, "env", "lean", "-DwarningAsError=true", str(tmp_path.name)],
            cwd=str(lean_dir),
            check=True,
            capture_output=True,
            text=True,
        )
        per_decl = parse_per_decl_axioms(proc.stdout + "\n" + proc.stderr)
    finally:
        tmp_path.unlink(missing_ok=True)

    axioms_used = sorted({ax for axs in per_decl.values() for ax in axs})
    disallowed = [a for a in axioms_used if a not in ALLOWED_AXIOMS]
    missing = [decl for _, _, decl in AUDITED_DECLARATIONS if decl not in per_decl]
    unsafe_loads = audit_torch_load_safety(repo_root)

    tsv_lines = ["paper_theorem\tlean_file\tdeclaration\tkernel_axioms"]
    for label, fn, decl in AUDITED_DECLARATIONS:
        tsv_lines.append(f"{label}\t{fn}\t{decl}\t{','.join(per_decl.get(decl, [])) or 'none'}")
    (lean_dir / "declarations.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    passed = not (sorry_hits or native_hits or axiom_hits or disallowed or missing or unsafe_loads)
    report = {
        "passed": passed,
        "files_checked": [f.name for f in lean_files],
        "sorry_count": len(sorry_hits),
        "native_decide_count": len(native_hits),
        "custom_axiom_declarations": axiom_hits,
        "per_declaration_axioms": per_decl,
        "axioms_used": axioms_used,
        "unsafe_torch_load_calls": unsafe_loads,
    }
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
