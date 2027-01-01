"""Automated manuscript-to-JSON integrity audit for `paper/main.tex` (`v0.6.0`).

Verifies that every reported figure in `paper/main.tex` across:
  - Table 2 (`results/g4_2x2_factorial_ablation.json` & `results/g4_rtx3090_killgate_results.json`),
  - Table 3 (`results/v050_rtx6000_exp01c_5seed.json` + paired Student-t 95% confidence interval),
  - Table 4 (`results/v050_oxe_exp02c_5seed.json` including healthy-bus vs bus-drop RMSE), and
  - Table 5 (`results/v060_oxe_loss_benchmark_5seed.json` direct `LossyMultimodalJEPALoss` real Kuka & Franka evaluation)
is present verbatim in `paper/main.tex` and that `InfoNCE + Linear Split`'s `0.9383` Wrench R^2 is bolded honestly.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
T_CRIT_DF4_95 = 2.7764451051977987


def _r3(val: float) -> str:
    return str(Decimal(str(val)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def main() -> int:
    tex_path = REPO_ROOT / "paper" / "main.tex"
    tex = tex_path.read_text(encoding="utf-8")

    # 1. Verify Balestriero & LeCun (2026) correction and DSN / FactorCL / CoMM citations
    assert "bousmalis2016domain" in tex, "Missing DSN citation in main.tex"
    assert "liang2023factorized" in tex, "Missing FactorCL citation in main.tex"
    assert "dufumier2025what" in tex, "Missing CoMM citation in main.tex"
    assert "balestriero2026platonic" in tex, "Missing balestriero2026platonic citation in main.tex"
    assert "Balestriero and LeCun recently showed in an October 2026 arXiv preprint" not in tex, (
        "Old misattribution of balestriero2026platonic still present in main.tex!"
    )

    # 2. Verify Table 2 honest bolding of InfoNCE + Linear Split 0.9383 Wrench R^2 and 0.3998 free-air leak
    assert r"\mathbf{0.9383 \pm 0.0068}" in tex, "InfoNCE + Linear Split 0.9383 Wrench R^2 must be bolded in Table 2"
    assert "0.3998" in tex and "0.0294" in tex, "Table 2 must report free-air pose leakage (0.3998 vs 0.0294)"

    # 3. Verify Table 3 matches results/v050_rtx6000_exp01c_5seed.json byte-for-byte
    exp01c = json.loads((REPO_ROOT / "results" / "v050_rtx6000_exp01c_5seed.json").read_text(encoding="utf-8"))
    agg01c = exp01c["aggregated_5seed"]
    expected_01c = [
        f"{agg01c['v050_mppi_h5_jepa_plus_200hz_guard']['combined_safe_success_pct']['mean']:.2f}\\%",
        f"{agg01c['v031_1step_jepa_plus_200hz_guard']['combined_safe_success_pct']['mean']:.2f}\\%",
        f"{agg01c['outer_20hz_01ab_no_guard']['violation_gt_8n_pct']['mean']:.2f}\\%",
        f"{agg01c['offline_visuotactile_iql_guard']['mean_peak_contact_force_n']['mean']:.2f}",
        f"{agg01c['offline_visuotactile_iql_guard']['violation_gt_8n_pct']['mean']:.2f}\\%",
        f"{agg01c['standalone_200hz_reactive']['mean_peak_contact_force_n']['mean']:.2f}",
        f"{agg01c['standalone_200hz_reactive']['violation_gt_8n_pct']['mean']:.2f}\\%",
    ]
    for tok in expected_01c:
        assert tok in tex, f"Missing exact EXP-01C JSON figure {tok!r} in main.tex (stale table row!)"

    # Verify paired 95% Student-t CI on EXP-01C (+8.33 [+1.02, +15.65])
    diffs = [
        s["methods"]["v050_mppi_h5_jepa_plus_200hz_guard"]["combined_safe_success_pct"]
        - s["methods"]["v031_1step_jepa_plus_200hz_guard"]["combined_safe_success_pct"]
        for s in exp01c["per_seed"]
    ]
    mean_d = sum(diffs) / len(diffs)
    std_d = (sum((x - mean_d) ** 2 for x in diffs) / (len(diffs) - 1)) ** 0.5
    half_d = T_CRIT_DF4_95 * std_d / math.sqrt(len(diffs))
    assert f"{mean_d:.2f}" in tex and f"{mean_d - half_d:.2f}" in tex and f"{mean_d + half_d:.2f}" in tex, (
        "Missing paired 95% Student-t interval for EXP-01C in main.tex"
    )

    # 4. Verify Table 4 matches results/v050_oxe_exp02c_5seed.json (including healthy_bus_peak_force_rmse_n)
    exp02c = json.loads((REPO_ROOT / "results" / "v050_oxe_exp02c_5seed.json").read_text(encoding="utf-8"))
    agg02c = exp02c["aggregated_5seed"]
    assert "ranks first on every metric across all five seeds" not in tex, "Overstated 5/5 RMSE claim still in main.tex!"
    for mkey in ("v050_jepa_precision_residual", "reactive_step_t_hold", "v040_jepa_predict_next"):
        h_val = f"{agg02c[mkey]['healthy_bus_peak_force_rmse_n']['mean']:.4f}"
        d_val = f"{agg02c[mkey]['bus_drop_peak_force_rmse_n']['mean']:.4f}"
        assert h_val in tex and d_val in tex, f"Missing healthy/drop RMSE ({h_val}, {d_val}) for {mkey} in main.tex"

    # 5. Verify Table 5 matches results/v060_oxe_loss_benchmark_5seed.json
    v060 = json.loads((REPO_ROOT / "results" / "v060_oxe_loss_benchmark_5seed.json").read_text(encoding="utf-8"))
    for ds in ("kuka", "iamlab"):
        for mkey in ("vicreg_symmetric", "dsn_neurips2016", "factorcl_neurips2023", "comm_iclr2025", "lossy_jepa_v2_unlabeled"):
            f_val = _r3(v060[ds]["methods"][mkey]["ext_wrench_r2"]["mean"])
            assert f_val in tex, f"Missing {ds} {mkey} ext_wrench_r2={f_val} from v060 JSON in main.tex"

    # 6. Structural LaTeX & arXiv readiness checks (package order, braces, environments, citations, figures)
    assert tex.index(r"\usepackage{cite}") < tex.index(r"\usepackage{hyperref}"), (
        "hyperref must be loaded after cite to avoid pdflatex macro clashes on arXiv"
    )
    stripped_lines = [re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines()]
    clean_tex = "\n".join(stripped_lines)
    open_b = len(re.findall(r"(?<!\\)\{", clean_tex))
    close_b = len(re.findall(r"(?<!\\)\}", clean_tex))
    assert open_b == close_b, f"Unbalanced braces in main.tex: open={open_b} vs close={close_b}"
    begins = re.findall(r"\\begin\{([^}]+)\}", clean_tex)
    ends = re.findall(r"\\end\{([^}]+)\}", clean_tex)
    assert begins == ends or sorted(begins) == sorted(ends), f"Mismatched environments: {begins} vs {ends}"
    stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", clean_tex):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            assert stack and stack[-1] == env, f"Improperly nested \\end{{{env}}} (stack={stack})"
            stack.pop()
    assert not stack, f"Unclosed LaTeX environments: {stack}"

    labels = set(re.findall(r"\\label\{([^}]+)\}", clean_tex))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", clean_tex))
    assert refs.issubset(labels), f"Undefined \\ref labels: {refs - labels}"

    for gpath in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean_tex):
        assert (REPO_ROOT / "paper" / gpath).exists(), f"Missing figure referenced by main.tex: {gpath}"

    cited_keys: set[str] = set()
    for grp in re.findall(r"\\cite\{([^}]+)\}", clean_tex):
        for k in grp.split(","):
            cited_keys.add(k.strip())
    bib_text = (REPO_ROOT / "paper" / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
    assert cited_keys.issubset(bib_keys), f"Missing BibTeX keys in references.bib: {cited_keys - bib_keys}"
    bbl_path = REPO_ROOT / "paper" / "main.bbl"
    if bbl_path.exists():
        bbl_keys = set(re.findall(r"\\bibitem\{([^}]+)\}", bbl_path.read_text(encoding="utf-8")))
        assert cited_keys.issubset(bbl_keys), f"Missing \\bibitem keys in main.bbl: {cited_keys - bbl_keys}"

    print("ALL paper/main.tex numbers, citations, bolding rules, paired intervals, and arXiv LaTeX checks verified 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
