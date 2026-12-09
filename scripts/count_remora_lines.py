#!/usr/bin/env python3
"""Line counts quoted in the Remora paper, read from git at pinned commits.

One rule everywhere: code lines only, with blanks and comments (and Python docstrings) removed. Each library
is counted from a clone that holds its pinned commit; nothing has to be checked out::

    python scripts/count_remora_lines.py                                   # this repository
    python scripts/count_remora_lines.py flux ~/flux                       # CUTLASS = its 3rdparty/cutlass submodule
    python scripts/count_remora_lines.py deepgemm ~/DeepGEMM
    python scripts/count_remora_lines.py parallelkittens ~/ThunderKittens

Remora, one addition per axis (COMMIT; the kernel rows are the lines gained over BASE):

| Row                            | MMA | EVT      | Kernel    | Dist op |
|--------------------------------|----:|---------:|----------:|--------:|
| Epilogue: SwiGLU / ReLU^2      |   0 | +10 / 8  |         0 |       0 |
| Format: nvfp4 input            | +40 |        0 |         0 |       0 |
| Base kernel: SM90 / SM100      |   0 |        0 | +59 / 73  |       0 |
| Collective: RS and two-shot AR |   0 |        0 |         0 |    +302 |

Epilogue and format rows: the named definitions below. Base kernel: each architecture's kernel file, for the
hooks, resource carve-out and plumbing (the shared base class gains 179 more, once). Collective: the operator's
file, device code and host-side buffer setup.

Hand-written fused kernels, a copy per variant:

| Library         | Commit  | Copy                                 | Lines | In the original | Its own | Dropped |
|-----------------|---------|--------------------------------------|------:|----------------:|--------:|--------:|
| Flux            | 19831ca | all-gather beside reduce-scatter     |   528 |             431 |      97 |     196 |
| DeepGEMM        | 54e2261 | bf16 MegaMoE beside fp8 x fp4        |   893 |             824 |      69 |     191 |
| ParallelKittens | 67845f5 | AG+GEMM: bf16 H100, bf16 B200, fp8 B200 | 247, 260, 260 |      |         |         |

Flux's original is CUTLASS's SM90 ping-pong kernel. DeepGEMM's two kernels then change together: of the code
lines each later release changes in the copy, 96 % (559d79f), 95 % (66081d4) and 86 % (057ca59) are changed
identically in the original.
"""

import argparse
import ast
import collections
import difflib
import io
import re
import subprocess
import tokenize
from pathlib import Path

COMMIT = "0fde6b3"  # every Remora count is taken here
BASE = "c8ec317"  # upstream main, for the kernel diffs

# row -> units; a unit is (file, name) or (file, function, text of an `if` test inside it)
NAMED = {
    "Epilogue: SwiGLU": [
        ("quack/activation.py", "swiglu"),
        ("quack/epilogue/library.py", "swiglu_mod"),
    ],
    "Epilogue: ReLU^2": [
        ("quack/activation.py", "relu_sq"),
        ("quack/epilogue/library.py", "relu_sq_mod"),
    ],
    "Format: nvfp4 input": [
        ("quack/blockscaled/operand.py", "NVFP4"),
        ("quack/blockscaled/operand.py", "mma_kind_for_pair", 'fmt_a.name == "nvfp4"'),
        ("quack/sm100_utils.py", "MmaMXF4NVF4Op"),
        (
            "quack/sm100_utils.py",
            "make_blockscaled_trivial_tiled_mma",
            "a_dtype is cutlass.Float4E2M1FN",
        ),
    ],
}
FILES = {"Collective: RS and two-shot AR": "quack/distributed/reduce_scatter.py"}
DIFFS = {
    "Base kernel: SM90": "quack/gemm_sm90.py",
    "Base kernel: SM100": "quack/gemm_sm100.py",
    "Base kernel: shared base class": "quack/gemm_base.py",
}

FLUX = "19831ca"
FLUX_CUTLASS = "df8a550"  # the commit Flux pins its CUTLASS submodule at
FLUX_COPY = "src/ag_gemm/sm90_all_gather_gemm_tma_warpspecialized_pingpong.hpp"
FLUX_ORIGINAL = "include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp"

DEEPGEMM_ADDED = "54e2261"  # the commit that adds the bf16 MegaMoE kernel
DEEPGEMM = "057ca59"  # the last release counted, public release 26/09/30
DEEPGEMM_COPY = "deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_moe.cuh"
DEEPGEMM_ORIGINAL = "deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh"

PARALLELKITTENS = "67845f5"
PARALLELKITTENS_KERNELS = [
    "kernels/parallel/ag_gemm/ag_gemm_h100.cu",
    "kernels/parallel/ag_gemm/ag_gemm_b200.cu",
    "kernels/parallel/ag_gemm_fp8/ag_gemm_fp8_b200.cu",
]

SKIP = (
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENDMARKER,
)


def git(repo, *args):
    return subprocess.run(
        ("git", "-C", str(repo), *args), capture_output=True, text=True, check=True
    ).stdout


def source(repo, commit, path):
    return git(repo, "show", f"{commit}:{path}")


def python_code_lines(src):  # line numbers that hold code
    doc = set()
    for node in ast.walk(ast.parse(src)):
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            doc.update(range(node.lineno, node.end_lineno + 1))
    code = set()
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type not in SKIP:
            code.update(range(tok.start[0], tok.end[0] + 1))
    return code - doc


def cxx_code_line(line):  # a C++ line without its // comment, "" when nothing is left
    return re.sub(r"//.*", "", line).strip()


def cxx_code_lines(src):  # the C++ code lines themselves, stripped
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return [line for line in map(cxx_code_line, src.splitlines()) if line]


def span(node):  # a definition's lines, decorators included
    return min(
        [node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]
    ), node.end_lineno


def find(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return node
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return node
    raise KeyError(name)


def count_unit(repo, path, name, if_test=None):
    src = source(repo, COMMIT, path)
    node = find(ast.parse(src), name)
    lo, hi = span(node)
    if if_test is not None:  # the `if` whose test holds if_test, without its else
        branch = next(
            n
            for n in ast.walk(node)
            if isinstance(n, ast.If) and if_test in ast.get_source_segment(src, n.test)
        )
        lo, hi = branch.lineno, branch.body[-1].end_lineno
    return len([line for line in python_code_lines(src) if lo <= line <= hi])


def count_added(repo, path):  # code lines COMMIT adds to path over BASE
    code, added, line = python_code_lines(source(repo, COMMIT, path)), 0, 0
    for row in git(repo, "diff", "-U0", BASE, COMMIT, "--", path).splitlines():
        hunk = re.match(r"@@ -\S+ \+(\d+)", row)
        if hunk:
            line = int(hunk[1])
        elif row.startswith("+") and not row.startswith("+++"):
            added += line in code
            line += 1
    return added


def print_copy(name, original, copy):  # how much of a copied kernel is its original, line for line
    blocks = difflib.SequenceMatcher(None, original, copy, autojunk=False).get_matching_blocks()
    same = sum(block.size for block in blocks)
    print(
        f"{name}: {len(copy)} code lines = {same} in the original + {len(copy) - same} its own; "
        f"{len(original) - same} of the original's {len(original)} dropped"
    )


def changed_lines(repo, commit, path):  # the code lines a commit adds (+) and removes (-) in path
    rows = git(repo, "diff", "-U0", f"{commit}~1", commit, "--", path).splitlines()
    rows = [r for r in rows if r[:1] in ("+", "-") and not r.startswith(("+++", "---"))]
    return collections.Counter(r[0] + cxx_code_line(r[1:]) for r in rows if cxx_code_line(r[1:]))


def remora(repo):
    for row, units in NAMED.items():
        counts = [count_unit(repo, *unit) for unit in units]
        print(
            f"{row:32s} +{sum(counts):<4d} = "
            + " + ".join(f"{unit[1]} {n}" for unit, n in zip(units, counts))
        )
    for row, path in FILES.items():
        print(f"{row:32s} +{len(python_code_lines(source(repo, COMMIT, path))):<4d} = {path}")
    for row, path in DIFFS.items():
        print(f"{row:32s} +{count_added(repo, path):<4d} = {path} over {BASE}")


def flux(repo):
    original = cxx_code_lines(source(repo / "3rdparty/cutlass", FLUX_CUTLASS, FLUX_ORIGINAL))
    print_copy(
        "all-gather ping-pong kernel", original, cxx_code_lines(source(repo, FLUX, FLUX_COPY))
    )


def deepgemm(repo):
    original = cxx_code_lines(source(repo, DEEPGEMM_ADDED, DEEPGEMM_ORIGINAL))
    print_copy(
        "bf16 MegaMoE", original, cxx_code_lines(source(repo, DEEPGEMM_ADDED, DEEPGEMM_COPY))
    )
    later = git(repo, "log", "--format=%h", f"{DEEPGEMM_ADDED}..{DEEPGEMM}", "--", DEEPGEMM_COPY)
    for commit in reversed(later.split()):
        copy = changed_lines(repo, commit, DEEPGEMM_COPY)
        shared = sum((copy & changed_lines(repo, commit, DEEPGEMM_ORIGINAL)).values())
        total = sum(copy.values())
        print(
            f"{commit}: {total} code lines changed in the copy, "
            f"{shared} ({100 * shared / total:.0f} %) changed identically in the original"
        )


def parallelkittens(repo):
    for path in PARALLELKITTENS_KERNELS:
        print(f"{len(cxx_code_lines(source(repo, PARALLELKITTENS, path))):4d} code lines  {path}")


LIBRARIES = {
    "remora": remora,
    "flux": flux,
    "deepgemm": deepgemm,
    "parallelkittens": parallelkittens,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("library", nargs="?", default="remora", choices=LIBRARIES)
    parser.add_argument(
        "repo", nargs="?", type=Path, help="the library's clone (default: this one)"
    )
    args = parser.parse_args()
    if args.repo is None and args.library != "remora":
        parser.error(f"{args.library} needs the path of its clone")
    LIBRARIES[args.library](args.repo or Path(__file__).resolve().parents[1])


if __name__ == "__main__":
    main()
