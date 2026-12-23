"""The README's Python blocks run as a reader copies them: from the first to the last, in one session."""
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

BLOCKS = re.findall(r"^```python\n(.*?)^```", (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8"),
                    flags=re.S | re.M)


def _run(blocks, folder):
    done = subprocess.run([sys.executable, "-c", "\n".join(blocks)], cwd=folder, env={**os.environ, "JAX_PLATFORMS": "cpu"},
                          capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout


def test_the_readme_runs_from_top_to_bottom(tmp_path):
    """The blocks that need no extra; the numbers the first one states are the ones it prints."""
    plain = [block for block in BLOCKS if "pulseq" not in block]
    assert len(plain) == 2
    both, velocity, neither = re.search(r"([\d.]+) ms/um\^2 with both, ([\d.]+) with velocity alone.*?and ([\d.]+) with neither",
                                        plain[0], flags=re.S).groups()
    again = "design_waveform_now(b_delta=1.0, limits=prisma, TE=0.08, n_t=161, timing=timing, {}).b_value / 1e9"
    numbers = f"print('NUMBERS', *(f'{{b:.2f}}' for b in (d.b_value / 1e9, {again.format('null_M2=False')}, " \
              f"{again.format('null_M1=False, null_M2=False')})))"
    assert f"NUMBERS {both} {velocity} {neither}" in _run([plain[0], numbers, plain[1]], tmp_path)


def test_the_readme_export_runs_after_the_first_block(tmp_path):
    """The Pulseq block uses the first block's design and writes the file it names."""
    pytest.importorskip("pypulseq")
    export, = [block for block in BLOCKS if "pulseq" in block]
    _run([BLOCKS[0], export], tmp_path)
    assert (tmp_path / "design.seq").stat().st_size > 0
