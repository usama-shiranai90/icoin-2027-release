"""Regression checks against the four camera-ready tables, independent of line endings."""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper/icoin2027"
EXPECTED = {
    "t1_criteria.tex": "bddc3ff26aa60a0fe327ed775a27b24b3a5b95cf445e24e887dc04d45b8a41c2",
    "t2_performance.tex": "b7c453aa3ab0e8266c5860620b05c3987f34ef85debc2736568c6549fa0e2508",
    "t3_classes.tex": "7315703f236a476aa5229ece281480efca2517f0af71a076ce778990e5438474",
    "t4_lookup.tex": "d129b1abc058b71e9a0449a6c606de8c8dfeb9f5627c815535f16a6f71bc7454"
}


def test_rebuilt_tables_match_camera_ready(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PAPER / "scripts"))
    import prepare

    monkeypatch.setattr(prepare, "GENERATED", tmp_path)
    prepare.main()
    actual = {p.name: hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
              for p in tmp_path.glob("*.tex")}
    assert actual == EXPECTED


def test_number_checker(tmp_path):
    # Run the original checker with a temporary destination for its report.
    script = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path('paper/icoin2027/scripts').resolve()))
import check_numbers as checker
original = Path.write_text
def write(path, data, **kwargs):
    assert path.name == 'TRACEABILITY.md'
    return original(Path(sys.argv[1]), data, **kwargs)
Path.write_text = write
checker.main()
"""
    report = tmp_path / "trace.md"
    run = subprocess.run([sys.executable, "-X", "utf8", "-c", script, str(report)],
                         cwd=ROOT, capture_output=True, encoding="utf-8")
    assert run.returncode == 0, run.stdout + run.stderr
    assert "181/181 checks passed" in run.stdout
    assert report.read_text(encoding="utf-8") == (PAPER / "TRACEABILITY.md").read_text(encoding="utf-8")
