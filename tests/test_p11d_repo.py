"""P11.7 first part (DEC-91): .gitignore lines, the README lines for the images, the claims block still equals scripts/claims.py."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import claims as C  # noqa: E402

LINES = ["runs/**/*.pt", "runs/**/*.npz", "data/raw/ntsb/", ".agents/", ".claude/", "_packages/", "skills-lock.json"]


def test_gitignore_has_the_seven_lines_and_the_old_ones():
    t = (ROOT / ".gitignore").read_text(encoding="utf-8").split("\n")
    for ln in LINES + ["__pycache__/", "data/cache/*", "!data/cache/*.manifest.json"]:
        assert ln in t, ln


def test_readme_names_the_images_and_the_commands():
    t = (ROOT / "README.md").read_text(encoding="utf-8")
    for s in ("docker pull ghcr.io/rohnnam/fleetstate-api:cpu", "docker pull ghcr.io/rohnnam/fleetstate-dashboard:cpu",
              "docker tag ghcr.io/rohnnam/fleetstate-api:cpu fleetstate-api:cpu", "docker tag ghcr.io/rohnnam/fleetstate-dashboard:cpu fleetstate-dashboard:cpu",
              "docker compose -f docker/compose.yaml up\n", "No GPU image is published", "never run on a GPU"):
        assert s in t, s


def test_the_claims_block_is_unchanged():
    t = (ROOT / "README.md").read_text(encoding="utf-8")
    assert C.readme_statuses(t) == {c["claim"]: c["status"] for c in C.compute(str(ROOT))}
