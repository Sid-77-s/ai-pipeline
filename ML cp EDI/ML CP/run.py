"""Convenient one-click runner for any IDE (VS Code, PyCharm, etc.)."""
import subprocess
import sys
from pathlib import Path

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).parent

# Auto-detect project virtual environment python if not already running inside one
venv_python = ROOT / ".venv" / "Scripts" / "python.exe"
alt_venv_python = Path(r"C:\ml cp\.venv\Scripts\python.exe")
if venv_python.exists():
    PYTHON = str(venv_python)
elif alt_venv_python.exists() and ("site-packages" not in sys.prefix and ".venv" not in sys.executable.lower()):
    PYTHON = str(alt_venv_python)
else:
    PYTHON = sys.executable


def run_command(title: str, args: list[str]) -> None:
    print(f"\n{'=' * 60}\n>> {title}\n{'=' * 60}")
    cmd = [PYTHON] + args
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        print(f"[FAIL] Exit code: {result.returncode}")
    else:
        print(f"[OK] Completed successfully.")


def main() -> None:
    print("Synthetic Banking Support Pipeline - Quick Runner")
    print("Using Python interpreter:", PYTHON)

    if len(sys.argv) > 1:
        choice = sys.argv[1]
    else:
        print("\nChoose an action:")
        print("1) Run all unit tests (pytest)")
        print("2) Generate synthetic dataset")
        print("3) Run benchmark comparison")
        print("4) Run EVERYTHING (Tests + Generation + Evaluation)")
        choice = input("\nEnter choice (1-4) [default: 4]: ").strip() or "4"

    if choice == "1":
        run_command("Running Unit Tests", ["-m", "pytest", "tests", "-v"])
    elif choice == "2":
        run_command(
            "Generating Synthetic Trajectories",
            ["-m", "src.synthbank.cli", "generate", "--seeds", "seeds/seeds.jsonl", "--output", "data/generated", "--variants", "12"]
        )
    elif choice == "3":
        run_command(
            "Running Baseline Comparison",
            ["-m", "src.synthbank.cli", "compare", "--benchmark", "data/evaluation/heldout.jsonl", "--seeds", "seeds/seeds.jsonl", "--variants", "12", "--output", "reports/baselines_comparison.json"]
        )
    elif choice == "4":
        run_command("1/3 Running Unit Tests", ["-m", "pytest", "tests", "-v"])
        run_command(
            "2/3 Generating Synthetic Trajectories",
            ["-m", "src.synthbank.cli", "generate", "--seeds", "seeds/seeds.jsonl", "--output", "data/generated", "--variants", "12"]
        )
        run_command(
            "3/3 Running Baseline Comparison",
            ["-m", "src.synthbank.cli", "compare", "--benchmark", "data/evaluation/heldout.jsonl", "--seeds", "seeds/seeds.jsonl", "--variants", "12", "--output", "reports/baselines_comparison.json"]
        )
        print("\n[DONE] Full pipeline completed! Check output in 'data/generated/' and 'reports/'.")
    else:
        print("Invalid option selected.")


if __name__ == "__main__":
    main()
