"""Create or update the labels used for data change requests on EMRG-SFU/cims.

Requires the GitHub CLI (`gh`), signed in with write access to the repository.

Usage:
    python tools/create_issue_labels.py            # dry run: print the commands
    python tools/create_issue_labels.py --apply    # create or update the labels
"""

import argparse
import shutil
import subprocess
import sys

REPO = "EMRG-SFU/cims"

# name: (colour, description)
LABELS = {
    "data-change-request": ("5319e7", "Request to change model data (set by the issue template)"),
    "techdb": ("1d76db", "Fix lands in the technology database: parameters, archetypes, costs"),
    "hierarchy": ("0e8a16", "Fix lands in the model hierarchy: nodes, names, service requests"),
    "targets": ("fbca04", "Fix lands in target data or target adjustments"),
    "ceedc": ("b60205", "Fix belongs in the CEEDC database rebuild"),
    "calibration": ("c5def5", "Raised while calibrating a sector"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="run the commands instead of printing them")
    parser.add_argument("--repo", default=REPO)
    args = parser.parse_args()

    if args.apply and shutil.which("gh") is None:
        print("The GitHub CLI (gh) isn't on PATH.", file=sys.stderr)
        return 1

    for name, (colour, description) in LABELS.items():
        cmd = [
            "gh", "label", "create", name,
            "--repo", args.repo,
            "--color", colour,
            "--description", description,
            "--force",  # updates the label if it already exists
        ]
        if args.apply:
            subprocess.run(cmd, check=True)
            print(f"ok  {name}")
        else:
            print(" ".join(f'"{c}"' if " " in c else c for c in cmd))

    if not args.apply:
        print("\nDry run. Add --apply to create the labels.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
