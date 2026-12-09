"""Policy files for the run: the policy records in data/extracted/policy/, flattened to long
annual files in data/processed/policy/ (utils/flatten_policies.py), then translated for
hierarchy sectors into data/model/policy/ (model/policies.py)."""
import sys

from CIMS.data_processing.model import policies
from CIMS.data_processing.utils import flatten_policies


def main() -> int:
    if policies.migrate_old_folder():
        return 1
    flatten_policies.main()
    return policies.main()


if __name__ == '__main__':
    sys.exit(main())
