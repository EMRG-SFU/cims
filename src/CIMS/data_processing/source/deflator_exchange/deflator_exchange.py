"""
Currency deflator and exchange rate tables, built with the shared package.

The builder lives in the deflator-exchange package (EMRG-SFU/deflator-exchange),
which CIMS and the technology database both use. This module keeps the old
import path and runs the package on CIMS's own folders:

    data/extracted/currency/  ->  data/processed/currency/currency-deflator.csv
                                  data/processed/currency/currency-exchange.csv

Usage
-----
    python -m CIMS.data_processing.source.deflator_exchange.deflator_exchange
"""

from deflator_exchange.deflator_exchange import *  # noqa: F401,F403  (the builder's public names)
from deflator_exchange.deflator_exchange import _write  # noqa: F401  (used by technology_database/pipeline/currency.py)
from deflator_exchange.deflator_exchange import main as _package_main

from CIMS.data_processing.common import paths

RAW_DIR = paths.EXTRACTED / 'currency'
OUT_DIR = paths.PROCESSED / 'currency'


def main() -> None:
    _package_main(['--raw-dir', str(RAW_DIR), '--out-dir', str(OUT_DIR)])


if __name__ == '__main__':
    main()
