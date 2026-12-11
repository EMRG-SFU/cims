"""
Model-input energy prices for the sector scripts.

Reads the files written by the energy price stage of process_source_data (price_projection.py, which runs
price_history.py) from processed/energy-prices:
    energy-prices.csv              production cost by fuel (region or 'generic'), 2000-2100, 2025_CAD/GJ
    energy-price-multipliers.csv   end-use price (incl. the four taxes) / production cost, region x fuel x CIMS sector
    tax-federal-fuel.csv, tax-provincial-fuel.csv, tax-federal-sales.csv, tax-provincial-sales.csv
                                   each tax in 2025_CAD/GJ, same rows as the multipliers
"""
import pandas as pd

from CIMS.data_processing.common import paths

PRICE_DIR = paths.PROCESSED / 'energy-prices'


def _read(name: str) -> pd.DataFrame:
    path = PRICE_DIR / name
    if not path.exists():
        raise FileNotFoundError(f'{path} not found: run the energy price stage of process_source_data '
                                '(energy_prices.price_projection).')
    return pd.read_csv(path)


def load_production_costs() -> pd.DataFrame:
    """Columns: Region, Energy, Unit, Source, Year, Price."""
    return _read('energy-prices.csv')


def load_multipliers() -> pd.DataFrame:
    """Columns: Region, Energy, Sector, Unit, Source, Year, Multiplier."""
    return _read('energy-price-multipliers.csv')


TAXES = {'federal_fuel': 'tax-federal-fuel.csv', 'provincial_fuel': 'tax-provincial-fuel.csv',
         'federal_sales': 'tax-federal-sales.csv', 'provincial_sales': 'tax-provincial-sales.csv'}


def load_tax(name: str) -> pd.DataFrame:
    """One of TAXES ('federal_fuel', 'provincial_fuel', 'federal_sales', 'provincial_sales').
    Columns: Region, Energy, Sector, Unit, Source, Year, Value (2025_CAD/GJ, inside the end-use price)."""
    return _read(TAXES[name])
