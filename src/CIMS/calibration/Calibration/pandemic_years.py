"""
Pandemic years at travel-mode nodes.

Passenger travel fell sharply in 2020 and 2021. At travel-mode nodes (the
choice between cars, transit, and walking or cycling, and the bus nodes below
transit) the calibration targets for those years record that drop, and the
fitted FICs follow it. The Ontario urban mode node shows both problems:

- In 2020, transit and single-occupancy cars fitted to exactly 0, between
  about 22 million and 43 million (transit) in 2019 and 2021. Where demand
  falls so far that no technology needs new stock, no FIC moves the
  competition and the fit has nothing to work with.
- In 2021 to 2023, the fits swing (transit 43 to 88 million, single-occupancy
  cars -13 to -19 million), so a forecast that starts from a median over
  those years carries the pandemic forward.

So the market-share fit holds the FICs of the year before 2020 through 2020
and 2021 at these nodes (`optimize_ms.optimize_total_market_share_fic`), and
the FIC extension leaves 2020 and 2021 out of its window at these nodes
(`Utility/extend_fics.py`). Other nodes keep every year.

`TRAVEL_MODE_NODES` is a regular expression matched against the node's
branch name; pass another one (or '' to turn the exception off) to the fit or
the extension.
"""

import re

PANDEMIC_YEARS = (2020, 2021)

# Mode.Urban, Mode.Intercity Land and any other mode-choice node, plus the bus
# nodes, whose ridership fell the same way.
TRAVEL_MODE_NODES = r"\.Transportation Passenger\.(Mode\.[^.]+|Transit\.Public Bus|Intercity Bus)$"


def is_travel_mode(node, pattern=TRAVEL_MODE_NODES):
    """Whether `node` (a branch name) is a travel-mode node."""
    return bool(pattern) and re.search(pattern, node) is not None


def pandemic_years_for(node, pattern=TRAVEL_MODE_NODES, years=PANDEMIC_YEARS):
    """The pandemic years to set aside at `node`: `years` at a travel-mode node, none elsewhere."""
    return {int(y) for y in (years or ())} if is_travel_mode(node, pattern) else set()
