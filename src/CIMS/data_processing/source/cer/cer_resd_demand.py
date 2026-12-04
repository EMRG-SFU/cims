"""
CER Demand by CIMS Node

Maps CER energy demand data to CIMS nodes using config/mapping/cer-to-cims.csv and
aggregates fuel demand (PJ) by region, cims_node, fuel, and year.

Input files (extracted/gov-can/cer/demand-data-update/):
    vDmd-CIMS.csv      — general energy demand        (Sector + Enduse)
    vDmd_OG-CIMS.csv   — oil & gas energy demand      (Sector + Enduse)
    vTrDmd-CIMS.csv    — transport energy demand      (Sector + Technology)
    vFsDmd-CIMS.csv    — feedstock demand             (Sector only)
    vTrFsDmd-CIMS.csv  — transport feedstock demand   (Sector + Technology)

Output: processed/gov-can/cer/cer-resd-demand.csv
    Columns: Region | Node | Variable | Unit | Source | Year | Value

Biomass for Pulp and Paper and Light Industrial is replaced with StatCan
25-10-0031 (stats_can/biomass_demand.py, replace_cer_biomass); those rows are
labelled Source = 'StatCan 25-10-0031 (biomass_demand)'.

Petroleum Refining fuels at the sector node are replaced with StatCan RESD
refinery fuel (stats_can/refinery_fuel.py, replace_cer_refinery_fuel);
labelled Source = 'StatCan RESD 25-10-0029 (refinery_fuel)'.

Sectors that config/mapping/sector.csv sets to ``energy-source = resd`` get no CER
rows at all: their energy and feedstock come from StatCan instead
(stats_can/resd_sector_demand.py, replace_with_resd). Every other sector keeps the
CER rows.
"""

import pandas as pd
from pathlib import Path
from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.controls_conversions import MAPPINGS_PATH
from CIMS.data_processing.source.stats_can.biomass_demand import replace_cer_biomass
from CIMS.data_processing.source.stats_can.refinery_fuel import replace_cer_refinery_fuel

CER_DIR         = paths.EXTRACTED / "gov-can/cer/demand-data-update"
MAP_FILE        = paths.CONFIG / "mapping/cer-to-cims.csv"
ENERGY_MAP_FILE = paths.CONFIG / "mapping/energy.csv"
REGION_MAP_FILE = paths.CONFIG / "mapping/region.csv"
OUTPUT_DIR      = paths.PROCESSED / "gov-can/cer"
OUTPUT_FILE     = OUTPUT_DIR / "cer-resd-demand.csv"

# CER Area values that don't match the region_map CER column exactly
_AREA_NORMALIZE = {
    "newfoundland":        "Newfoundland and Labrador",
    "northwest territory": "Northwest Territories",
    "yukon territory":     "Yukon",
}

# CER fuel names that differ from their energy_map CER column only by spelling
_FUEL_NORMALIZE = {
    "electric":                  "electricity",
    "petrochemical feedstocks":  "petrochemical feedstock",
    "coke oven gas":             "coke",
}


def build_fuel_lookup(energy_map: pd.DataFrame) -> dict:
    """Return {cer_fuel_lower: cims_fuel} for unambiguous 1-to-1 mappings.

    Entries where the same CER fuel maps to multiple CIMS fuels (e.g. Biomass,
    Coal, Natural Gas) are excluded and handled by special-case logic instead.
    """
    mapping: dict = {}
    ambiguous: set = set()

    for _, row in energy_map.iterrows():
        cer_val = row.get("CER", "")
        if pd.isna(cer_val) or str(cer_val).strip() == "":
            continue
        cims = row["CIMS"]
        for cer_raw in str(cer_val).split(","):
            key = cer_raw.strip().lower()
            if key in mapping and mapping[key] != cims:
                ambiguous.add(key)
            else:
                mapping[key] = cims

    for k in ambiguous:
        mapping.pop(k, None)

    return mapping


def map_fuel_names(df: pd.DataFrame, energy_map: pd.DataFrame) -> pd.DataFrame:
    """Rename CER fuel names to CIMS fuel names using energy_map.

    Special cases resolved by cims_node:
      Biomass → Black Liquor  (Pulp and Paper nodes only)
              → Solid Biomass (all other nodes)
      Coal    → Metallurgical Coal (Iron and Steel nodes only)
              → Thermal Coal       (all other nodes)
      Natural Gas → Natural Gas Feedstock (feedstock rows: cer_enduse == "")
                  → Natural Gas           (all other rows)
      LPG     → Propane (Commercial and Residential nodes only)
              → LPG     (all other nodes)
    """
    lookup = build_fuel_lookup(energy_map)
    df = df.copy()

    df["_fuel_norm"] = df["Fuel"].str.strip().str.lower()
    for old, new in _FUEL_NORMALIZE.items():
        df["_fuel_norm"] = df["_fuel_norm"].where(df["_fuel_norm"] != old, new)

    # Unambiguous renames
    df["Fuel"] = df["_fuel_norm"].map(lookup).fillna(df["Fuel"])

    # Biomass
    mask = df["_fuel_norm"] == "biomass"
    if mask.any():
        is_pp = df["cims_node"].str.startswith(".Pulp and Paper")
        df.loc[mask & is_pp,  "Fuel"] = "Black Liquor"
        df.loc[mask & ~is_pp, "Fuel"] = "Solid Biomass"

    # Coal
    mask = df["_fuel_norm"] == "coal"
    if mask.any():
        is_is = df["cims_node"].str.startswith(".Iron and Steel")
        df.loc[mask & is_is,  "Fuel"] = "Metallurgical Coal"
        df.loc[mask & ~is_is, "Fuel"] = "Thermal Coal"

    # Natural Gas
    mask = df["_fuel_norm"] == "natural gas"
    if mask.any():
        is_feedstock = df["cer_enduse"] == ""
        df.loc[mask & is_feedstock,  "Fuel"] = "Natural Gas Feedstock"
        df.loc[mask & ~is_feedstock, "Fuel"] = "Natural Gas"

    # LPG → Propane for Commercial and Residential nodes only
    mask = df["_fuel_norm"] == "lpg"
    if mask.any():
        is_comm_resd = df["cims_node"].str.startswith((".Commercial", ".Residential"))
        df.loc[mask & is_comm_resd, "Fuel"] = "Propane"

    df.drop(columns="_fuel_norm", inplace=True)
    return df


def load_cer_data() -> pd.DataFrame:
    frames = []

    # Files with an Enduse column
    for fname in ("vDmd-CIMS.csv", "vDmd_OG-CIMS.csv"):
        df = pd.read_csv(
            CER_DIR / fname, sep=";",
            usecols=["Area", "Sector", "Enduse", "Fuel", "Year", "Data"],
        )
        df.rename(columns={"Sector": "cer_sector", "Enduse": "cer_enduse"}, inplace=True)
        df["demand_type"] = "general"
        frames.append(df)

    # Files with a Technology column (treated as enduse)
    for fname, demand_type in (("vTrDmd-CIMS.csv", "transport"),
                               ("vTrFsDmd-CIMS.csv", "transport_feedstock")):
        df = pd.read_csv(
            CER_DIR / fname, sep=";",
            usecols=["Area", "Sector", "Technology", "Fuel", "Year", "Data"],
        )
        df.rename(columns={"Sector": "cer_sector", "Technology": "cer_enduse"}, inplace=True)
        df["demand_type"] = demand_type
        frames.append(df)

    # Feedstock file — no enduse column
    df = pd.read_csv(
        CER_DIR / "vFsDmd-CIMS.csv", sep=";",
        usecols=["Area", "Sector", "Fuel", "Year", "Data"],
    )
    df.rename(columns={"Sector": "cer_sector"}, inplace=True)
    df["cer_enduse"] = ""
    df["demand_type"] = "feedstock"
    frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined["cer_sector"] = combined["cer_sector"].str.strip().str.lower()
    combined["cer_enduse"] = combined["cer_enduse"].fillna("").str.strip().str.lower()
    return combined


def _load_mapping_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mapping = pd.read_csv(MAP_FILE)
    mapping["cer_sector"] = mapping["cer_sector"].str.strip().str.lower()
    mapping["cer_enduse"] = mapping["cer_enduse"].fillna("").str.strip().str.lower()
    energy_map = pd.read_csv(ENERGY_MAP_FILE)
    region_map = pd.read_csv(REGION_MAP_FILE)
    return mapping, energy_map, region_map


def _map_to_cims(cer: pd.DataFrame, mapping: pd.DataFrame, energy_map: pd.DataFrame,
                  region_map: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Join raw CER demand rows (as returned by load_cer_data(), optionally
    pre-filtered by `demand_type`) to CIMS nodes, fuel names and region
    codes. Returns long-format rows with columns cims_node / Fuel / Region /
    Year / Data — one row per (area, sector, enduse, fuel, year) after
    sector/enduse mapping, still needing the region/cims_node/fuel groupby
    aggregation main() and load_feedstock_demand() both apply afterward.
    """
    area_to_cims = dict(zip(region_map["CER"].str.strip(), region_map["CIMS"].str.strip()))

    if verbose:
        print("Joining to CIMS nodes...")
    specific_map = mapping[mapping["cer_enduse"] != ""]
    sector_map   = mapping[mapping["cer_enduse"] == ""][["cer_sector", "cims_node"]]

    # Exact match on sector + enduse
    merged_specific = cer.merge(specific_map, on=["cer_sector", "cer_enduse"], how="inner")

    # Sector-only rows: sum all enduses for that sector, EXCEPT where the same
    # (sector, enduse) is already mapped specifically to THE SAME node. That is
    # the only real double count -- one node receiving the same demand twice,
    # once specifically and once through the sector-wide entry (currently just
    # .Agriculture, which maps both '' and 'miscellaneous' to itself).
    #
    # A specific mapping onto a DIFFERENT node is deliberately kept: those
    # nodes are descendants of the sector node (e.g. .Commercial.HVAC (Cold)
    # under .Commercial), so letting the sector entry keep that demand is what
    # makes the sector node a rollup -- matching the model's own
    # quantity_requested, which aggregates bottom-up over the same subtree.
    # Excluding them on (sector, enduse) alone left sector nodes holding only
    # unclaimed end-uses: AB .Commercial natural gas became 435 k instead of
    # CER's 92.3 M for 2000.
    specific_keys = specific_map[["cer_sector", "cer_enduse", "cims_node"]].drop_duplicates()
    cer_sector_candidates = cer.merge(sector_map, on="cer_sector", how="inner")
    cer_flagged = cer_sector_candidates.merge(
        specific_keys.assign(_same_node=True),
        on=["cer_sector", "cer_enduse", "cims_node"], how="left",
    )
    merged_sector = cer_flagged[cer_flagged["_same_node"].isna()].drop(columns="_same_node")

    merged = pd.concat([merged_specific, merged_sector], ignore_index=True)

    # Report sectors that have no mapping at all (neither specific nor sector-level)
    if verbose:
        mapped_sectors = set(specific_map["cer_sector"]) | set(sector_map["cer_sector"])
        unmatched = (
            cer[["cer_sector", "cer_enduse"]]
            .drop_duplicates()
            .loc[lambda d: ~d["cer_sector"].isin(mapped_sectors)]
            .sort_values(["cer_sector", "cer_enduse"])
        )
        if not unmatched.empty:
            print(f"  Warning: {len(unmatched['cer_sector'].unique())} sectors have no mapping:")
            print(unmatched.to_string(index=False))

    if verbose:
        print("Mapping fuel names to CIMS names...")
    merged = map_fuel_names(merged, energy_map)

    ignore_fuels = {"air thermal", "geothermal", "steam"}
    merged = merged[~merged["Fuel"].str.lower().isin(ignore_fuels)]

    if verbose:
        print("Mapping regions to CIMS names...")
    merged["_area_norm"] = merged["Area"].str.strip().str.lower()
    for cer_raw, cer_std in _AREA_NORMALIZE.items():
        merged["_area_norm"] = merged["_area_norm"].where(
            merged["_area_norm"] != cer_raw, cer_std.lower()
        )
    _area_lower = {k.lower(): v for k, v in area_to_cims.items()}
    merged["Region"] = merged["_area_norm"].map(_area_lower).fillna(merged["Area"])
    merged.drop(columns="_area_norm", inplace=True)

    if verbose:
        unmatched_areas = merged.loc[merged["Region"] == merged["Area"], "Area"].unique()
        if len(unmatched_areas):
            print(f"  Warning: unmapped areas: {sorted(unmatched_areas)}")

    # config/mapping/cer-to-cims.csv maps each Space Heating activity to both a "(Marine)"
    # and a "(Cold)" node with no region qualifier. Marine is BC's coastal
    # climate zone only — drop Marine rows for every other region.
    is_marine = merged["cims_node"].str.contains(r"\(Marine\)", regex=True)
    merged = merged[~is_marine | (merged["Region"] == "BC")]

    return merged


def _aggregate(merged: pd.DataFrame) -> pd.DataFrame:
    """Region/cims_node/Fuel/Year groupby -> the Region/Node/Variable/Unit/Source/Year/Value shape."""
    agg = (
        merged
        .groupby(["Region", "cims_node", "Fuel", "Year"], as_index=False)["Data"]
        .sum()
    )
    agg["Data"] = agg["Data"] * 1000

    result = pd.DataFrame({
        "Region":   agg["Region"],
        "Node":     agg["cims_node"],
        "Variable": agg["Fuel"],
        "Unit":     "GJ",
        "Source":   "CER/RESD",
        "Year":     agg["Year"],
        "Value":    agg["Data"],
    })
    return result.sort_values(["Region", "Node", "Variable", "Year"]).reset_index(drop=True)


def replace_with_resd(df: pd.DataFrame, feedstock: bool = False, energy: bool = True) -> pd.DataFrame:
    """Swap the rows of every energy-source = resd sector for the StatCan ones:
    energy, feedstock, or both (main(), like the CER files, holds both)."""
    from CIMS.data_processing.source.stats_can import resd_sector_demand as _resd
    sectors = _resd.resd_sectors()
    if not sectors:
        return df
    nodes = tuple(node for node, _ in sectors.values())
    drop = df["Node"].str.startswith(nodes)
    parts = ([_resd.load_resd_demand()] if energy else []) + ([_resd.load_resd_feedstock()] if feedstock else [])
    new = pd.concat(parts, ignore_index=True)
    new = new.astype({"Year": df["Year"].dtype}) if len(df) else new
    out = pd.concat([df[~drop], new], ignore_index=True)
    return out.sort_values(["Region", "Node", "Variable", "Year"]).reset_index(drop=True)


def load_feedstock_demand() -> pd.DataFrame:
    """
    Region/Node/Variable/Unit/Source/Year/Value for feedstock-only CER
    demand (vFsDmd-CIMS.csv), mapped through the same node/fuel/region
    logic as main(). Returns an in-memory frame — writes nothing to disk.
    """
    cer = load_cer_data()
    cer = cer[cer["demand_type"] == "feedstock"]
    mapping, energy_map, region_map = _load_mapping_tables()
    merged = _map_to_cims(cer, mapping, energy_map, region_map, verbose=False)
    return replace_with_resd(_aggregate(merged), feedstock=True, energy=False)


def main() -> pd.DataFrame:
    print("Loading CER demand data...")
    cer = load_cer_data()
    print(f"  {len(cer):,} rows across all CER files")

    print("Loading mappings...")
    mapping, energy_map, region_map = _load_mapping_tables()

    merged = _map_to_cims(cer, mapping, energy_map, region_map, verbose=True)

    print("Aggregating by region, cims_node, fuel, year...")
    result = _aggregate(merged)

    # Pulp and Paper / Light Industrial biomass: StatCan 25-10-0031 in place of
    # CER 'Biomass' (see biomass_demand.py for the method and node placement).
    print("Replacing CER biomass with StatCan biomass (biomass_demand)...")
    result = replace_cer_biomass(result)

    # Petroleum Refining fuels: StatCan RESD refinery fuel (own + purchased,
    # AB upgraders removed) in place of CER (see refinery_fuel.py).
    print("Replacing CER refining fuels with StatCan refinery fuel (refinery_fuel)...")
    result = replace_cer_refinery_fuel(result)

    # Sectors on energy-source = resd: StatCan RESD in place of every CER row.
    print("Replacing CER rows for energy-source = resd sectors (resd_sector_demand)...")
    result = replace_with_resd(result, feedstock=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig", na_rep="")

    print(f"\nDone.")
    print(f"  Rows written:  {len(result):,}")
    print(f"  Regions:       {result['Region'].nunique()}")
    print(f"  Nodes:         {result['Node'].nunique()}")
    print(f"  Variables:     {result['Variable'].nunique()}")
    print(f"  Years:         {result['Year'].min()} – {result['Year'].max()}")
    print(f"  Output:        {OUTPUT_FILE}")

    return result


if __name__ == "__main__":
    main()
