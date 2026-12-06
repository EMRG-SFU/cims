
# Columns needed in output file:
# Branch, Type, Region, Sector, Service, Technology, Parameter, Context, Sub_Context, Target, Source, Unit, Year, Value

import os
import re

import pandas as pd

from CIMS.calibration.Calibration.SubGraphs.graphFunctions import getDescendants
from CIMS.calibration.Calibration.Data.node_info import list_years, list_techs

COLUMNS = ["Branch", "Type", "Region", "Sector", "Service", "Technology", "Parameter",
           "Context", "Sub_Context", "Target", "Source", "Unit", "Year", "Value"]


def extractRegion(node):
    pattern = r"^CIMS\.CAN\.([A-Za-z]{2})(\.|$)"
    try:
        res = re.match(pattern, node)
        return res.groups()[0]
    except AttributeError as ee:
        return ""

def extractSector(node):
    """
    Fuel Blends nodes are shared infrastructure consumed by multiple downstream
    sectors, not owned by one, so the base fixed data (e.g. fic_*.csv) always
    leaves Sector blank for them -- letting the value pass the sector_list
    filter in ModelReader.get_model_description() regardless of which sector(s)
    a scenario run is scoped to. Populating a real sector name here would get
    calibrated values for these nodes silently dropped by that filter whenever
    the active sector_list doesn't happen to include "Fuel Blends".
    """
    pattern = r'^CIMS\.CAN\.([A-Za-z]{2})\.(.*?)(\.|$)'
    try:
        res = re.match(pattern, node)
        sector = res.groups()[1]
        return "" if sector in ("Fuel Blends", "fuel-blend") else sector  # regional blend nodes (IA26) keep a blank Sector too
    except AttributeError as ee:
        return ""

def extractService(node):
    pattern = r'^CIMS\.CAN\.([A-Za-z]{2})\.(.*?)\.(.*?\.)*(.*?)$'
    try:
        res = re.match(pattern, node)
        return res.groups()[3]
    except AttributeError as ee:
        return ''


def _fic_unit(model):
    """FICs are fitted in the model's target currency; label them so CIMS can convert them."""
    year = getattr(model, "target_dollar_year", None)
    currency = getattr(model, "target_currency", None)
    return f"{year}_{currency}" if year and currency else ""


def get_fic_file_rows(model, nodeName, source="calibration_fic_export"):
    all_years = list_years(model.graph, nodeName)
    unit = _fic_unit(model)
    all_techs = list_techs(model.graph, nodeName)

    rows = []
    for tt in all_techs:
        for yy in all_years:
            out_value = model.get_param('fic', nodeName, year=yy, tech=tt)

            rows.append({
                "Branch": nodeName,
                "Type": "",
                "Region": extractRegion(nodeName),
                "Sector": extractSector(nodeName),
                "Service": extractService(nodeName),
                "Technology": tt,
                "Parameter": 'fic',
                "Context": "",
                "Sub_Context": "",
                "Target": "",
                "Source": source,
                "Unit": unit,
                "Year": yy,
                "Value": out_value,
            })

    return rows


def write_rows_by_region(rows, outputDir, name, nodes_written):
    """
    Write `rows` to `<outputDir>/<name>/<name>_<region>.csv`, one file per region,
    matching the layout `update_files` expects for calibration input files.

    Rows for `nodes_written` replace any existing rows for those same nodes in
    each region file, so re-running calibration on a node updates it in place
    rather than duplicating rows; rows for other nodes already in the file are
    preserved.
    """
    new_df = pd.DataFrame(rows, columns=COLUMNS)

    for region, region_df in new_df.groupby("Region"):
        region_dir = os.path.join(outputDir, name)
        os.makedirs(region_dir, exist_ok=True)
        region_file = os.path.join(region_dir, f"{name}_{region.lower()}.csv")

        if os.path.exists(region_file):
            # Read as text so other nodes' rows are written back exactly as they were:
            # a blank Year anywhere (a row that applies to every year) would otherwise
            # make pandas read Year as float and write 2000 back as "2000.0", which
            # the model doesn't read as a year, silently dropping those rows.
            existing_df = pd.read_csv(region_file, dtype=str, keep_default_na=False)
            existing_df = existing_df[~existing_df["Branch"].isin(nodes_written)]
            combined_df = pd.concat([existing_df, region_df], ignore_index=True)
        else:
            combined_df = region_df

        combined_df.to_csv(region_file, index=False)


def write_fics(model, nodeName, outputDir, name='fitted_fics', include_subtree=False, source="calibration_fic_export"):

    if include_subtree:
        nodes_to_process = sorted( [nodeName] + list(getDescendants(model, nodeName)) )
    else:
        nodes_to_process = [nodeName]

    rows = []
    for node in nodes_to_process:
        rows.extend(get_fic_file_rows(model, node, source=source))

    write_rows_by_region(rows, outputDir, name, nodes_to_process)
