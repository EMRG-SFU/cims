
# Columns needed in output file:
# Branch, Type, Region, Sector, Service, Technology, Parameter, Context, Sub_Context, Target, Source, Unit, Year, Value

from CIMS.calibration.Calibration.SubGraphs.graphFunctions import getDescendants
from CIMS.calibration.Calibration.Data.node_info import list_years, list_techs
from CIMS.calibration.Calibration.Utility.write_fics import extractRegion, extractSector, extractService, write_rows_by_region


def get_lifetime_file_rows(model, nodeName, source="calibration_lifetime_export"):
    all_years = list_years(model.graph, nodeName)
    all_techs = list_techs(model.graph, nodeName)

    rows = []
    for tt in all_techs:
        # lifetime is a single value per technology, applied to every year
        # identically, so only one row is written, with the Year left blank.
        out_value = model.get_param('lifetime', nodeName, year=all_years[0], tech=tt)

        rows.append({
            "Branch": nodeName,
            "Type": "",
            "Region": extractRegion(nodeName),
            "Sector": extractSector(nodeName),
            "Service": extractService(nodeName),
            "Technology": tt,
            "Parameter": 'lifetime',
            "Context": "",
            "Sub_Context": "",
            "Target": "",
            "Source": source,
            "Unit": "",
            "Year": "",
            "Value": out_value,
        })

    return rows


def is_shell_node(nodeName):
    """Residential shell nodes, whose lifetimes come from the model inputs
    (residential_model_inputs: CEUD-fitted, the same on each Vintage technology
    and on every technology at its "<bin> Bldg Code" node). A fitted lifetime
    written for one of them would override that and break the match: a Bldg
    Code node whose stock retires before its Vintage floor space has no
    technology to replace it, and that floor space gets no heat."""
    return nodeName.endswith('.Vintage') or nodeName.endswith(' Bldg Code')


def write_lifetimes(model, nodeName, outputDir, name='fitted_lifetimes', include_subtree=False, source="calibration_lifetime_export"):

    if include_subtree:
        nodes_to_process = sorted( [nodeName] + list(getDescendants(model, nodeName)) )
    else:
        nodes_to_process = [nodeName]

    skipped = [n for n in nodes_to_process if is_shell_node(n)]
    if skipped:
        print(f"write_lifetimes: not writing lifetimes for {len(skipped)} shell node(s) "
              f"(lifetimes come from the model inputs), e.g. {skipped[0]}")
        nodes_to_process = [n for n in nodes_to_process if not is_shell_node(n)]
    if not nodes_to_process:
        return

    rows = []
    for node in nodes_to_process:
        rows.extend(get_lifetime_file_rows(model, node, source=source))

    write_rows_by_region(rows, outputDir, name, nodes_to_process)
