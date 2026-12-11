"""
Module containing the classes and functions related to emissions and emissions costs.
"""
from __future__ import annotations  # For Type Hinting
from typing import List
import copy

from .utils.graph.query import get_services_requested

from .utils.parameter import construction, list as PARAM
from .utils.general_utils import prev_stock_existed, reentry_shares
from . import tax_foresight
from .vintage_weighting import calculate_vintage_weighted_parameter

from typing import Dict, Union
Number = Union[int, float]


# ------------------------------------------------------------------------------------
# Fast copies of the nested emissions dictionaries
#
# The emissions structures in this module are dicts nested two or three levels deep whose
# leaves are always value dicts built by construction.create_value_dict() -- i.e. flat
# dicts of scalars (context, sub_context, target, unit, year_value, param_source).
#
#   3 levels:  {source_branch: {ghg: {emission_type: value_dict}}}   -> _copy_3level
#   2 levels:  {ghg: {emission_type: value_dict}}                    -> _copy_2level
#
# WHY NOT copy.deepcopy: profiling the Reference scenario (2026-09-10) attributed 31% of
# total runtime to copy.deepcopy, 133M calls of it, almost all from copying these two
# shapes. deepcopy has to assume arbitrary object graphs, so every node costs a memo-table
# lookup, an id() call and _keep_alive bookkeeping to handle cycles and shared references.
# None of that is needed here. Rebuilding the levels explicitly and shallow-copying the
# leaves with dict() measured 13-16x faster on representative payloads, and produced values
# identical to deepcopy across all 58,283 stored model values (max deviation 5e-16, the same
# order as the model's own run-to-run float noise).
#
# KEEP IN MIND: this is only equivalent because the leaves hold nothing mutable. dict(vd) is
# a shallow copy -- if a value dict ever gains a list, set or nested dict as one of its
# values, that object would be SHARED between the copy and the original (deepcopy would have
# duplicated it), and mutating one would silently corrupt the other. create_value_dict() is
# the single constructor for these leaves and only ever stores scalars, so the invariant
# holds today; if that changes, these helpers must change with it.
# ------------------------------------------------------------------------------------


def _copy_3level(d):
    """Copy a {source_branch: {ghg: {emission_type: value_dict}}} structure.

    Drop-in replacement for copy.deepcopy on this shape -- see the note above for why it is
    faster and what it assumes about the leaves.

    Parameters
    ----------
    d : dict
        sb / sbd -- source_branch (the supply node emissions are attributed to) and its dict
        g  / gd  -- ghg (CO2, CH4, ...) and its dict
        et / vd  -- emission_type (Combustion, Process, Fugitive, ...) and its value dict

    Returns
    -------
    dict : a new structure sharing no dict with `d`
    """
    return {sb: {g: {et: dict(vd) for et, vd in gd.items()} for g, gd in sbd.items()}
            for sb, sbd in d.items()}


def _copy_2level(d):
    """Copy a {ghg: {emission_type: value_dict}} structure.

    The two-level version of _copy_3level (no source_branch level); same rationale and same
    caveat. Used for tax_rates / removal_rates, which are keyed by GHG and emission type only.

    Parameters
    ----------
    d : dict
        g  / gd  -- ghg (CO2, CH4, ...) and its dict
        et / vd  -- emission_type (Combustion, Process, Fugitive, ...) and its value dict

    Returns
    -------
    dict : a new structure sharing no dict with `d`
    """
    return {g: {et: dict(vd) for et, vd in gd.items()} for g, gd in d.items()}


class EmissionsCost:
    """
    Class for storing the emission cost of a node.
    """

    def __init__(self, emissions_cost=None, num_units=1):
        """
        Initializes an EmissionsCost object.

        Parameters
        ----------
        emissions_cost : dict
            The dictionary containing the detailed emissions cost by supply node, GHG, and
            emission_type.

        num_units : float, Optional
            The number of units the EmissionsCost is spread over. If num_units is 1, EmissionsCost
            is effectively a rate ($/unit).
        """
        self.emissions_cost = emissions_cost if emissions_cost is not None else {}
        self.num_units = num_units

    def __add__(self, other: EmissionsCost) -> EmissionsCost:
        """
        Adds two EmissionsCost objects together by combining their emissions_cost (dictionaries)
        attributes through addition. Any source/GHG/emission type combination that exists in only
        one of the EmissionsCost objects will be contained in the final result.

        Parameters
        ----------
        other : EmissionsCost

        Returns
        -------
        EmissionsCost
        """
        # Start by recording all the emissions from self in the result. This must be a copy,
        # not a reference: the loop below mutates the leaves in place with `+=`, so sharing
        # them would corrupt `self`. See the module-level note on _copy_3level for why it is used
        # here in place of copy.deepcopy.
        result = EmissionsCost(_copy_3level(self.emissions_cost), num_units=self.num_units)

        # Then, go through each of the emissions in other and add those to the result
        for source_branch in other.emissions_cost:
            if source_branch not in result.emissions_cost:
                result.emissions_cost[source_branch] = {}
            for ghg in other.emissions_cost[source_branch]:
                if ghg not in result.emissions_cost[source_branch]:
                    result.emissions_cost[source_branch][ghg] = {}
                for emission_type in other.emissions_cost[source_branch][ghg]:
                    if emission_type not in result.emissions_cost[source_branch][ghg]:
                        result.emissions_cost[source_branch][ghg][
                            emission_type] = construction.create_value_dict(0)
                    emission_amount = other.emissions_cost[source_branch][ghg][emission_type][
                        PARAM.year_value]
                    result.emissions_cost[source_branch][ghg][emission_type][
                        PARAM.year_value] += emission_amount
        return result

    def __mul__(self, other: int | float) -> EmissionsCost:
        """
        Multiplies each value in the emissions_cost attribute (which is a nested dictionary) by
        other.

        Parameters
        ----------
        other : float

        Returns
        -------
        EmissionsCost
        """
        if not isinstance(other, (int, float)):
            raise TypeError(f"EmissionsCost can only be multiplied by an int or float, not {type(other).__name__}.")

        result = EmissionsCost()

        for source_branch in self.emissions_cost:
            if source_branch not in result.emissions_cost:
                result.emissions_cost[source_branch] = {}
            for ghg in self.emissions_cost[source_branch]:
                if ghg not in result.emissions_cost[source_branch]:
                    result.emissions_cost[source_branch][ghg] = {}
                for emission_type in self.emissions_cost[source_branch][ghg]:
                    prev_val = self.emissions_cost[source_branch][ghg][emission_type][
                        PARAM.year_value]
                    result.emissions_cost[source_branch][ghg][emission_type] = \
                        construction.create_value_dict(prev_val * other)

        return result

    def __truediv__(self, other: int | float) -> EmissionsCost:
        """
        Divides each value in the emissions_cost attribute (a nested dictionary) by `other`.

        Parameters
        ----------
        other : int or float
            The divisor

        Returns
        -------
        EmissionsCost
            A new EmissionsCost object with each emission value divided by `other`
        """
        if not isinstance(other, (int, float)):
            raise TypeError(f"EmissionsCost can only be divided by an int or float, not {type(other).__name__}.")

        if other == 0:
            raise ZeroDivisionError("Cannot divide EmissionsCost by zero.")

        result = EmissionsCost()

        for source_branch in self.emissions_cost:
            if source_branch not in result.emissions_cost:
                result.emissions_cost[source_branch] = {}
            for ghg in self.emissions_cost[source_branch]:
                if ghg not in result.emissions_cost[source_branch]:
                    result.emissions_cost[source_branch][ghg] = {}
                for emission_type in self.emissions_cost[source_branch][ghg]:
                    prev_val = self.emissions_cost[source_branch][ghg][emission_type][
                        PARAM.year_value]
                    result.emissions_cost[source_branch][ghg][emission_type] = \
                        construction.create_value_dict(prev_val / other)
        if other > 1:
            jillian = 1
        return result

        

    def summarize(self) -> dict:
        """
        Aggregate the `EmissionsCost.emissions_cost` dictionary for each GHG and emission type
        combination.

        Returns
        -------

        dict :
            Returns a nested dictionary. The first level keys are GHGs (e.g. CO2). The second level
            keys are emission types (e.g. Combustion). The second level values are floats
            representing the aggregate cost for the GHG/emission type combinations across all source
            supply_nodes.
        """
        summary_rates = {}
        for source_branch in self.emissions_cost:
            for ghg in self.emissions_cost[source_branch]:
                if ghg not in summary_rates:
                    summary_rates[ghg] = {}
                for emission_type in self.emissions_cost[source_branch][ghg]:
                    if emission_type not in summary_rates[ghg]:
                        summary_rates[ghg][emission_type] = 0
                    summary_rates[ghg][emission_type] += \
                        self.emissions_cost[source_branch][ghg][emission_type][PARAM.year_value]

        return summary_rates

    def total_emissions_cost(self) -> float:
        """
        Find the total emissions cost across all supply_nodes, GHGs, and emission types.

        Returns
        -------
        float :
            The sum of emissions costs across all supply_nodes, GHGs, and emission types in the
            `EmissionCost.emission_cost` dictionary.
        """
        total = 0

        for source_branch in self.emissions_cost:
            for ghg in self.emissions_cost[source_branch]:
                for emission_type in self.emissions_cost[source_branch][ghg]:
                    total += self.emissions_cost[source_branch][ghg][emission_type][PARAM.year_value]

        return total


class Emissions:
    """Store emissions by source branch, GHG, and emission type."""

    def __init__(self, emissions_dict: Dict[str, Dict[str, Dict[str, Number]]] | None = None) -> None: 
        """Initialize with an optional nested emissions dict (source -> ghg -> type -> value_dict)."""
        self.emissions: Dict[str, Dict[str, Dict[str, Dict[str, Number]]]] = emissions_dict or {}

    def __add__(self, other: "Emissions") -> "Emissions":
        """Return a new Emissions equal to the elementwise sum of two Emissions objects."""
        result = Emissions()

        # Start by recording all the emissions from self in our result
        for source_branch in self.emissions:
            if source_branch not in result.emissions:
                result.emissions[source_branch] = {}
            for ghg in self.emissions[source_branch]:
                if ghg not in result.emissions[source_branch]:
                    result.emissions[source_branch][ghg] = {}
                for emission_type in self.emissions[source_branch][ghg]:
                    emission_amount = self.emissions[source_branch][ghg][emission_type][
                        PARAM.year_value]
                    result.emissions[source_branch][ghg][emission_type] = construction.create_value_dict(
                        emission_amount)

        # Then, go through each of the emissions in other and add those to the result
        for source_branch in other.emissions:
            if source_branch not in result.emissions:
                result.emissions[source_branch] = {}
            for ghg in other.emissions[source_branch]:
                if ghg not in result.emissions[source_branch]:
                    result.emissions[source_branch][ghg] = {}
                for emission_type in other.emissions[source_branch][ghg]:
                    if emission_type not in result.emissions[source_branch][ghg]:
                        result.emissions[source_branch][ghg][
                            emission_type] = construction.create_value_dict(0)
                    emission_amount = other.emissions[source_branch][ghg][emission_type][
                        PARAM.year_value]
                    result.emissions[source_branch][ghg][emission_type][
                        PARAM.year_value] += emission_amount

        return result

    def __mul__(self, other: Number) -> "Emissions":
        """Return a new Emissions scaled by a numeric factor."""
        if not isinstance(other, (int, float)):
            raise TypeError(f"Emissions can only be multiplied by an int or float, not {type(other).__name__}.")

        result = Emissions()

        # Start by recording all the emissions from self in our result
        for source_branch in self.emissions:
            if source_branch not in result.emissions:
                result.emissions[source_branch] = {}
            for ghg in self.emissions[source_branch]:
                if ghg not in result.emissions[source_branch]:
                    result.emissions[source_branch][ghg] = {}
                for emission_type in self.emissions[source_branch][ghg]:
                    emission_amount = self.emissions[source_branch][ghg][emission_type][
                                          PARAM.year_value] * other
                    result.emissions[source_branch][ghg][emission_type] = construction.create_value_dict(
                        emission_amount)

        return result

    def __truediv__(self, other: Number) -> "Emissions":
        """Return a new Emissions divided by a numeric factor (raises on zero)."""
        if not isinstance(other, (int, float)):
            raise TypeError(f"Emissions can only be divided by an int or float, not {type(other).__name__}.")

        if other == 0:
            raise ZeroDivisionError("Cannot divide Emissions by zero.")

        result = Emissions()

        # Start by recording all the emissions from self in our result
        for source_branch in self.emissions:
            if source_branch not in result.emissions:
                result.emissions[source_branch] = {}
            for ghg in self.emissions[source_branch]:
                if ghg not in result.emissions[source_branch]:
                    result.emissions[source_branch][ghg] = {}
                for emission_type in self.emissions[source_branch][ghg]:
                    emission_amount = self.emissions[source_branch][ghg][emission_type][PARAM.year_value] / other
                    result.emissions[source_branch][ghg][emission_type] = construction.create_value_dict(emission_amount)

        return result

    def sum_emissions_by_energy_ghg_type(self) -> Dict[str, Dict[str, Dict[str, Number]]]:
        """Return totals grouped by energy → GHG → emission type."""
        totals: Dict[str, Dict[str, Dict[str, Number]]] = {}

        for energy, ghgs in self.emissions.items():
            totals.setdefault(energy, {})
            for ghg, types in ghgs.items():
                totals[energy].setdefault(ghg, {})
                for em_type, val_dict in types.items():
                    totals[energy][ghg].setdefault(em_type, 0)
                    totals[energy][ghg][em_type] += val_dict[PARAM.year_value]

        return totals
    
    def sum_emissions_by_ghg_type(self) -> Dict[str, Dict[str, Number]]:
        """Return totals grouped by GHG → emission type across all energies."""
        totals: Dict[str, Dict[str, Number]] = {}

        for ghg in self.emissions.values():
            for ghg, types in ghg.items():
                for em_type, val_dict in types.items():
                    totals.setdefault(ghg, {}).setdefault(em_type, 0)
                    totals[ghg][em_type] += val_dict[PARAM.year_value]

        return totals
    
    def sum_emissions_by_energy(self) -> Dict[str, Number]:
        """Return totals grouped by energy across all GHGs and emission types."""
        totals: Dict[str, Number] = {}
        for energy, ghgs in self.emissions.items():
            totals.setdefault(energy, 0)
            for types in ghgs.values():
                for val_dict in types.values():
                    totals[energy] += val_dict[PARAM.year_value]

        return totals
    
    def sum_emissions_by_ghg(self) -> Dict[str, Number]:
        """Return totals grouped by GHG across all energies and emission types."""
        totals: Dict[str, Number] = {}

        for ghgs in self.emissions.values():
            for ghg, types in ghgs.items():
                totals.setdefault(ghg, 0)
                for val_dict in types.values():
                    totals[ghg] += val_dict[PARAM.year_value]

        return totals
    
    def sum_emissions_by_type(self) -> Dict[str, Number]:
        """Return totals grouped by emission type across all energies and GHGs."""
        totals: Dict[str, Number] = {}
        
        for ghgs in self.emissions.values():
            for types in ghgs.values():
                for em_type, val_dict in types.items():
                    totals.setdefault(em_type, 0)
                    totals[em_type] += val_dict[PARAM.year_value]

        return totals
    
    def sum_emissions_by_total(self) -> Number:
        """Return the total emissions across all energies, GHGs, and emission types."""
        total: Number = 0
        
        for ghgs in self.emissions.values():
            for types in ghgs.values():
                for val_dict in types.values():
                    total += val_dict[PARAM.year_value]

        return total

def sum_emissions_by_service(model: "CIMS.Model", emissions_param: str, node: str, year: str, child: str) -> "Emissions":
    """
    Allocate a child's emissions to a parent node based on the proportion of the child's
    provided quantity consumed by that node.

    Args:
        model: The CIMS model instance.
        emissions_param: Emissions parameter name to retrieve from the child.
        node: Parent node requesting service.
        year: Simulation year.
        child: Child node providing the service.

    Returns:
        An Emissions object scaled to the share of the child's output consumed by the parent.
    """
    child_emissions = model.get_param(param=emissions_param, node=child, year=year)
    provided_child = model.get_param(param="quantity_provided", node=child, year=year)
    child_total_provided = provided_child.sum_provided_by_total()
    child_provided_to_parent = provided_child.sum_provided_to_node(node)
    
    if child_total_provided == 0:
        return Emissions()  # nothing to allocate

    return child_emissions * (child_provided_to_parent / child_total_provided)


def calc_emissions_rate_cumul_cost(model: 'CIMS.Model', node: str, year: str,
                                   tech: str = None) -> None:
    """
    Calculates the per unit emissions cost for a node or tech. This includes the
    emissions costs from child techs/services that are embedded within the LCCs
    of those techs/services and are excluded from direct rates.

    There is slightly different logic, depending on the kind of node we are at.
    There are three possible locations:
        (1) At a technology -- Emission Cost @ Tech + Emissions Cost from any
            non-supply children
        (2) At a node with techs -- Weighted emissions cost from techs
        (3) At a node without techs -- Emissions Cost from non-supply children

    Finally, if we are at a node or a tech that previously had stock but no
    longer has stock, the cumulative emissions cost rate at the node will be 0.

    Parameters
    ----------
    model : CIMS.Model
        The model containing the node and information of interest
    node : str
        The node whose cumulative emissions cost rate is being calculated
    year : str
        The year to calculate a cumulative emissions cost rate for
    tech : str, optional
        An optional parameter that specifies the technology whose cumulative
        emissions rate is being calculated. If this parameter is not specified,
        but a node has technologies than the cumulative emissions rate is an
        aggregation across the techs.

    Returns
    -------
    None :
        Nothing is returned. Instead, the node's emissions_rate_cumul_cost
        calculated and saved in the model.
    """
    pq, src = model.get_param(PARAM.provided_quantities, node, year, tech=tech, return_source=True)
    if tech is not None:
        # (1) At a technology -- Emission Cost @ Tech + Emissions Cost from any non-supply children
        agg_emissions_cost = EmissionsCost()

        # Emission Cost @ Tech
        if PARAM.emissions_rate_direct_cost in model.graph.nodes[node][year][PARAM.technologies][tech]:
            tech_emissions_cost = model.get_param(PARAM.emissions_rate_direct_cost,
                                                  node, year, tech=tech)
            agg_emissions_cost = agg_emissions_cost + tech_emissions_cost

        # Emissions Cost from any non-supply children
        services_requested = get_services_requested(model, node, year, tech=tech)
        agg_emissions_cost += _find_indirect_emissions_cost(model, year, services_requested)

    elif model.get_param(PARAM.competition_type, node) == PARAM.competition_compete:
        # (2) At a node with techs -- Weighted emissions cost from techs. A node that supplied
        # something before but supplies nothing now carries the emissions cost new supply would
        # bear (techs weighted by new market shares), not 0 (GL Issue #110; MMCF TF2).
        agg_emissions_cost = EmissionsCost()
        techs = list(model.graph.nodes[node][year][PARAM.technologies])
        weights = {}
        if (pq is not None) and (src == 'calculation') and (pq.sum_provided_by_total() <= 0) and prev_stock_existed(model, node, year):
            weights = reentry_shares(model, node, year, techs)
        if not weights:
            weights = {t: model.get_param(PARAM.market_share_total, node, year, tech=t) for t in techs}
        # Weighted emissions cost from techs
        for technology, share in weights.items():
            tech_emissions_cost = model.get_param(PARAM.emissions_rate_cumul_cost, node, year,
                                                  tech=technology, dict_expected=True)
            agg_emissions_cost = agg_emissions_cost + (tech_emissions_cost * share)

    else:
        # (3) At a node without techs -- Emissions Cost from Non-Supply children
        agg_emissions_cost = EmissionsCost()
        services_requested = get_services_requested(model, node, year)

        # Emissions Cost from Non-Supply children
        agg_emissions_cost += _find_indirect_emissions_cost(model, year, services_requested)

    # Save the Aggregate Emission Cost Rates
    new_val_dict = construction.create_value_dict(year_val=agg_emissions_cost, param_source='calculation')

    if tech:
        model.set_param_internal(new_val_dict, PARAM.emissions_rate_cumul_cost, node, year, tech)
    else:
        model.graph.nodes[node][year][PARAM.emissions_rate_cumul_cost] = new_val_dict


def _find_indirect_emissions_cost(model: "CIMS.Model", year: str,
                                  services_requested: List[dict]) -> EmissionsCost:
    """
    Go through each of the requested services and find the emissions cost that can be attributed to
    the requesting node. These are called the indirect emissions costs.

    Parameters
    ----------
    model : CIMS.Model
        The model containing the relevant data.
    year : str
        The year of interest.
    services_requested : dict
        A dictionary containing requested services (service & request ratio).

    Returns
    -------
    EmissionsCost :
        The sum of indirect EmissionsCost objects across all requested services.
    """
    indirect_emissions_cost = EmissionsCost()
    for child, req_data in services_requested.items():
        if child not in model.supply_nodes:
            req_ratio = req_data[PARAM.year_value] or model.get_parameter_default(PARAM.service_request)
            child_emissions_cost = model.get_param(PARAM.emissions_rate_cumul_cost, child, year,
                                                   dict_expected=True)

            indirect_emissions_cost += child_emissions_cost * req_ratio

    return indirect_emissions_cost


def _find_indirect_emissions(model: 'CIMS.Model', year: str, services_requested: List[dict],
                             emissions_param: str) -> Emissions:
    """
    Go through each of the requested services and find the emissions that can be attributed to
    the requesting node. These are called the indirect emissions.

    Parameters
    ----------
    model : CIMS.Model
        The model containing the relevant data.
    year : str
        The year of interest.
    services_requested : dict
        A dictionary containing requested services (service & request ratio).

    Returns
    -------
    Emissions :
        The sum of indirect Emission objects across all requested services.

    """
    indirect_emissions = Emissions()
    for child, req_data in services_requested.items():
        if child not in model.supply_nodes:
            req_ratio = req_data[PARAM.year_value]
            child_emissions = model.get_param(emissions_param, child, year,
                                              dict_expected=True)
            if child_emissions is not None:
                indirect_emissions += child_emissions * req_ratio

    return indirect_emissions


def calc_competition_emissions_cost(model: 'CIMS.Model', node: str, year: str, tech: str,
                                 allow_foresight=False) -> float:
    """
    Calculates the emission cost at a node.

    Total, gross, avoided, negative, and net emissions are all calculated and combined to find
    the final emission cost. This total emissions cost is returned by the function and stored
    in the model.
    Net, avoided, negative, and biomass emission rates are also stored in the model.

    To see how the calculation works, see the `Emissions_tax_example.xlsx` file:
    https://gitlab.rcg.sfu.ca/mlachain/CIMS_prototype/-/issues/22#note_6489

    Parameters
    ----------
    model : The model containing all values needed for calculating emissions cost.
    node : The node to calculate emissions cost for.
    year : The year to calculate emissions cost for.
    tech : The technology to calculate emissions cost for.
    allow_foresight : Whether or not to allow non-myopic carbon cost foresight methods.

    Returns
    -------
    float : the total emission cost. Has the side effect of updating the Emissions Cost,
            emissions_rate_direct_net, emissions_rate_direct_avoided, emissions_rate_direct_negative, and emissions_rate_direct_bio in the model.
    """

    supply_nodes = model.supply_nodes

    tax_rates = _find_tax_rates(model, node, year)
    removal_rates = {ghg: {em_type: construction.create_value_dict(0) for em_type in model.emission_types}
                     for ghg in model.GHGs}

    # GROSS EMISSIONS tech level
    gross_emissions = {}
    gross_bio_emissions = {}
    total = 0
    if PARAM.emissions in model.graph.nodes[node][year][PARAM.technologies][tech]:
        gross_emissions[tech] = {}
        emission_data = model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.emissions]
        for ghg in emission_data:
            for emission_type in emission_data[ghg]:
                if ghg not in gross_emissions[tech]:
                    gross_emissions[tech][ghg] = {}
                gross_emission_val = emission_data[ghg][emission_type][PARAM.year_value] or model.get_parameter_default(PARAM.emissions)
                gross_emissions[tech][ghg][emission_type] = construction.create_value_dict(gross_emission_val)

    # EMISSIONS REMOVAL @ the tech
    if PARAM.emissions_removal in model.graph.nodes[node][year][PARAM.technologies][tech]:
        removal_dict = model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.emissions_removal]
        for ghg in removal_dict:
            for emission_type in removal_dict[ghg]:
                if ghg not in removal_rates:
                    removal_rates[ghg] = {}
                rr_val = removal_dict[ghg][emission_type][PARAM.year_value] or model.get_parameter_default(PARAM.emissions_removal)
                removal_rates[ghg][emission_type] = construction.create_value_dict(rr_val)

    # Check all services requested for
    if PARAM.service_request in model.graph.nodes[node][year][PARAM.technologies][tech]:
        data = model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.service_request]

        # Child level
        for child_node, child_info in data.items():
            req_val = child_info[PARAM.year_value] or model.get_parameter_default(PARAM.service_request)

            # GROSS EMISSIONS
            if PARAM.emissions in model.graph.nodes[child_node][year] and \
                    child_node in supply_nodes and req_val > 0:
                gross_emissions[child_node] = {}
                emission_data = model.graph.nodes[child_node][year][PARAM.emissions]

                for ghg in emission_data:
                    for emission_type in emission_data[ghg]:
                        if ghg not in gross_emissions[child_node]:
                            gross_emissions[child_node][ghg] = {}
                        gross_emissions[child_node][ghg][emission_type] = construction.create_value_dict(
                            emission_data[ghg][emission_type][PARAM.year_value] * req_val)

            # GROSS BIOMASS EMISSIONS
            if PARAM.emissions_biomass in model.graph.nodes[child_node][year] and \
                    child_node in supply_nodes and req_val > 0:
                gross_bio_emissions[child_node] = {}
                bio_emission_data = model.graph.nodes[child_node][year][PARAM.emissions_biomass]

                for ghg in bio_emission_data:
                    for emission_type in bio_emission_data[ghg]:
                        if ghg not in gross_bio_emissions[child_node]:
                            gross_bio_emissions[child_node][ghg] = {}
                        gross_bio_emissions[child_node][ghg][emission_type] = \
                            construction.create_value_dict(
                                bio_emission_data[ghg][emission_type][PARAM.year_value] * req_val)

            # EMISSIONS REMOVAL child level
            if PARAM.technologies in model.graph.nodes[child_node][year]:
                child_techs = model.graph.nodes[child_node][year][PARAM.technologies]
                for _, tech_data in child_techs.items():
                    if PARAM.emissions_removal in tech_data:
                        removal_dict = tech_data[PARAM.emissions_removal]
                        for ghg in removal_dict:
                            for emission_type in removal_dict[ghg]:
                                removal_rates[ghg][emission_type] = \
                                    construction.create_value_dict(
                                        removal_dict[ghg][emission_type][PARAM.year_value])

    # AVOIDED EMISSIONS
    avoided_emissions = _copy_3level(gross_emissions)
    for node_name in avoided_emissions:
        for ghg in avoided_emissions[node_name]:
            for emission_type in avoided_emissions[node_name][ghg]:
                em_removed = removal_rates[ghg][emission_type]
                avoided_emissions[node_name][ghg][emission_type][PARAM.year_value] *= em_removed[
                    PARAM.year_value]

    # NEGATIVE EMISSIONS
    negative_emissions = _copy_3level(gross_emissions)
    for node_name in negative_emissions:
        for ghg in negative_emissions[node_name]:
            for emission_type in negative_emissions[node_name][ghg]:
                try:
                    em_removed = removal_rates[ghg][emission_type]
                    negative_emissions[node_name][ghg][emission_type][PARAM.year_value] = \
                        gross_bio_emissions[node_name][ghg][emission_type][PARAM.year_value] * \
                        em_removed[PARAM.year_value]
                except KeyError:
                    negative_emissions[node_name][ghg][emission_type][PARAM.year_value] = 0

    # NET EMISSIONS
    net_emissions = _copy_3level(gross_emissions)
    for node_name in net_emissions:
        for ghg in net_emissions[node_name]:
            for emission_type in net_emissions[node_name][ghg]:
                net_emissions[node_name][ghg][emission_type][PARAM.year_value] -= \
                    avoided_emissions[node_name][ghg][emission_type][PARAM.year_value] + \
                    negative_emissions[node_name][ghg][emission_type][PARAM.year_value]

    # EMISSIONS COST
    emissions_cost = _copy_3level(net_emissions)
    for node_name in emissions_cost:
        for ghg in emissions_cost[node_name]:
            for emission_type in emissions_cost[node_name][ghg]:
                expected_tax = 0

                if (ghg in tax_rates) and (emission_type in tax_rates[ghg]):
                    method = model.get_param(PARAM.tax_foresight, node, year, dict_expected=False)
                    if (method == 'Myopic') or (method is None) or (not allow_foresight):
                        # This option is the most straightforward method for calculating
                        # expected emissions cost, using the tax value set in the model.
                        expected_tax = tax_rates[ghg][emission_type][PARAM.year_value]

                    elif method == 'Discounted':
                        # This option generates expectations of future tax costs based on the
                        # net present value of emissions charges. After the present value of
                        # emissions charges has been calculated, it is annualized using the
                        # capital recovery factor (annual value required for CIMS simulation).
                        expected_tax = tax_foresight.discounted_foresight(
                            model, node, year, tech, ghg, emission_type
                        )

                    elif method == 'Average':
                        # This option generates expectations of future tax costs based on
                        # the average tax over the lifespan of a technology.
                        expected_tax = tax_foresight.average_foresight(
                            model, node, year, tech, ghg, emission_type
                        )

                    else:
                        raise ValueError(
                            f"{method} is not an allowed Foresight method. Use Myopic, Discounted, or Average")

                emissions_cost[node_name][ghg][emission_type][PARAM.year_value] *= expected_tax

    # Add everything in nested dictionary together
    for node_name in emissions_cost:
        for ghg in emissions_cost[node_name]:
            for emission_type in emissions_cost[node_name][ghg]:
                total += emissions_cost[node_name][ghg][emission_type][PARAM.year_value]

    # BIO EMISSIONS tech level
    bio_emissions = {}
    if PARAM.emissions_biomass in model.graph.nodes[node][year][PARAM.technologies][tech]:
        bio_emissions[tech] = {}
        bio_emission_data = model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.emissions_biomass]

        for ghg in bio_emission_data:
            for emission_type in bio_emission_data[ghg]:
                if ghg not in bio_emissions[tech]:
                    bio_emissions[tech][ghg] = {}
                bio_emissions[tech][ghg][emission_type] = construction.create_value_dict(
                    bio_emission_data[ghg][emission_type][PARAM.year_value])

    # Check all services requested for
    if PARAM.service_request in model.graph.nodes[node][year][PARAM.technologies][tech]:
        data = model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.service_request]

        # BIO EMISSIONS child level
        for child_node, child_info in data.items():
            req_val = child_info[PARAM.year_value]
            if PARAM.emissions_biomass in model.graph.nodes[child_node][
                year] and child_node in supply_nodes and req_val > 0:
                supply_emissions = model.graph.nodes[child_node][year][PARAM.emissions_biomass]
                bio_emissions[child_node] = {}
                for ghg in supply_emissions:
                    for emission_type in supply_emissions[ghg]:
                        if ghg not in bio_emissions[child_node]:
                            bio_emissions[child_node][ghg] = {}
                        bio_emissions[child_node][ghg][emission_type] = \
                            construction.create_value_dict(
                                supply_emissions[ghg][emission_type][PARAM.year_value] * req_val)

    # Record emission rates
    model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.emissions_rate_direct_net] = Emissions(emissions_dict=net_emissions)
    model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.emissions_rate_direct_avoided] = Emissions(emissions_dict=avoided_emissions)
    model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.emissions_rate_direct_negative] = Emissions(emissions_dict=negative_emissions)
    model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.emissions_rate_direct_bio] = Emissions(bio_emissions)

    # Record emission costs
    val_dict = construction.create_value_dict(year_val=total, param_source='calculation')
    model.set_param_internal(val_dict, PARAM.emissions_cost, node, year, tech) # TODO: rename this to `competition_cost_emissions` and clarify throughout code

    model.set_param_internal(
        construction.create_value_dict(EmissionsCost(emissions_cost), param_source='calculation'),
        PARAM.emissions_rate_direct_cost, node, year, tech)

    return total


def calc_financial_emissions_cost(model: 'CIMS.Model', node: str, year: str, tech: str,
                                  allow_foresight=False) -> float:
    """
    Calculates the emission cost at a node.

    Total, gross, avoided, negative, and net emissions are all calculated and combined to find
    the final emission cost. This total emissions cost is returned by the function and stored
    in the model.
    Net, avoided, negative, and biomass emission rates are also stored in the model.

    To see how the calculation works, see the `Emissions_tax_example.xlsx` file:
    https://gitlab.rcg.sfu.ca/mlachain/pyCIMS_prototype/-/issues/22#note_6489

    Parameters
    ----------
    model : The model containing all values needed for calculating emissions cost.
    node : The node to calculate emissions cost for.
    year : The year to calculate emissions cost for.
    tech : The technology to calculate emissions cost for.
    allow_foresight : Whether or not to allow non-myopic carbon cost foresight methods.

    Returns
    -------
    float : the total emission cost. Has the side effect of updating the Emissions Cost,
            emissions_rate_direct_net, emissions_rate_direct_avoided, emissions_rate_direct_negative, and emissions_rate_direct_bio in the model.
    """

    supply_nodes = model.supply_nodes
    tax_rates = {ghg: {em_type: construction.create_value_dict(0) for em_type in model.emission_types} for
                 ghg in model.GHGs}
    removal_rates = _copy_2level(tax_rates)

    # Grab correct tax values
    if node not in supply_nodes:
        for ghg in tax_rates:
            for em_type in tax_rates[ghg]:
                try:
                    tax = model.get_param(PARAM.tax, node, year, context=ghg, sub_context=em_type)
                    if tax:
                        tax_rates[ghg][em_type] = construction.create_value_dict(tax)
                except KeyError:
                    # context or sub_context isn't at the node
                    continue
                except TypeError:
                    continue

    # GROSS EMISSIONS tech level
    gross_emissions = {}
    gross_bio_emissions = {}
    total = 0
    if PARAM.emissions in model.graph.nodes[node][year][PARAM.technologies][tech]:
        gross_emissions[tech] = {}
        emission_data = model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.emissions]

        for ghg in emission_data:
            for emission_type in emission_data[ghg]:
                if ghg not in gross_emissions[tech]:
                    gross_emissions[tech][ghg] = {}
                gross_emissions_val = emission_data[ghg][emission_type][PARAM.year_value] or model.get_parameter_default(PARAM.emissions)
                gross_emissions[tech][ghg][emission_type] = construction.create_value_dict(gross_emissions_val)

    # EMISSIONS REMOVAL @ the tech
    if PARAM.emissions_removal in model.graph.nodes[node][year][PARAM.technologies][tech]:
        removal_dict = model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.emissions_removal]
        for ghg in removal_dict:
            for emission_type in removal_dict[ghg]:
                if ghg not in removal_rates:
                    removal_rates[ghg] = {}
                rr_val = removal_dict[ghg][emission_type][PARAM.year_value] or model.get_parameter_default(PARAM.emissions_removal)
                removal_rates[ghg][emission_type] = construction.create_value_dict(rr_val)

    # Check all services requested for
    if PARAM.service_request in model.graph.nodes[node][year][PARAM.technologies][tech]:
        data = model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.service_request]

        # Child level
        for child_node, child_info in data.items():
            req_val = child_info[PARAM.year_value] or model.get_parameter_default(PARAM.service_request)

            # GROSS EMISSIONS
            if PARAM.emissions in model.graph.nodes[child_node][year] and \
                    child_node in supply_nodes and req_val > 0:
                gross_emissions[child_node] = {}
                emission_data = model.graph.nodes[child_node][year][PARAM.emissions]

                for ghg in emission_data:
                    for emission_type in emission_data[ghg]:
                        if ghg not in gross_emissions[child_node]:
                            gross_emissions[child_node][ghg] = {}
                        em_val = emission_data[ghg][emission_type][PARAM.year_value] or model.get_parameter_default(PARAM.emissions)
                        gross_emissions[child_node][ghg][emission_type] = construction.create_value_dict(
                            em_val * req_val)

            # GROSS BIOMASS EMISSIONS
            if PARAM.emissions_biomass in model.graph.nodes[child_node][year] and \
                    child_node in supply_nodes and req_val > 0:
                gross_bio_emissions[child_node] = {}
                bio_emission_data = model.graph.nodes[child_node][year][PARAM.emissions_biomass]

                for ghg in bio_emission_data:
                    for emission_type in bio_emission_data[ghg]:
                        if ghg not in gross_bio_emissions[child_node]:
                            gross_bio_emissions[child_node][ghg] = {}
                        gross_bio_emission_val = bio_emission_data[ghg][emission_type][PARAM.year_value] or model.get_parameter_default(PARAM.emissions_biomass)
                        gross_bio_emissions[child_node][ghg][emission_type] = \
                            construction.create_value_dict(gross_bio_emission_val * req_val)

            # EMISSIONS REMOVAL child level
            if PARAM.technologies in model.graph.nodes[child_node][year]:
                child_techs = model.graph.nodes[child_node][year][PARAM.technologies]
                for _, tech_data in child_techs.items():
                    if PARAM.emissions_removal in tech_data:
                        removal_dict = tech_data[PARAM.emissions_removal]
                        for ghg in removal_dict:
                            for emission_type in removal_dict[ghg]:
                                rr_val = removal_dict[ghg][emission_type][PARAM.year_value] or model.get_parameter_default(PARAM.emissions_removal)
                                removal_rates[ghg][emission_type] = \
                                    construction.create_value_dict(rr_val)

    # AVOIDED EMISSIONS
    avoided_emissions = _copy_3level(gross_emissions)
    for node_name in avoided_emissions:
        for ghg in avoided_emissions[node_name]:
            for emission_type in avoided_emissions[node_name][ghg]:
                em_removed = removal_rates[ghg][emission_type][PARAM.year_value]
                avoided_emissions[node_name][ghg][emission_type][PARAM.year_value] *= em_removed

    # NEGATIVE EMISSIONS
    negative_emissions = _copy_3level(gross_emissions)
    for node_name in negative_emissions:
        for ghg in negative_emissions[node_name]:
            for emission_type in negative_emissions[node_name][ghg]:
                try:
                    em_removed = removal_rates[ghg][emission_type][PARAM.year_value]
                    negative_emissions[node_name][ghg][emission_type][PARAM.year_value] = \
                        gross_bio_emissions[node_name][ghg][emission_type][PARAM.year_value] * \
                        em_removed
                except KeyError:
                    negative_emissions[node_name][ghg][emission_type][PARAM.year_value] = 0

    # NET EMISSIONS
    net_emissions = _copy_3level(gross_emissions)
    for node_name in net_emissions:
        for ghg in net_emissions[node_name]:
            for emission_type in net_emissions[node_name][ghg]:
                net_emissions[node_name][ghg][emission_type][PARAM.year_value] -= \
                    avoided_emissions[node_name][ghg][emission_type][PARAM.year_value] + \
                    negative_emissions[node_name][ghg][emission_type][PARAM.year_value]
    # Save Net Emissions (Lets us do vintage-based weighting)
    model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.emissions_rate_direct_net] = \
        Emissions(emissions_dict=net_emissions)

    # EMISSIONS COST
    emissions_cost = calculate_vintage_weighted_parameter(PARAM.emissions_rate_direct_net, model, node, year,
                                                          tech, default_value=Emissions()).emissions
    for node_name in emissions_cost:
        for ghg in emissions_cost[node_name]:
            for emission_type in emissions_cost[node_name][ghg]:
                expected_tax = 0
                if (ghg in tax_rates) and (emission_type in tax_rates[ghg]):
                    method = model.get_param(PARAM.tax_foresight, node, year, dict_expected=False)

                    if (method == 'Myopic') or (method is None) or (not allow_foresight):
                        # This option is the most straightforward method for calculating
                        # expected emissions cost, using the tax value set in the model.
                        expected_tax = tax_rates[ghg][emission_type][PARAM.year_value]

                    elif method == 'Discounted':
                        # This option generates expectations of future tax costs based on the
                        # net present value of emissions charges. After the present value of
                        # emissions charges has been calculated, it is annualized using the
                        # capital recovery factor (annual value required for CIMS simulation).
                        expected_tax = tax_foresight.discounted_foresight(
                            model, node, year, tech, ghg, emission_type
                        )

                    elif method == 'Average':
                        # This option generates expectations of future tax costs based on
                        # the average tax over the lifespan of a technology.
                        expected_tax = tax_foresight.average_foresight(
                            model, node, year, tech, ghg, emission_type
                        )

                    else:
                        raise ValueError(
                            f"{method} is not an allowed Foresight method. Use Myopic, Discounted, or Average") 

                emissions_cost[node_name][ghg][emission_type][PARAM.year_value] *= expected_tax

    # Add everything in nested dictionary together
    for node_name in emissions_cost:
        for ghg in emissions_cost[node_name]:
            for emission_type in emissions_cost[node_name][ghg]:
                total += emissions_cost[node_name][ghg][emission_type][PARAM.year_value]

    # BIO EMISSIONS tech level
    bio_emissions = {}
    if PARAM.emissions_biomass in model.graph.nodes[node][year][PARAM.technologies][tech]:
        bio_emissions[tech] = {}
        bio_emission_data = model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.emissions_biomass]

        for ghg in bio_emission_data:
            for emission_type in bio_emission_data[ghg]:
                if ghg not in bio_emissions[tech]:
                    bio_emissions[tech][ghg] = {}
                bio_emissions[tech][ghg][emission_type] = construction.create_value_dict(
                    bio_emission_data[ghg][emission_type][PARAM.year_value])

    # Check all services requested for
    if PARAM.service_request in model.graph.nodes[node][year][PARAM.technologies][tech]:
        data = model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.service_request]

        # BIO EMISSIONS child level
        for child_node, child_info in data.items():
            req_val = child_info[PARAM.year_value]
            if PARAM.emissions_biomass in model.graph.nodes[child_node][
                year] and child_node in supply_nodes and req_val > 0:
                supply_emissions = model.graph.nodes[child_node][year][PARAM.emissions_biomass]
                bio_emissions[child_node] = {}
                for ghg in supply_emissions:
                    for emission_type in supply_emissions[ghg]:
                        if ghg not in bio_emissions[child_node]:
                            bio_emissions[child_node][ghg] = {}
                        bio_emissions[child_node][ghg][emission_type] = \
                            construction.create_value_dict(
                                supply_emissions[ghg][emission_type][PARAM.year_value] * req_val)

    # Record emission rates
    model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.emissions_rate_direct_avoided] = Emissions(emissions_dict=avoided_emissions)
    model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.emissions_rate_direct_negative] = Emissions(emissions_dict=negative_emissions)
    model.graph.nodes[node][year][PARAM.technologies][tech][PARAM.emissions_rate_direct_bio] = Emissions(bio_emissions)

    # Record emission costs
    val_dict = construction.create_value_dict(year_val=total, param_source='calculation')
    model.set_param_internal(val_dict, PARAM.emissions_cost, node, year, tech)

    model.set_param_internal(
        construction.create_value_dict(EmissionsCost(emissions_cost), param_source='calculation'),
        PARAM.emissions_rate_direct_cost, node, year, tech)

    return total


def _find_tax_rates(model: "CIMS.Model", node: str, year: str) -> dict[str: dict[str: float]]:
    """
    Find the tax rates for a node in a given year. If no tax has been specified for any of the
    GHG/emission type combinations present in the model, a default of 0 will be used.

    Parameters
    ----------
    model : model to use for retrieving tax rates.
    node : name of the node (in branch form) whose tax rates should be retrieved.
    year : year in which to retrieve tax rates.

    Returns
    -------
        dict: A nested dictionary of the form {GHG: {emission_type: float}}.
    """
    # Initialize all taxes and emission removal rates to 0
    tax_rates = {ghg: {em_type: construction.create_value_dict(0) for em_type in model.emission_types} for
                 ghg in model.GHGs}

    # Grab correct tax values
    for ghg in tax_rates:
        for em_type in tax_rates[ghg]:
            try:
                tax = model.get_param(PARAM.tax, node, year, context=ghg, sub_context=em_type)
                if tax:
                    tax_rates[ghg][em_type] = construction.create_value_dict(tax)
            except TypeError:
                continue
            except KeyError:
                continue

    return tax_rates
