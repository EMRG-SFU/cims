import copy
import warnings
import networkx as nx
import pandas as pd
import re
import time
import pickle
import os.path
from typing import Iterable, Mapping

from .utils.model_description import column_list as COL
from .utils.parameter import construction, interpolation, list as PARAM, setters, query as param_query
from .utils.graph import node_utils, edge_utils, loop_resolution, traversals, query as graph_query 
from .utils.model_description.columns_builder import build_col_list
from .readers.helpers import collect_base_files, collect_update_files, collect_files, filter_model_data, print_file_health

from . import lcc_calculation
from . import declining_costs
from . import stock_allocation
from . import tax_foresight
from . import cost_curves
from . import aggregation
from . import visualize

from .readers.model_reader import ModelReader
from .model_validation import ModelValidator, ValidationError
from .quantities import ProvidedQuantity
from .emissions import EmissionsCost
from .unit_conversion import CurrencyConverter, apply_currency_conversion, convert_default_values
from .resource_profiler import ResourceProfiler



# Absolute tolerance in the equilibrium test, in each node's own units: values this small are
# floating-point rounding error (Model.check_equilibrium).
EQUILIBRIUM_ABS_FLOOR = 1e-6


class Model:
    """
    Assemble and manage a CIMS model from base and update CSVs, with helpers to build, validate, and run the model.

    Parameters
    ----------
    model_path : Root directory containing base model CSVs (<model_path>/<base_model>/<base_model>_<region>.csv).
    base_model : Base model prefix used to locate base files.
    region_list : Regions to include when collecting base/update CSVs.
    update_files : Mapping of directory → iterable of update file prefixes; combined with regions to locate scenario/update CSVs.
    year_list : Years to include; combined with defaults_Lists Columns to build the column list.
    sector_list : Sectors to include/filter.
    default_values_csv_path : Path to defaults values CSV (parameter defaults).
    list_csv_path : Path to config/model-default/default-list.csv
    sector_folders : Update-file entries that define sectors (e.g., the notebook's sector_req).
        Only files collected from these folders count toward the Region x Sector coverage
        matrix; cross-cutting entries (DCC/DIC/FIC, market share limits, policies) feed the
        "(no sector)" row instead. None treats every collected path as sector-defining.
    verbose : Print the full per-entry file health table instead of the per-folder rollup.

    Attributes
    ----------
    graph : networkx.DiGraph
        Model graph populated via `construct_graph`; services are nodes, structural/request/provide edges in `graph`.
    node_dfs : dict[str, pandas.DataFrame]
        Base node data frames keyed by branch notation (no technology rows).
    tech_dfs : dict[str, dict[str, pandas.DataFrame]]
        Technology/service data frames keyed by node, then technology/service name.
    supply_nodes : list[str]
        Supply nodes requested by the demand side (set during `construct_graph`).
    years : list[str or int]
        Years for which the model will be run.
    """

    def __init__(
        self,
        model_path: str,
        base_model: str,
        region_list: Iterable[str],
        update_files: Mapping[str, Iterable[str]],
        year_list: Iterable[str | int],
        sector_list: Iterable[str],
        default_values_csv_path: str,
        list_csv_path: str,
        sector_folders: Iterable[str] = None,
        verbose: bool = False,
        target_units: dict = None,
        deflator_path: str = None,
        exchange_path: str = None,
        ):
        print("\n=== Instantiating Model ===")
        start_init = time.time()

        # Stored so update() can rebuild scenario paths/filters identically to __init__
        self._region_list = list(region_list)
        self._sector_list = sector_list
        self._year_list = list(year_list)

        print("  Building column list...")
        col_list = build_col_list(list_csv_path)
        self._col_list = col_list

        print("  Collecting Base & Update CSV paths...")
        base_paths, update_paths, self._file_health_rows = collect_files(
            model_path=model_path,
            base_model=base_model,
            region_list=region_list,
            sector_list=sector_list,
            update_files=update_files,
            sector_folders=sector_folders,
            verbose=verbose,
        )

        print("  Reading & filtering model CSVs...")
        base_df = filter_model_data(base_paths, region_list, sector_list, year_list, col_list)
        update_df = filter_model_data(update_paths, region_list, sector_list, year_list, col_list)

        print("  Instantiating ModelValidator...")
        self.validator = ModelValidator(
            base_df=base_df,
            scenario_df=update_df,
            year_list=year_list,
            default_values_csv_path=default_values_csv_path,
            list_csv_path=list_csv_path,
        )

        # Graph starts empty; constructed later via construct_graph()
        self.graph = nx.DiGraph()

        print("  Instantiating Readers...")
        self._model_reader = ModelReader(
            model_df=base_df,
            default_values_csv_path=default_values_csv_path,
            list_csv_path=list_csv_path,
        )

        self._scenario_reader = ModelReader(model_df=update_df)

        print("  Initializing model metadata and defaults...")
        self.root = self._model_reader.root
        self.node_dfs, self.tech_dfs = self._model_reader.get_model_description()
        self.scenario_node_dfs, self.scenario_tech_dfs = self._scenario_reader.get_model_description()

        # Parameter lists & defaults
        self.node_tech_defaults = self._model_reader.get_default_params()
        self.inheritable_params = frozenset(self._model_reader.get_inheritable_params())
        self.interpolated_params = frozenset(self._model_reader.get_interpolated_params())
        self.competition_types = self._model_reader.get_valid_competition_types()
        self.output_params = []

        self.region_list = list(region_list)
        self.sector_list = [s for s in sector_list if s is not None]
        self.step = self._infer_year_step(year_list)
        # Years from the base and scenario files together: the base can be the root node
        # alone, with no yearly rows (data/model/root/), and the regions' and sectors'
        # yearly rows then arrive as scenario files.
        self.years = sorted(set(self._model_reader.get_years()) | set(self._scenario_reader.get_years()))
        self.base_year = int(self.years[0])

        # These will be populated during construct_graph()
        self.supply_nodes = []
        self.GHGs = []
        self.emission_types = []
        self.gwp = {}
        self.prices = {}
        self.quantities = {}
        self.equilibrium_count = 0

        # Run / logging metadata
        self.show_run_warnings = True
        self.model_description_file_prefix = os.path.commonprefix(base_paths)

        self.change_history = pd.DataFrame(
            columns=[
                "base_model_description",
                COL.parameter.lower(),
                "node",
                "year",
                COL.technology.lower(),
                COL.context.lower(),
                COL.sub_context.lower(),
                "old_value",
                "new_value",
            ]
        )

        # Currency conversion — configured at instantiation so the validator can access
        # the tables during validate_files(); conversion is applied later in construct_graph()
        self.currency_converter = None
        self.target_currency = None
        self.target_dollar_year = None
        if target_units is not None:
            print("  Configuring currency conversion...")
            self._configure_currency_conversion(target_units, deflator_path, exchange_path)
            self.validator.currency_converter = self.currency_converter
            self.validator.target_currency = self.target_currency
            self.validator.target_dollar_year = self.target_dollar_year
            self._convert_default_currency()

        # Track current state of the model build
        self.status = "instantiated"  # description loaded, graph not yet constructed
        self.scenario_model_description_file = update_paths

        print(f"=== Model instantiation complete (completed in {time.time() - start_init:.2f}s) ===")

    def validate_files(self):
        self.validator.validate()

    def print_file_health(self, verbose: bool = True):
        """Reprint the file health report from instantiation; verbose=True for the full per-entry table."""
        print_file_health(self._file_health_rows, verbose=verbose)
        
    def validate_graph(self):
        if self.status != "graph constructed":
            raise ValueError(
                "Model graph has not been constructed. Call construct_graph() before validate_graph()."
            )
        self.validator.validate_graph(self)
    
    def update(self, update_files: Mapping[str, Iterable[str]]):
        """
        Create an updated version of self using new scenario/update files.
        Intended for use with a reference + scenario model setup.

        Parameters
        ----------
        update_files : Mapping[str, Iterable[str]]
            Same shape as the `update_files` argument to Model(...): a mapping
            of directory to the file-name stems of the scenario CSVs to apply.
            Collected and filtered using this model's own region/sector/year
            configuration, exactly as Model.__init__ does for its own scenario files.

        Returns
        -------
        CIMS.Model :
            An updated version of self.
        """
        if self.status.lower() in ['run initiated', 'run completed']:
            raise ValueError("You've attempted to update a model which has \
                             already been run. To prevent inconsistencies, \
                             this update has not been done.")

        update_paths, _ = collect_update_files(update_files)
        update_df = filter_model_data(
            update_paths, self._region_list, self._sector_list, self._year_list, self._col_list
        )
        scenario_reader = ModelReader(model_df=update_df)

        # Make a copy, so we don't alter self
        model = copy.deepcopy(self)

        # Update the model's node_df & tech_dfs
        model.scenario_node_dfs, model.scenario_tech_dfs = scenario_reader.get_model_description()

        # Normalise the incoming scenario values to the model's target currency &
        # dollar-year. Without this, a scenario applied through update would
        # inject unconverted values into an already-converted graph.
        scenario_node_dfs, scenario_tech_dfs = model._convert_currency(
            model.scenario_node_dfs, model.scenario_tech_dfs, label="scenario "
        )

        # Update the nodes & edges in the graph
        self.graph.max_tree_index[0] = 0    # For Excel results viewer TODO: remove once we switch to notebook visualization
        graph = node_utils.make_or_update_nodes(model.graph, scenario_node_dfs, scenario_tech_dfs, year_list=[str(y) for y in self._year_list])
        graph = edge_utils.make_or_update_edges(graph, scenario_node_dfs, scenario_tech_dfs)
        self.graph.cur_tree_index[0] += self.graph.max_tree_index[0]
        model.graph = graph

        # Update the model's metadata
        model.supply_nodes = graph_query.get_supply_nodes(graph)
        model.GHGs, model.emission_types, model.gwp = param_query.get_ghg_and_emissions(graph, str(model.base_year))
        model.dcc_classes = model._dcc_classes()
        model.dic_classes = model._dic_classes()

        # Re-initialize parameters
        model._interpolate_parameter_values()
        model._inherit_parameter_values()
        model._initialize_tax()

        model.show_run_warnings = True
        model.scenario_model_description_file = update_paths

        return model

    def _configure_currency_conversion(self, target_units: dict, deflator_path: str, exchange_path: str):
        if deflator_path is None or exchange_path is None:
            missing = [name for name, val in [("deflator_path", deflator_path), ("exchange_path", exchange_path)] if val is None]
            raise ValueError(f"{' and '.join(missing)} must be provided when target_units is set")
        self.target_currency = target_units["currency"]
        self.target_dollar_year = target_units["dollar_year"]
        self.currency_converter = CurrencyConverter(deflator_path, exchange_path)

    def _convert_default_currency(self):
        """
        Convert monetary parameter defaults (e.g. a '2020_CAD' fcc default) to the
        target currency and dollar-year, as model description values are converted.
        Called once at instantiation, after the converter is configured.
        """
        units = self._model_reader.get_default_units()
        self.node_tech_defaults, converted = convert_default_values(
            self.node_tech_defaults, units, self.currency_converter,
            self.target_currency, self.target_dollar_year,
        )
        if converted:
            print(f"  Converted {len(converted)} parameter defaults to "
                  f"{self.target_dollar_year}_{self.target_currency}")

    def _convert_currency(self, node_dfs, tech_dfs, label=""):
        """
        Return currency-converted copies of the given node & technology DataFrames.

        Returns the inputs unchanged when no currency conversion is configured, so
        every path that builds or updates the graph can call this unconditionally.

        Parameters
        ----------
        node_dfs : dict[str, pd.DataFrame]
        tech_dfs : dict[str, dict[str, pd.DataFrame]]
        label : str, optional
            Descriptive prefix for the progress message (e.g. "scenario ").

        Returns
        -------
        tuple[dict, dict]
            The (possibly converted) node_dfs and tech_dfs.
        """
        if getattr(self, "currency_converter", None) is None:
            return node_dfs, tech_dfs
        if not node_dfs and not tech_dfs:
            return node_dfs, tech_dfs

        print(f"  Converting {label}costs to "
              f"{self.target_dollar_year}_{self.target_currency}...")
        return apply_currency_conversion(
            node_dfs, tech_dfs, self.currency_converter,
            self.target_currency, self.target_dollar_year,
        )

    def construct_graph(self):
        """
        Build the model graph from the base and scenario descriptions and
        initialize model metadata/parameters.
        """
        if (not self.validator.file_validation_ran) or self.validator.file_validation_errors:
            raise ValidationError(
                "CIMS.Model.validate_files() must be run successfully (no errors) before "
                "CIMS.Model.construct_graph()"
            )

        start = time.time()
        print("\n=== Constructing model graph ===")

        # --- Base graph from model description -------------------------------
        graph = nx.DiGraph()
        graph.cur_tree_index = [0]
        graph.max_tree_index = [0]

        node_dfs, tech_dfs = self._convert_currency(self.node_dfs, self.tech_dfs)
        scenario_node_dfs, scenario_tech_dfs = self._convert_currency(
            self.scenario_node_dfs, self.scenario_tech_dfs, label="scenario "
        )

        print("  Building base graph...")
        graph = node_utils.make_or_update_nodes(graph, node_dfs, tech_dfs, year_list=[str(y) for y in self._year_list])
        graph = edge_utils.make_or_update_edges(graph, node_dfs, tech_dfs)
        graph.cur_tree_index[0] += graph.max_tree_index[0]

        # Update metadata from base graph
        self.graph = graph
        self.supply_nodes = graph_query.get_supply_nodes(self.graph)
        self.GHGs, self.emission_types, self.gwp = param_query.get_ghg_and_emissions(
            self.graph, str(self.base_year)
        )
        self.dcc_classes = self._dcc_classes()
        self.dic_classes = self._dic_classes()

        # Initialize parameters on the base graph
        self._interpolate_parameter_values()
        self._inherit_parameter_values()
        self._initialize_tax()

        # --- Apply scenario overlays (if any) --------------------------------
        # Only do work if there is scenario content
        if self.scenario_node_dfs or self.scenario_tech_dfs:
            print("  Applying scenario overlays...")
            self.graph.max_tree_index[0] = 0
            graph = node_utils.make_or_update_nodes(
                self.graph, scenario_node_dfs, scenario_tech_dfs,
                year_list=[str(y) for y in self._year_list]
            )
            graph = edge_utils.make_or_update_edges(
                graph, scenario_node_dfs, scenario_tech_dfs
            )
            self.graph.cur_tree_index[0] += self.graph.max_tree_index[0]
            self.graph = graph

            # Refresh metadata after scenario overlay
            self.supply_nodes = graph_query.get_supply_nodes(self.graph)
            self.GHGs, self.emission_types, self.gwp = param_query.get_ghg_and_emissions(
                self.graph, str(self.base_year)
            )
            self.dcc_classes = self._dcc_classes()
            self.dic_classes = self._dic_classes()

            # Re-initialize parameters after scenario changes
            self._interpolate_parameter_values()
            self._inherit_parameter_values()
            self._initialize_tax()

        else:
            print("  No scenario overlays to apply...")

        # Final state after graph is ready
        self.status = "graph constructed"

        timing = f" (completed in {time.time() - start:.2f}s)"
        print(f"=== Graph construction complete{timing} ===")
        
    def _initialize_tax(self):
        # Initialize Taxes
        for year in self.years:
            # Pass tax to all children for carbon cost
            traversals.top_down_traversal(self.graph,
                                           self._init_tax_emissions,
                                           year)
        # Initialize Tax Foresight
        tax_foresight.initialize_tax_foresight(self)

    def _dcc_classes(self):
        """
        Iterate through each node and technology in self to create a dictionary mapping Declining
        Capital Cost (DCC) Classes to a list of nodes that belong to that class.

        DCC classes are not scoped to a region: technologies with the same dcc_class name pool
        together across all regions in the model.

        Returns
        -------
        dict {str: [str]}:
            Dictionary where keys are declining capital cost classes (str) and values are lists of
            nodes (str) belonging to that class.
        """
        dcc_classes = {}

        nodes = self.graph.nodes
        base_year = str(self.base_year)
        for node in nodes:
            if PARAM.technologies in nodes[node][base_year]:
                for tech in nodes[node][base_year][PARAM.technologies]:
                    dccc = self.get_param(PARAM.dcc_class, node, base_year, tech=tech)
                    if dccc is not None:
                        if dccc in dcc_classes:
                            dcc_classes[dccc].append((node, tech))
                        else:
                            dcc_classes[dccc] = [(node, tech)]

        return dcc_classes

    def _dic_classes(self):
        """
        Iterate through each node and technology in self to create a dictionary mapping Declining
        Intangible Cost (DIC) Classes to a list of nodes that belong to that class.

        DIC classes are scoped to a region: technologies only pool with others in the same region,
        even if their dic_class names match. This differs from DCC classes, which pool across
        regions (see _dcc_classes).

        Returns
        -------
        dict {(str, str): [(str, str)]}:
            Dictionary where keys are (region, dic_class) pairs and values are lists of
            (node, tech) pairs belonging to that class.
        """
        dic_classes = {}

        nodes = self.graph.nodes
        base_year = str(self.base_year)
        for node in nodes:
            if PARAM.technologies in nodes[node][base_year]:
                for tech in nodes[node][base_year][PARAM.technologies]:
                    dicc = self.get_param(PARAM.dic_class, node, base_year, tech=tech)
                    if dicc is not None:
                        key = (nodes[node].get(COL.region.lower()), dicc)
                        if key in dic_classes:
                            dic_classes[key].append((node, tech))
                        else:
                            dic_classes[key] = [(node, tech)]

        return dic_classes

    def _infer_year_step(self, year_list: list[int]) -> int:
        """
        Infers the step between consecutive years in a strictly ascending list.

        Parameters
        ----------
        year_list : list[int]
            A list of years in strictly increasing order.

        Returns
        -------
        int
            The constant step between years.

        Raises
        ------
        ValueError
            If year_list has fewer than two elements, is not strictly ascending, 
            or has inconsistent step sizes.
        """
        if len(year_list) < 2:
            raise ValueError(
                f"Invalid year_list (too short): {year_list}. Must contain at least two years."
            )

        step = year_list[1] - year_list[0]
        for i, (prev, curr) in enumerate(zip(year_list, year_list[1:]), start=1):
            if curr <= prev:
                raise ValueError(
                    f"Invalid year_list (not strictly ascending): {year_list}. "
                    f"Found {prev} >= {curr} at index {i}."
                )
            if curr - prev != step:
                raise ValueError(
                    f"Invalid year_list (inconsistent step): {year_list}. "
                    f"Expected step of {step}, but found {curr - prev} between indices {i-1} and {i}."
                )

        return step

    def run(self, equilibrium_threshold=0.05, num_equilibrium_iterations=2, min_iterations=2,
            max_iterations=10, show_warnings=True, print_eq=False, equilibrium_floor=0.001,
            check_quantities=True):
        """
        Runs the entire model, progressing year-by-year until an equilibrium has been reached for
        each year.

        Parameters
        ----------
        equilibrium_threshold : float, optional
            The largest relative difference between prices allowed for an equilibrium to be reached.
            Must be between [0, 1]. Relative difference is calculated as the absolute difference
            between two prices, divided by the first price. Defaults to 0.05. With
            check_quantities, the same threshold applies to each node's provided quantity.

        equilibrium_floor : float, optional
            An absolute tolerance added to the relative one, as a fraction of the node's value in
            the previous model year: a value passes when
            |new - prev| <= equilibrium_threshold * |prev| + equilibrium_floor * |previous year|.
            It stops near-zero values from failing on a ratio of tiny numbers, while a node at its
            usual size still has to settle within equilibrium_threshold. Defaults to 0.001. Set
            to 0 for the relative test alone.

            For a node that is an option at a competing parent (a technology's requested
            service), the quantity floor is instead equilibrium_floor times the parent's flow in
            the node's units (the quantity each requesting technology takes divided by that
            technology's total market share, summed over requesters): a quantity passes if it
            settles within 5% of itself or within 0.1% of the market it competes in.

        check_quantities : bool, optional
            Also require each node's provided quantity to settle, and skip the price of a node
            that provides nothing in both iterations (an unused service's price affects no other
            node through quantities; a parent choosing among options is still checked through its
            own price and quantity). Defaults to True. False restores the price-only test.

        min_iterations : int, optional
            The minimum number of times to iterate between supply and demand in an attempt to reach
            an equilibrium. TODO: Document why this has changed to 2.

        max_iterations : int, optional
            The maximum number of times to iterate between supply and demand in an attempt to reach
            an equilibrium. If max_iterations is reached, a warning will be raised, iteration for
            that year will stop, and iteration for the next year will begin.            
        Returns
        -------
            Nothing is returned, but `self.graph` will be updated with the resulting prices,
            provided_quantities, etc calculated for each year.

        """
        start = time.time()

        if (not self.validator.graph_validation_ran) or self.validator.graph_validation_errors:
            raise ValidationError(
                "CIMS.Model.validate_graph() must be run successfully (no errors) before "
                "CIMS.Model.run()"
            )

        if self.status != "graph constructed" or self.graph.number_of_nodes() == 0:
            raise ValueError(
                "Model graph has not been constructed. Call construct_graph() before run()."
            )

        self.show_run_warnings = show_warnings
        self.status = 'Run initiated'

        # Discard DCC state cached during any previous run (see CIMS.declining_costs)
        declining_costs.reset_dcc_caches(self)

        print("\n=== Running model ===")

        self.loops = traversals.find_loops(self.graph, warn=True)

        demand_nodes = graph_query.get_demand_side_nodes(self.graph)
        supply_nodes = graph_query.get_supply_side_nodes(self.graph)

        for year in self.years:
            year_start = time.time()
            print(f"\n-- Year {year} --")

            # Initialize Basic Variables
            equilibrium = False
            self.equilibrium_count = 0
            iteration = 1

            # Initialize Graph Values
            self.initialize_graph(self.graph, year)
            floors = self._equilibrium_floors(year, equilibrium_floor)
            while self.equilibrium_count < num_equilibrium_iterations or \
                    iteration <= min_iterations:
                # Early exit if we reach the maximum number of iterations
                if iteration > max_iterations:
                    warnings.warn(f"Max iterations reached for year {year}. Continuing to next year.")
                    break
                print(f'  Iteration {iteration}')
                # Initialize Iteration Specific Values
                self.iteration_initialization(year)

                # DEMAND
                # ******************
                # Calculate Lifecycle Cost values on demand side
                traversals.bottom_up_traversal(nx.subgraph(self.graph, demand_nodes),
                                                lcc_calculation.lcc_calculation,
                                                year,
                                                self)

                # Calculate Quantities (Total Stock Needed)
                traversals.top_down_traversal(nx.subgraph(self.graph, demand_nodes),
                                               self.stock_allocation_and_retirement,
                                               year)

                # Calculate Service Costs on Demand Side
                traversals.bottom_up_traversal(nx.subgraph(self.graph, demand_nodes),
                                                lcc_calculation.lcc_calculation,
                                                year,
                                                self)

                # Supply
                # ******************
                # Calculate Service Costs on Supply Side
                traversals.bottom_up_traversal(nx.subgraph(self.graph, supply_nodes),
                                                lcc_calculation.lcc_calculation,
                                                year,
                                                self,
                                                cost_curve_min_max=True)
                # Calculate Supply Quantities
                traversals.top_down_traversal(nx.subgraph(self.graph, supply_nodes),
                                               self.stock_allocation_and_retirement,
                                               year,
                                               )

                # Calculate Service Costs on Supply Side
                traversals.bottom_up_traversal(nx.subgraph(self.graph, supply_nodes),
                                                lcc_calculation.lcc_calculation,
                                                year,
                                                self,
                                                )

                # Check for an Equilibrium -- Across all nodes, not just supply nodes
                # ************************
                # Find the previous prices and quantities
                prev_prices = self.prices
                prev_quantities = self.quantities
                # Go get all the new prices and quantities
                new_prices = {node: self.get_param(PARAM.price, node, year, do_calc=True) for node in
                              self.graph.nodes()}
                new_quantities = {node: self._provided_total(node, year) for node in
                                  self.graph.nodes()} if check_quantities else {}

                # Check for an equilibrium in prices (and quantities)
                equilibrium = int(year) == self.base_year or \
                              self.check_equilibrium(prev_prices, new_prices, iteration,
                                                     equilibrium_threshold, print_eq,
                                                     prev_quantities=prev_quantities,
                                                     new_quantities=new_quantities,
                                                     floors=floors, year=year,
                                                     parent_fraction=equilibrium_floor)

                if equilibrium:
                    self.equilibrium_count += 1
                else:
                    self.equilibrium_count = 0

                self.prices = new_prices
                self.quantities = new_quantities

                # Next Iteration
                # **************
                iteration += 1

            # Once we've reached an equilibrium, calculate the quantities requested by each node.
            traversals.bottom_up_traversal(self.graph,
                                            self._aggregate_requested_quantities,
                                            year,
                                            loop_resolution_func=loop_resolution.aggregation_resolution,
                                            supply_nodes=self.supply_nodes)

            traversals.bottom_up_traversal(self.graph,
                                            self._aggregate_direct_emissions,
                                            year,
                                            loop_resolution_func=loop_resolution.aggregation_resolution,
                                            supply_nodes=self.supply_nodes)

            traversals.bottom_up_traversal(self.graph,
                                            self._aggregate_cumulative_emissions,
                                            year,
                                            loop_resolution_func=loop_resolution.aggregation_resolution,
                                            supply_nodes=self.supply_nodes)

            traversals.bottom_up_traversal(self.graph,
                                            self._aggregate_distributed_supplies,
                                            year)
            year_timing = f" ({time.time() - year_start:.2f}s)"
            print(f"  Year {year} complete{year_timing}")
       
        self.status = 'Run completed'
        timing = f" (completed in {time.time() - start:.2f}s)"
        print(f"\n=== Model run complete{timing} ===\n")

    def run_with_profiling(self, **run_kwargs) -> ResourceProfiler:
        """
        Run the model and report peak RAM, CPU, and wall-clock time on completion.

        Accepts all the same keyword arguments as `run()`. Returns the
        ResourceProfiler so callers can inspect raw samples if needed.
        """
        context = {
            "Regions": f"{len(self.region_list)}  ({', '.join(str(r) for r in self.region_list)})",
            "Sectors": f"{len(self.sector_list)}  ({', '.join(str(s) for s in self.sector_list)})",
            "Years": f"{len(self.years)}  ({self.years[0]}–{self.years[-1]})",
            "max_iterations": run_kwargs.get("max_iterations", 10),
            "Nodes": self.graph.number_of_nodes(),
            "Edges": self.graph.number_of_edges(),
        }
        with ResourceProfiler(context=context) as profiler:
            self.run(**run_kwargs)
        profiler.report()
        return profiler

    def _provided_total(self, node, year) -> float:
        """Total quantity a node provides this iteration (0 if it has none recorded)."""
        try:
            pq = self.get_param(PARAM.provided_quantities, node, year)
            return pq.sum_provided_by_total() if pq is not None else 0.0
        except (KeyError, AttributeError, TypeError):
            return 0.0

    def _equilibrium_floors(self, year, fraction: float) -> dict:
        """Absolute tolerances for the equilibrium test: fraction x each node's price and
        provided quantity in the previous model year (0 in the base year)."""
        if not fraction or int(year) == self.base_year:
            return {}
        prev_year = str(int(year) - self.step)
        floors = {}
        for node in self.graph.nodes():
            try:
                price = self.get_param(PARAM.price, node, prev_year)
            except (KeyError, TypeError):
                price = None
            price = abs(price) if isinstance(price, (int, float)) else 0.0
            floors[node] = (fraction * price, fraction * abs(self._provided_total(node, prev_year)))
        return floors

    def _parent_flow(self, node, year, _depth=0, _seen=None) -> float | None:
        """The flow of the parent market(s) a node competes in, in the node's own units.

        Each requesting technology takes `amount` of the node and holds total market share
        `share` at its own node, so amount / share is what the node would supply if that
        technology had the whole parent market. A requester that is a node without technologies
        (a sector, fixed-ratio, or region node) passes its own market down: amount x its market /
        its quantity, so a node below a chain of such nodes is judged against the market at the
        top of the chain (New Brunswick hydrogen production, below the Hydrogen sector node).
        Summed over requesters. Returns None when no requester leads to a competing technology
        (the node is not an option anywhere). Loops in the graph are cut off."""
        _seen = set() if _seen is None else _seen
        if _depth > 8 or node in _seen:
            return None
        _seen = _seen | {node}
        try:
            pq = self.get_param(PARAM.provided_quantities, node, year)
        except (KeyError, TypeError):
            return None
        if pq is None:
            return None
        total, competing = 0.0, False
        for key, amount in pq.provided_quantities.items():
            req_node, _, tech = key.rpartition('[')
            tech = tech[:-1]
            if tech in ('None', ''):
                market = self._parent_flow(req_node, year, _depth + 1, _seen)
                req_q = self._provided_total(req_node, year)
                if market is not None and req_q > 0:
                    total += abs(amount) * market / req_q
                    competing = True
                else:
                    total += abs(amount)
                continue
            try:
                share = self.get_param(PARAM.market_share_total, req_node, year, tech=tech)
            except (KeyError, TypeError):
                share = None
            if isinstance(share, (int, float)) and 1e-12 < share <= 1 + 1e-9:
                total += abs(amount) / share
                competing = True
            else:
                total += abs(amount)
        return total if competing else None

    def check_equilibrium(self, prev: dict, new: dict, iteration: int, threshold: float,
                          print_equilibrium_details: bool, prev_quantities: dict | None = None,
                          new_quantities: dict | None = None, floors: dict | None = None,
                          year: str | None = None, parent_fraction: float = 0.0) -> bool:
        """
        Return False unless an equilibrium has been reached.

        A value has settled when |new - prev| <= threshold * |prev| + floor, where the floor
        is a small share of the node's value in the previous model year (see
        `_equilibrium_floors`) plus EQUILIBRIUM_ABS_FLOOR (1e-6 in the node's own units), so
        floating-point rounding error (1e-31 against 1e-24) neither fails the test nor counts as supply. Every node's price is tested; when quantities are given, every
        node's provided quantity is tested too, and the price of a node that provides nothing
        (within its floor) in both iterations is skipped.

        Parameters
        ----------
        prev : Prices from the previous iteration.

        new : Prices from the current iteration.

        threshold : The relative tolerance (for example 0.05).

        print_equilibrium_details : Whether to print the nodes and values that have not settled.

        prev_quantities, new_quantities : Provided quantities from the previous and current
        iteration, by node. Empty or None skips the quantity test.

        year, parent_fraction : With both set, a node that is an option at a competing parent
        uses parent_fraction x its parent flow (`_parent_flow`) as its quantity floor in place of
        its own previous-year floor. Computed only for quantities that fail the tighter test.

        floors : node -> (price floor, quantity floor). None or missing nodes use 0.

        Returns
        -------
        True if every tested value settled. False otherwise.
        """
        floors = floors or {}
        check_q = bool(prev_quantities) and bool(new_quantities)
        abs_floor = EQUILIBRIUM_ABS_FLOOR
        equilibrium_reached = True

        def settled(a, b, floor):
            return abs(b - a) <= threshold * abs(a) + floor

        def report(node, what, a, b):
            if print_equilibrium_details and iteration > 1:
                rel = abs(b - a) / abs(a) if a else float('inf')
                print(f"\tNot at equilibrium: {node} has {rel:.1%} difference between"
                      f" iterations ({what}: {a:.6g} -> {b:.6g})")

        for node in new:
            p_floor, q_floor = floors.get(node, (0.0, 0.0))
            p_floor, q_floor = p_floor + abs_floor, q_floor + abs_floor

            if check_q:
                q_prev = prev_quantities.get(node)
                q_new = new_quantities.get(node)
                if q_prev is not None and q_new is not None:
                    if abs(q_prev) <= q_floor and abs(q_new) <= q_floor:
                        continue  # provides nothing in either iteration: its price affects nothing
                    if not settled(q_prev, q_new, q_floor):
                        market = self._parent_flow(node, year) if (year and parent_fraction) else None
                        if market is None or not settled(q_prev, q_new, parent_fraction * market + abs_floor):
                            equilibrium_reached = False
                            report(node, 'quantity', q_prev, q_new)

            prev_price = prev.get(node)
            new_price = new[node]
            if (prev_price is None) or (new_price is None):
                if prev or iteration > 1:
                    print(f"\tNot at equilibrium: {node} does not have an LCC calculated")
                equilibrium_reached = False
                continue

            if not settled(prev_price, new_price, p_floor):
                equilibrium_reached = False
                report(node, 'price', prev_price, new_price)

        return equilibrium_reached

    def _init_tax_emissions(self, graph, node, year):
        """
        Function for initializing the tax values (to multiply against emissions) for a given node in a graph. This
        function assumes all of node's parents have already had their tax emissions initialized.

        Parameters
        ----------
        self :
            A graph object containing the node of interest.
        node : str
            Name of the node to be initialized.

        year: str
            The string representing the current simulation year (e.g. "2005").

        Returns
        -------
        Nothing is returned, but `graph.nodes[node]` will be updated with the initialized tax emission values.
        """

        # Retrieve tax from the parents (if they exist)
        parents = list(graph.predecessors(node))
        parent_dict = {}
        if len(parents) > 0:
            parent = parents[0]
            if PARAM.tax in graph.nodes[parent][year]:
                parent_dict = copy.deepcopy(graph.nodes[parent][year][PARAM.tax])

        # Update parameter source for values from parent
        for ghg in parent_dict:
            for emission_type in parent_dict[ghg]:
                parent_dict[ghg][emission_type][PARAM.param_source] = 'inheritance'

        # Store away tax at current node to overwrite parent tax later
        node_dict = {}
        if PARAM.tax in graph.nodes[node][year]:
            node_dict = copy.deepcopy(graph.nodes[node][year][PARAM.tax])
            # Remove any inherited values from the update
            for ghg in list(node_dict):
                for emission_type in list(node_dict[ghg]):
                    if node_dict[ghg][emission_type][PARAM.param_source] == 'inheritance' or node_dict[ghg][emission_type][PARAM.year_value] is None:
                        node_dict[ghg].pop(emission_type)
                        if len(node_dict[ghg]) == 0:
                            node_dict.pop(ghg)

        # Make final dict where we prioritize keeping node_dict and only unique parent taxes
        final_tax = copy.deepcopy(node_dict)
        for ghg in parent_dict:
            if ghg not in final_tax:
                final_tax[ghg] = {}
            for emission_type in parent_dict[ghg]:
                if emission_type not in final_tax[ghg]:
                    final_tax[ghg][emission_type] = parent_dict[ghg][emission_type]

        if final_tax:
            graph.nodes[node][year][PARAM.tax] = final_tax

    def initialize_graph(self, graph, year):
        """
        Initializes the graph at the start of a simulation year.
        Specifically, initializes (1) price multiplier values and (2) supply nodes' Lifecycle Cost
        value.

        Parameters
        ----------
        graph : NetworkX.DiGraph
            The graph object being initialized.

        year: str
            The string representing the current simulation year (e.g. "2005").

        Returns
        -------
        Nothing is returned, but `self.graph` will be updated with the initialized nodes.
        """

        def init_node_price_multipliers(graph, node, year):
            """
            Function for initializing the Price Multipler values for a given node in a graph. This
            function assumes all of node's parents have already had their price multipliers
            initialized.

            Parameters
            ----------
            graph : NetworkX.DiGraph
                A graph object containing the node of interest.
            node : str
                Name of the node to be initialized.
            year: str
                The string representing the current simulation year (e.g. "2005").

            Returns
            -------
            Nothing is returned, but `graph.nodes[node]` will be updated with the initialized price
            multiplier values.
            """
            # Retrieve price multipliers from the parents (if they exist)
            parents = list(graph.predecessors(node))
            parent_price_multipliers = {}
            if len(parents) > 0:
                parent = parents[0]
                if PARAM.multiplier_price in graph.nodes[parent][year]:
                    price_multipliers = copy.deepcopy(
                        self.graph.nodes[parent][year][PARAM.multiplier_price])
                    parent_price_multipliers.update(price_multipliers)

            # Grab the price multipliers from the current node (if they exist) and replace the parent price multipliers
            node_price_multipliers = copy.deepcopy(parent_price_multipliers)
            if PARAM.multiplier_price in graph.nodes[node][year]:
                price_multipliers = self.get_param(PARAM.multiplier_price, node, year, dict_expected=True)
                node_price_multipliers.update(price_multipliers)

            # Set Price Multiplier of node in the graph
            graph.nodes[node][year][PARAM.multiplier_price] = node_price_multipliers

        def init_supply_node_lcc(graph, node, year):
            """
            Function for initializing Lifecycle Cost for a node in a graph, if that node is a supply
            node. This function assumes all of node's children have already been processed by this
            function.

            Parameters
            ----------
            graph : NetworkX.DiGraph
                A graph object containing the node of interest.

            node : str
                Name of the node to be initialized.

            year: str
                The string representing the current simulation year (e.g. "2005").

            Returns
            -------
            Nothing is returned, but `graph.nodes[node]` will be updated with the initialized Life
            Cycle Cost if node is a supply node.
            """

            def calc_lcc_from_children():
                """
                Helper function to calculate a node's Lifecycle Cost from its children.

                Returns
                -------
                Nothing is returned, but the node will be updated with a new Lifecycle Cost value.
                """
                # Find the subtree rooted at the supply node
                descendants = nx.descendants(graph, node) | {node}

                descendant_tree = nx.subgraph(graph, descendants)

                # Calculate the Lifecycle Costs for the sub-tree
                traversals.bottom_up_traversal(descendant_tree,
                                                lcc_calculation.lcc_calculation,
                                                year,
                                                self,
                                                root=node)

            if node in self.supply_nodes:
                if PARAM.lcc_financial in graph.nodes[node][year]:
                    if self.get_param(PARAM.lcc_financial, node, year) is None:
                        calc_lcc_from_children()
                elif PARAM.cost_curve_function in graph.nodes[node]:
                    lcc = cost_curves.calc_cost_curve_lcc(self, node, year)
                    graph.nodes[node][year][PARAM.lcc_financial] = construction.create_value_dict(lcc, param_source='cost curve function')
                else:
                    # Lifecycle Cost needs to be calculated from children
                    calc_lcc_from_children()

        def init_convert_to_CO2e(graph, node, year, gwp):
            """
            Function for initializing all Emissions as tCO2e (instead of tCH4, tN2O, etc).
            This function assumes all of node's children have already been processed by this function.

            Parameters
            ----------
            graph : NetworkX.DiGraph
                A graph object containing the node of interest.

            node : str
                Name of the node to be initialized.

            year: str
                The string representing the current simulation year (e.g. "2005").

            gwp: dict
                The dictionary containing the GHGs (keys) and GWPs (values).

            Returns
            -------
            Nothing is returned, but `graph.nodes[node]` will be updated with the initialized Emissions.
            """

            # Emissions from a node with technologies
            if PARAM.technologies in graph.nodes[node][year]:
                techs = graph.nodes[node][year][PARAM.technologies]
                for tech in techs:
                    tech_data = techs[tech]
                    if PARAM.emissions in tech_data:
                        emission_data = tech_data[PARAM.emissions]
                        for ghg in emission_data:
                            for emission_type in emission_data[ghg]:
                                try:
                                    emission_data[ghg][emission_type][PARAM.year_value] *= gwp[ghg]
                                except KeyError:
                                    continue

            # Emissions from a node
            elif PARAM.emissions in graph.nodes[node][year]:
                emission_data = graph.nodes[node][year][PARAM.emissions]
                for ghg in emission_data:
                    for emission_type in emission_data[ghg]:
                        try:
                            emission_data[ghg][emission_type][PARAM.year_value] *= gwp[ghg]
                        except KeyError:
                            continue

        def init_load_factor(graph, node, year):
            """
            Initialize the load factor for nodes & technologies using inheritence from either the
            node's parent or the technology's node.

            Parameters
            ----------
            graph : NetworkX.DiGraph
                A graph object containing the node of interest.

            node : str
                Name of the node to be initialized.

            year: str
                The string representing the current simulation year (e.g. "2005").

            Returns
            -------
            Nothing. Will update graph.nodes[node][year] with the initialized value of `Load Factor`
            (if there is one).
            """
            if PARAM.multiplier_load_factor not in graph.nodes[node][year]:
                # Check if a load factor was defined at the node's structural parent (its first
                # parent). If so, use this load factor for the node.
                parents = list(graph.predecessors(node))
                if len(parents) > 0:
                    parent = parents[0]
                    if PARAM.multiplier_load_factor in graph.nodes[parent][year]:
                        val = graph.nodes[parent][year][PARAM.multiplier_load_factor][PARAM.year_value]
                        units = graph.nodes[parent][year][PARAM.multiplier_load_factor][PARAM.unit]
                        graph.nodes[node][year][PARAM.multiplier_load_factor] = construction.create_value_dict(val, unit=units, param_source='inheritance')

            if PARAM.multiplier_load_factor in graph.nodes[node][year]:
                # Ensure this load factor is recorded at each of the technologies within the node.
                if PARAM.technologies in graph.nodes[node][year]:
                    tech_data = graph.nodes[node][year][PARAM.technologies]
                    for tech in tech_data:
                        if PARAM.multiplier_load_factor not in tech_data[tech]:
                            val = graph.nodes[node][year][PARAM.multiplier_load_factor][PARAM.year_value]
                            units = graph.nodes[node][year][PARAM.multiplier_load_factor][PARAM.unit]
                            tech_data[tech][PARAM.multiplier_load_factor] = construction.create_value_dict(val, unit=units, param_source='inheritance')

        def init_market_shares(graph, node, year):
            """
            Function for initializing the market share values by setting New Market Share equal to Total Market Share (if provided exogenously) for a given node in a graph.

            Parameters
            ----------
            self :
                A graph object containing the node of interest.
            node : str
                Name of the node to be initialized.
            year: str
                The string representing the current simulation year (e.g. "2005").

            Returns
            -------
            Nothing is returned, but `graph.nodes[node]` will be updated with the initialized new and total market share values.
            """
            
            if PARAM.technologies in graph.nodes[node][year]:
                for tech in graph.nodes[node][year][PARAM.technologies]:
                    # Determine whether total market share is exogenous
                    ms_total, ms_total_source = self.get_param(PARAM.market_share_total, node, year, tech=tech, return_source=True)
                    # If exogenous, set new market share to total market share value
                    if ms_total_source == 'model':
                        # Check if new market share already exists
                        ms_new, ms_new_source = self.get_param(PARAM.market_share_new, node, year, tech=tech, return_source=True)

                        if ms_new is None or ms_new_source != 'model':
                            val_dict = construction.create_value_dict(ms_total, param_source='initialization')
                            self.set_param_internal(val_dict, PARAM.market_share_new, node, year, tech)

        def init_tax_emissions(graph, node, year):
            """
            Function for initializing the tax values (to multiply against emissions) for a given node in a graph. This
            function assumes all of node's parents have already had their tax emissions initialized.

            Parameters
            ----------
            graph : NetworkX.DiGraph
                A graph object containing the node of interest.
            node : str
                Name of the node to be initialized.

            year: str
                The string representing the current simulation year (e.g. "2005").

            Returns
            -------
            Nothing is returned, but `graph.nodes[node]` will be updated with the initialized tax emission values.
            """

            # Retrieve tax from the parents (if they exist)
            parents = list(graph.predecessors(node))
            parent_dict = {}
            if len(parents) > 0:
                parent = parents[0]
                if PARAM.tax in graph.nodes[parent][year]:
                    parent_dict = graph.nodes[parent][year][PARAM.tax]

            # Store away tax at current node to overwrite parent tax later
            node_dict = {}
            if PARAM.tax in graph.nodes[node][year]:
                node_dict = graph.nodes[node][year][PARAM.tax]

            # Make final dict where we prioritize keeping node_dict and only unique parent taxes
            final_tax = copy.deepcopy(node_dict)
            for ghg in parent_dict:
                if ghg not in final_tax:
                    final_tax[ghg] = {}
                for emission_type in parent_dict[ghg]:
                    if emission_type not in final_tax[ghg]:
                        final_tax[ghg][emission_type] = parent_dict[ghg][emission_type]

            if final_tax:
                graph.nodes[node][year][PARAM.tax] = final_tax

        def init_agg_emissions_cost(graph):
            # Reset the emissions_rate_cumul_cost at each node
            for n in self.graph.nodes():
                self.graph.nodes[n][year][PARAM.emissions_rate_cumul_cost] = construction.create_value_dict(EmissionsCost(), param_source='initialization')

        init_agg_emissions_cost(graph)

        traversals.top_down_traversal(graph,
                                       init_convert_to_CO2e,
                                       year,
                                       self.gwp)
        traversals.top_down_traversal(graph,
                                       init_load_factor,
                                       year)
        traversals.top_down_traversal(graph,
                                       init_market_shares,
                                       year)
        traversals.bottom_up_traversal(graph,
                                        init_supply_node_lcc,
                                        year)

    def iteration_initialization(self, year):
        # Reset the provided_quantities at each node
        for n in self.graph.nodes():
            self.graph.nodes[n][year][PARAM.provided_quantities] = construction.create_value_dict(ProvidedQuantity(), param_source='initialization')

    def _interpolate_parameter_values(self):
        """
        Interpolate each parameter in `interpolated_params` between the years it is given, at
        every node and technology (#619). See utils.parameter.interpolation.
        """
        # Models pickled before #619 have no interpolated_params; they never interpolated.
        interpolated_params = getattr(self, 'interpolated_params', frozenset())
        if not interpolated_params:
            return
        years = [str(y) for y in self._year_list]
        for node in self.graph.nodes:
            node_years = {y: self.graph.nodes[node][y] for y in years if y in self.graph.nodes[node]}
            techs = {tech for year_dict in node_years.values()
                     for tech in year_dict.get(PARAM.technologies) or {}}
            year_dicts = [node_years] + [
                {y: d[PARAM.technologies][tech] for y, d in node_years.items()
                 if tech in (d.get(PARAM.technologies) or {})}
                for tech in techs]
            for param in interpolated_params:
                for param_years in year_dicts:
                    interpolation.interpolate_parameter(param_years, param)

    def _inherit_parameter_values(self):
        def inherit_function(graph, node, year):
            for param in self.inheritable_params:
                try:
                    inheritance = graph.nodes[node][year][PARAM.inheritance][param][PARAM.year_value]
                except KeyError:
                    inheritance = True
                construction.inherit_parameter(self, graph, node, year, param, inheritance)

        for year in self.years:
            traversals.top_down_traversal(self.graph, inherit_function, year)

    def stock_allocation_and_retirement(self, sub_graph, node, year):
        """
        Provided to `graph_utils.top_down_traversal()` by `Model.run()` as the processing function
        for stock allocation and retirement.
        Parameters
        ----------
        sub_graph: any
            This is not used in this function, but is a required parameter for any function used by
            `graph_utils.top_down_traversal()`.

        node: str
            The name of the node (branch notation) where stock stock retirement and allocation will
            be performed.

        year: str
            The year to perform stock retirement and allocation.

        Returns
        -------
            Nothing is returned. `self` will be updated to reflect the results of stock retirement
            and new stock competitions.
        """
        comp_type = self.get_param(PARAM.competition_type, node).lower()

        if comp_type == PARAM.competition_compete:
            stock_allocation.all_tech_compete_allocation(self, node, year)
        else:
            stock_allocation.general_allocation(self, node, year)

    def _aggregate_requested_quantities(self, graph, node, year, **kwargs):
        """
        Calculates and records supply quantities attributable to a node in the specified year. Supply
        quantities can be attributed to a node in 3 ways:

        (1) via request/provide relationships - any supply quantity directly requested of the node
        (e.g. Lighting requests services directly from Electricity) and supply quantities that
        are indirectly requested, but can be attributed to the node (e.g. Housing requests
        Electricity via its request of Lighting).

        (2) via structural relationships - supply nodes pass indirect quantities to their structural
        parents, rather than request/provide parents. Additionally, root & region nodes collect
        quantities via their structural children, rather than their request/provide children.

        (3) via weighted aggregate relationships - if specified in the model description, nodes will
        aggregate quantities structurally. For example, if a market node has
        `aggregate_structural` turned on, any quantities (direct or in-direct) from the market
        children aggregate through structural parents (i.e. BC.Natural Gas) instead of the market
        which it has a request/provide relationship with (CAN.Natural Gas).

        This method was built to be used with the bottom-up traversal method, which ensures a node
        is only visited once all its children have been visited (except when needs to break a loop).
        """
        aggregation.aggregate_requested_quantities(self, node, year)

    def _aggregate_direct_emissions(self, graph, node, year, **kwargs):
        # Net Emissions
        aggregation.aggregate_direct_emissions(self, graph, node, year,
                                               rate_param=PARAM.emissions_rate_direct_net,
                                               total_param=PARAM.emissions_total_direct_net)
        # Avoided Emissions
        aggregation.aggregate_direct_emissions(self, graph, node, year,
                                               rate_param=PARAM.emissions_rate_direct_avoided,
                                               total_param=PARAM.emissions_total_direct_avoided)

        # Negative Emissions
        aggregation.aggregate_direct_emissions(self, graph, node, year,
                                               rate_param=PARAM.emissions_rate_direct_negative,
                                               total_param=PARAM.emissions_total_direct_negative)

        # Bio Emissions
        aggregation.aggregate_direct_emissions(self, graph, node, year,
                                               rate_param=PARAM.emissions_rate_direct_bio,
                                               total_param=PARAM.emissions_total_direct_bio)

        # Emissions Cost
        aggregation.aggregate_direct_emissions_cost(self, graph, node, year,
                                                    rate_param=PARAM.emissions_rate_direct_cost,
                                                    total_param=PARAM.emissions_total_direct_cost)

    def _aggregate_cumulative_emissions(self, graph, node, year, **kwargs):
        # Net Emissions
        aggregation.aggregate_cumulative_emissions(self, node, year,
            rate_param=PARAM.emissions_rate_cumul_net,
            total_param=PARAM.emissions_total_cumul_net)

        # Avoided Emissions
        aggregation.aggregate_cumulative_emissions(self, node, year,
            rate_param=PARAM.emissions_rate_cumul_avoided,
            total_param=PARAM.emissions_total_cumul_avoided)

        # Negative Emissions
        aggregation.aggregate_cumulative_emissions(self, node, year,
            rate_param=PARAM.emissions_rate_cumul_negative,
            total_param=PARAM.emissions_total_cumul_negative)

        # Bio Emissions
        aggregation.aggregate_cumulative_emissions(self, node, year,
            rate_param=PARAM.emissions_rate_cumul_bio,
            total_param=PARAM.emissions_total_cumul_bio)

        # Emissions Cost
        aggregation.aggregate_cumulative_emissions_cost(self, node, year,
            rate_param=PARAM.emissions_rate_cumul_cost,
            total_param=PARAM.emissions_total_cumul_cost)

    def _aggregate_distributed_supplies(self, graph, node, year, **kwargs):
        aggregation.aggregate_distributed_supplies(self, node, year)

    def get_parameter_default(self, parameter):
        return self.node_tech_defaults[parameter]

    def get_param(self, param, node, year=None, tech=None, context=None, sub_context=None,
                  target=None, return_source=False, return_unit=False, do_calc=False,
                  check_exist=False, dict_expected=False):
        """
        Gets a parameter's value from the model, given a specific context (node,
        year, tech, context, sub-context), calculating the parameter's value if
        needed.

        This will not re-calculate the parameter's value, but will only retrieve
        values which are already stored in the model or obtained via
        inheritance, default values, or estimation using the previous
        year's value. If return_source is True, this function will also,
        return how this value was originally obtained (e.g. via calculation)

        Parameters
        ----------
        param : str
            The name of the parameter whose value is being retrieved.
        node : str
            The name of the node (branch format) whose parameter you are
            interested in retrieving.
        year : str, optional
            The year which you are interested in. `year` is not required
            for parameters specified at the node level and which by definition
            cannot change year to year (e.g. competition type).
        tech : str, optional
            The name of the technology you are interested in. `tech` is not
            required for parameters that are specified at the node level.
            `tech` is required to get any parameter that is stored within a
            technology.
        context : str, optional
            Used when there is context available in the node. Analogous to the
            `context` column in the model description
        sub_context : str, optional
            Must be used only if context is given. Analogous to the
            `sub_context` column in the model description
        target : str, optional
            A target node name used to differentiate values for the same
            parameter across multiple service request lines. Applied as a dict
            key lookup after `context`/`sub_context`.
        return_source : bool, default=False
            Whether or not to return the method by which this value was
            originally obtained.
        do_calc : bool, default=False
            If False, the function will only retrieve the value using the
            current value in the model, inheritance, default, or the previous
            year's value. It will _not_ calculate the parameter value. If True,
            calculation is allowed.
        check_exist : bool, default=False
            Whether or not to check that the parameter exists as is given the
            context (without calculation, inheritance, or checking past years)
        dict_expected : bool, default=False
            Used to disable the warning get_param is returning a dict. Get_param
            should normally return a single value (float, str, etc.). If the
            user knows it expects a dict, then this flag is used.

        Returns
        -------
        any :
            The value of the specified `param` at `node`, given the provided
            `year` and `tech`.
        str :
            If return_source is `True`, returns a string indicating how the
            parameter's value was originally obtained {model, initialization,
            inheritance, calculation, default, or previous_year}.
        """

        param_val = param_query.get_param(self, param, node, year,
                                    tech=tech,
                                    context=context,
                                    sub_context=sub_context,
                                    target=target,
                                    return_source=return_source,
                                    return_unit=return_unit,
                                    do_calc=do_calc,
                                    check_exist=check_exist,
                                    dict_expected=dict_expected)

        return param_val

    def set_param(self, val, param, node, year=None, tech=None, context=None, sub_context=None,
                  save=True):
        """
        Sets a parameter's value, given a specific context (node, year, tech,
        context, sub-context). This is intended for when you are using this 
        function outside of model.run to make single changes to the model description.

        Parameters
        ----------
        val : any or list of any
            The new value(s) to be set at the specified `param` at `node`, 
            given the `year`, `tech`, `context`, and `sub_context`.
        param : str
            The name of the parameter whose value is being set.
        node : str
            The name of the node (branch format) whose parameter you are
            interested in set.
        year : str or list, optional
            The year(s) which you are interested in. `year` is not required for
            parameters specified at the node level and which by definition
            cannot change year to year (e.g. competition type)
        tech : str, optional
            The name of the technology you are interested in. `tech` is not
            required for parameters that are specified at the node level. 
            `tech` is required to get any parameter that is stored within a
            technology.
        context : str, optional
            Used when there is context available in the node. Analogous to the
            `context` column in the model description
        sub_context : str, optional
            Must be used only if context is given. Analogous to the
            `sub_context` column in the model description
        save : bool, optional
            This specifies whether the change should be saved in the change_log
            csv where True means the change will be saved and False means it
            will not be saved
        """

        param_val = setters.set_param(self, val, param, node, year,
                                    tech=tech,
                                    context=context,
                                    sub_context=sub_context,
                                    save=save)

        return param_val

    def set_param_internal(self, val, param, node, year=None, tech=None, context=None,
                           sub_context=None):
        """
        Sets a parameter's value, given a specific context (node, year, tech, 
        context, sub_context). This is used from within the model.run function
        and is not intended to make changes to the model description externally
        (see `set_param`).

        Parameters
        ----------
        val : dict
            The new value(s) to be set at the specified `param` at `node`, given
            the provided `year`, `tech`, `context`, and `sub_context`.
        param : str
            The name of the parameter whose value is being set.
        node : str
            The name of the node (branch format) whose parameter you are
            interested in set.
        year : str or list, optional
            The year(s) which you are interested in. `year` is not required for
            parameters specified at the node level and which by definition
            cannot change year to year (e.g. competition type).
        tech : str, optional
            The name of the technology you are interested in. `tech` is not
            required for parameters that are specified at the node level. `tech`
            is required to get any parameter that is stored within a technology.
        context : str, optional
            Used when there is context available in the node. Analogous to the
            `context` column in the model description
        sub_context : str, optional
            Must be used only if context is given. Analogous to the 
            `sub_context` column in the model description
        save : bool, optional
            This specifies whether the change should be saved in the
            change_log csv where True means the change will be saved and False
            means it will not be saved
        """

        param_val = setters.set_param_internal(self, val, param, node, year,
                                             tech=tech,
                                             context=context,
                                             sub_context=sub_context)

        return param_val

    def set_param_wildcard(self, val, param, node_regex, year, tech=None, context=None,
                           sub_context=None,
                           save=True):
        """
        Sets a parameter's value, for all contexts (node, year, tech, context, 
        sub_context) that satisfy/match the node_regex pattern

        Parameters
        ----------
        val : any
            The new value to be set at the specified `param` at `node`, given
            the provided `year`, `tech`, `context`, and `sub_context`.
        param : str
            The name of the parameter whose value is being set.
        node_regex : str
            The regex pattern of the node (branch format) whose parameter you
            are interested in matching.
        year : str, optional
            The year which you are interested in. `year` is not required for
            parameters specified at the node level and which by definition
            cannot change year to year (e.g. competition type). 
        tech : str, optional
            The name of the technology you are interested in. `tech` is not
            required for parameters that are specified at the node level. 
            `tech` is required to get any parameter that is stored within a
            technology.
        context : str, optional
            Used when there is context available in the node. Analogous to the
            `context` column in the model description
        sub_context : str, optional
            Must be used only if context is given. Analogous to the
            `sub_context` column in the model description
        save : bool, optional
            This specifies whether the change should be saved in the change_log
            csv where True means the change will be saved and False means it
            will not be saved
        """
        for node in self.graph.nodes:
            if re.search(node_regex, node) != None:
                self.set_param(val, param, node, year, tech, context, sub_context, save)

    def set_param_file(self, filepath):
        """
        Sets parameters' values, for all context (node, year, context, sub_context, and technology)
        from the provided CSV file. See Data_Changes_Tutorial_by_CSV.ipynb for detailed
        description of expected CSV file columns and values.

        Parameters
        ----------
        filepath : str
            This is the path to the CSV file containing all context and value change information
        """
        param_val = setters.set_param_file(self, filepath)

        return param_val

    def set_param_search(self, val, param, node, year=None, tech=None, context=None,
                         sub_context=None,
                         val_operator='==', create_missing=False, row_index=None):
        """
        Sets parameter values for all contexts (node, year, tech, context, sub_context),
        searching through all tech, context, and sub_context keys if necessary.

        Parameters
        ----------
        val : any
            The new value to be set at the specified `param` at `node`, given
            the provided `year`, `context, `sub_context`, and `tech`.
        param : str
            The name of the parameter whose value is being set.
        node : str
            The name of the node (branch format) whose parameter you are
            interested in matching.
        year : str, optional
            The year which you are interested in. `year` is not required for
            parameters specified at the node level and which by definition
            cannot change year to year (e.g. competition type).
        tech : str, optional
            The name of the technology you are interested in. `tech` is not
            required for parameters that are specified at the node level. `tech`
            is required to get any parameter that is stored within a technology.
            If tech is `.*`, all possible tech keys will be searched at the
            specified node, param, year, context, and sub_context.
        context : str, optional
            Used when there is context available in the node. Analogous to the 
            `context` column in the model description. If context is `.*`, all
            possible context keys will be searched at the specified node, param,
            year, sub_context, and tech.
        sub_context : str, optional
            Must be used only if context is given. Analogous to the
            `sub_context` column in the model description. If sub_context is
            `.*`, all possible sub_context keys will be searched at the
            specified node, param, year, context, and tech.
        create_missing : bool, optional
            Will create a new parameter in the model if it is missing. Defaults
            to False.
        val_operator : str, optional
            This specifies how the value should be set. The possible values are 
            `>=`, `<=` and `==`.
        row_index : int, optional
            The index of the current row of the CSV. This is used to print the
            row number in error messages.
        """

        param_val = setters.set_param_search(self, val, param, node, year,
                                           tech=tech,
                                           context=context,
                                           sub_context=sub_context,
                                           val_operator=val_operator,
                                           create_missing=create_missing,
                                           row_index=row_index)

        return param_val

    def create_param(self, val, param, node, year=None, tech=None, context=None, sub_context=None,
                     row_index=None, param_source=None, target=None):
        """
        Creates parameter in graph, for given context (node, year, tech,
        context, sub_context), and sets the value to val. Returns True if
        param was created successfully and False otherwise.

        Parameters
        ----------
        val : any
            The new value to be set at the specified `param` at `node`, given
            the provided `year`, `tech`, `context`, and `sub_context`.
        param : str
            The name of the parameter whose value is being set.
        node : str
            The name of the node (branch format) whose parameter you are
            interested in matching.
        year : str, optional
            The year which you are interested in. `year` is not required for
            parameters specified at the node level and which by definition
            cannot change year to year (e.g. competition type).
        tech : str, optional
            The name of the technology you are interested in. `tech` is not
            required for parameters that are specified at the node level.
            `tech` is required to get any parameter that is stored within a
            technology. If tech is `.*`, all possible tech keys will be searched
            at the specified node, param, year, context, and sub_context.
        context : str, optional
            Used when there is context available in the node. Analogous to the
            `context` column in the model description. If context is `.*`, all
            possible context keys will be searched at the specified node, param,
            year, sub_context, and tech.
        sub_context : str, optional
            Must be used only if context is given. Analogous to the 
            `sub_context` column in the model description. If sub_context is 
            `.*`, all possible sub_context keys will be searched at the 
            specified node, param, year, context, and tech.
        row_index : int, optional
            The index of the current row of the CSV. This is used to print the
            row number in error messages.
        """
        param_val = construction.create_param(self, val, param, node, year,
                                       tech=tech,
                                       context=context,
                                       sub_context=sub_context,
                                       target=target,
                                       row_index=row_index,
                                       param_source=param_source)

        return param_val

    def set_param_log(self, output_file=''):
        """
        Writes the saved change history to a CSV specified at `output_file` if provided.

        Parameters
        ----------
        output_file : str, optional
            The output file location where the change history CSV will be saved. If this is left blank,
            the file will be outputed at the current location with the name of the original model description
            and a timestamp in the filename.
        """
        if output_file == '':
            filename = self.model_description_file_prefix.split('/')[-1].split('.')[0]
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            output_file = f"./change_log_{filename}_{timestamp}.csv"
        self.change_history.to_csv(output_file, index=False)

    def save_model(self, model_file='', save_changes=True):
        """
        Saves the current model to a pickle file at `model_file` if specified

        Parameters
        ----------
        model_file : str, optional
            The model file location where the pickled model file will be saved. If this is left blank,
            the model will be saved at the current location with the name of the original model description
            and a timestamp in the filename.
        save_changes : bool, optional
            This specifies whether the changes will be written to CSV
        """
        if model_file != '' and not model_file.endswith('.pkl'):
            print('model_file must end with .pkl extension. No model was saved.')
        else:
            if model_file == '':
                filename = self.model_description_file_prefix.split('/')[-1].split('.')[0]
                timestamp = time.strftime("%Y%m%d-%H%M%S")
                model_file = f"model_{filename}_{timestamp}.pkl"
            with open(model_file, 'wb') as f:
                pickle.dump(self, f)
        if save_changes:
            self.set_param_log(output_file=f"change_log_{model_file}")

    def visualize_prices_change_over_time(
            self,
            out_file="supply_prices_over_years.png",
            show=False):
        """Creates a visualization of supply prices over time as a multi-line
        graph. A wrapper for the visualize.visualize_prices_change_over_time()
        function.

        Parameters
        ----------
        out_file : str, optional
            Filepath to the location where the visualization will be saved, by
            default "supply_prices_over_years.png".
        show : bool, optional
            If True, displays the generated figure, by default False
        """
        visualize.visualize_prices_change_over_time(
            self, out_file=out_file, show=show)

    def visualize_price_comparison_with_benchmark(
            self,
            benchmark_file='./benchmark/prices.csv',
            out_file='price_comparison_to_baseline.png',
            show=False):
        """Creates a visualization comparing prices with their benchmark values.
        A wrapper for the visualize.visualize_price_comparison_with_benchmark()
        function.

        Parameters
        ----------
        benchmark_file : str, optional
            The location of the CSV file containing benchmark values for each
            supply node, by default tests/data/benchmark_prices.csv.
        out_file : str, optional
            Filepath to the location where the visualization will be saved, by
            default price_comparison_to_baseline.png.
        show : bool, optional
            If True, displays the generated figure, by default False
        """
        visualize.visualize_price_comparison_with_benchmark(
            self, benchmark_file=benchmark_file, out_file=out_file, show=show)

def load_model(model_file):
    """
    Loads the model at `model_file`

    Parameters
    ----------
    model_file : str
        The model file location where the pickled model file is saved
    """
    f = open(model_file, 'rb')
    model = pickle.load(f)
    return model
