# The technology database adapter

The technology database (brad-griffin/technology-database) is built in its own
repository and released as a zip. CIMS reads the release; it builds nothing and
tracks none of the database's files (repo split, 2026-12-22).

| Piece | What it does |
| - | - |
| `source/technology_database/fetch.py` | The `process_source_data` stage: unpacks the release pinned in `data/config/techdb-adapter/release.toml` into `data/processed/technology-database/`, checks its sha256 and version, then checks the node map. |
| `utils/techdb_export.py` | Technology rows for every competition in a hierarchy-built sector (light industrial, mining, coal mining). |
| `utils/techdb_steam.py` | The six steam sectors' technologies, fuel variants, CHP, and historical shares. |
| `data/config/techdb-adapter/carrier-map.csv` | Each database carrier to a CIMS fuel node. |
| `data/config/techdb-adapter/service_cims-node.csv` | Each database service to its CIMS node (one to one at the split). |
| `data/config/model-structure/cims-hierarchy.csv` | The CIMS hierarchy: CIMS's own definitive list of nodes. |

## Releases

- **Pin.** `release.toml` holds the version and the zip's sha256 (from the `.sha256`
  file `techdb release` writes beside it), and later the FRDR DOI.
- **Where the zip is.** `TECHDB_RELEASE_ZIP`, else `zip` in the untracked
  `release.local.toml` beside the pin. Releases are not on FRDR yet.
- **Development.** `TECHDB_RELEASE_DIR` makes the adapter read a folder as it is, such
  as `C:/_dev/tech_data/data/processed`, with no fetch. Pin a release before writing
  calibration outputs.
- **New release.** Build and release in tech_data, set the new version and sha256 in
  `release.toml`, run the fetch stage, and rerun the sectors that read the database.

## The node map

The database's services are its own (its `service-hierarchy.csv`); CIMS keeps its
hierarchy here. `techdb_export._tables` translates every node in the release to its
CIMS node as it loads and stops on one with no mapping. A service pattern with `*`
maps when every service it matches maps to itself. `check_mapping()` lists every gap:
CIMS nodes with no service, services with no CIMS node, and unmapped request nodes.
When either hierarchy changes, edit the map; shares other than 1 are not supported yet.

## Node units

Where the database restates an archetype at a node (light-industrial heat per GJ of
process heat, ruling E2; machine-drive systems per useful output), the release's
`archetype-service-unit.csv` gives the factor and how it was found. The adapter divides
the archetype's per-unit values by it and multiplies its annual output by it.

## From the database to CIMS model files

(Moved from the database's design.md, section 10.)

| Database | CIMS YAML |
| - | - |
| `capex` (with `cost-basis`); on a host-with-capture variant its `host-plant` part, plus any `ccs-addon-extra.csv` cost | `fcc` |
| `opex-fixed` (+ `opex-variable` x annual output); on a host-with-capture variant the `host-plant` parts | `fom`, `vom` |
| a host-with-capture variant's CO2 to capture | `service-request` to the CCS node |
| `lifetime` | `lifetime` |
| `annual-output` | `output` |
| `efficiency`, or input flows (on a host-with-capture variant, the host plant's, plus any `ccs-addon-extra.csv` energy) | `service-request`, one per carrier |
| `feedstock-consumption` by carrier | `service-request`, one per carrier |
| `records/reference/service-request.csv` (`output/archetype-service-request.csv`) | `service-request` to the named node, including zero and negative requests |
| `emissions-*` | `emissions`, `emissions-biomass`, `emissions-removal` |
| `trl` → rule above | `available` |
| constraint shares | `market-share-new-max`, `market-share-new-min`, `market-share-total` |

Field names for the YAML files are in tech_data `cims/service-technology-map/README.md`.
