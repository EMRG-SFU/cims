"""
Run every energy-price script that turns source files into data/extracted/, for adding a new year.

Runs, in order: extract_hydro_quebec, extract_cimt, extract_nrcan_rack_prices, build_fuel_tax_rates. The three
extract scripts only add what extracted/ doesn't have yet and write nothing when there are no new source files,
so running them all is safe. build_fuel_tax_rates rewrites its file from the rates typed into it. A script that
fails is reported and the others still run. Not part of process_source_data: run price_projection afterwards.

    uv run python -m CIMS.data_processing.source.energy_prices.extract_all
"""
import runpy
import sys
import traceback

PACKAGE = 'CIMS.data_processing.source.energy_prices'
SCRIPTS = ['extract_hydro_quebec', 'extract_cimt', 'extract_nrcan_rack_prices', 'build_fuel_tax_rates']


def main():
    failed = []
    for name in SCRIPTS:
        print(f'\n=== {name}', flush=True)
        argv = sys.argv
        sys.argv = [name]          # each script parses its own (empty) arguments
        try:
            runpy.run_module(f'{PACKAGE}.{name}', run_name='__main__')
        except ModuleNotFoundError as e:
            print(f'  FAILED: {e}' + (' (run `uv sync --extra extraction`)' if 'pdfplumber' in str(e) else ''))
            failed.append(name)
        except Exception:
            traceback.print_exc()
            failed.append(name)
        finally:
            sys.argv = argv
    print('\nAll extraction scripts ran.' if not failed else f'\nFailed: {", ".join(failed)}')
    print('Next: run price_projection (or process_source_data).')


if __name__ == '__main__':
    main()
