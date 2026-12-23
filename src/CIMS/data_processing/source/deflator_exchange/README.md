# Currency deflator and exchange rate tables

The builder is the shared [deflator-exchange](https://github.com/EMRG-SFU/deflator-exchange)
package, installed with the `data-processing` and `technology-database` extras.
Its README explains the tables, the sources, and the conversion order (deflate,
then exchange).

[`deflator_exchange.py`](deflator_exchange.py) here runs it on CIMS's folders:
the raw downloads in `data/extracted/currency/` become
`data/processed/currency/currency-deflator.csv` and `currency-exchange.csv`.
Neither is committed. Run it before the rest of the pipeline
(`process_source_data.py` does this):

```
python -m CIMS.data_processing.source.deflator_exchange.deflator_exchange
```

CIMS's `CurrencyConverter` reads both tables, for the model's optional currency
conversion and for the data pipeline (`CIMS.data_processing.utils.currency`).
