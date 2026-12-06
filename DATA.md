# Data card

## File

- File: `cardekho_imputated.csv`
- Source rows: 15,411
- Columns: 14 including the export index; 13 study fields after treating the first column as the index.
- SHA-256: `72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0`
- Source: TODO
- License: TODO

## Columns

`Unnamed: 0` (export index), `car_name`, `brand`, `model`, `vehicle_age`, `km_driven`, `seller_type`, `fuel_type`, `transmission_type`, `mileage`, `engine`, `max_power`, `seats`, `selling_price`.

## Known limitations and defects

- The input was imputed upstream; the imputation method is unknown.
- There are no dates, so the listings cannot establish current market prices or time-based depreciation.
- Currency is assumed to be INR; this assumption is not verified by the file.
- After exact duplicate removal, 15,244 distinct rows remain. The cleaned data includes four zero-age rows, two records with zero seats, and two odometer values above one million kilometres.
- The export index does not establish vehicle identity. Grouping uses a relisting proxy described in `run_log.md`.
