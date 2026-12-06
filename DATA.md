# Data card

## File

- File: `cardekho_imputated.csv`
- Source rows: 15,411
- Columns: 14 including the export index; 13 study fields after treating the first column as the index.
- SHA-256: `72481e7f9dbe00166742504d68fa5be466a0f271271c536316e1bf1af96a38b0`
- Source: [CarDekho Used Car Dataset by Manish Kumar on Kaggle](https://www.kaggle.com/datasets/manishkr1754/cardekho-used-car-data). The row count and columns match this listing; the original download and any upstream imputation steps are not documented here.
- Dataset license: Not independently verified. The repository's MIT license covers its code and original documentation, not rights in this third-party dataset.

## Columns

`Unnamed: 0` (export index), `car_name`, `brand`, `model`, `vehicle_age`, `km_driven`, `seller_type`, `fuel_type`, `transmission_type`, `mileage`, `engine`, `max_power`, `seats`, `selling_price`.

## Known limitations and defects

- The input was imputed upstream; the imputation method is unknown.
- There are no dates, so the listings cannot establish current market prices or time-based depreciation.
- Currency is assumed to be INR; this assumption is not verified by the file.
- After exact duplicate removal, 15,244 distinct rows remain. The cleaned data includes four zero-age rows, two records with zero seats, and two odometer values above one million kilometres.
- The export index does not establish vehicle identity. Grouping uses a relisting proxy described in `run_log.md`.
