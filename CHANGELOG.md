# Changelog

## 0.2.0

- `StatisticalTest` compared a gain over a best-of-budget search with differences of two single random draws, so it reported significance for sources that taught nothing. It now compares the transferred score with random scores on the target.
- A zero budget or NaN scores no longer panic; the result is "not known" (NaN score, `TransferClass::Unknown`, rank 0). `TransferClass` has this new variant.
- `relative_transfer_gain` and `transfer_ratio` are NaN when there is nothing to divide by, instead of 0 and 1.
- Very large seeds no longer overflow.
- The README no longer claims that transfer is always neutral, and its example compiles.
