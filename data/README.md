# Data

This directory contains the datasets used in the empirical analysis of cross-asset limit order book (LOB) dynamics.

## Directory Structure

- `raw/`: Original datasets obtained from external data providers. These files are preserved without modification.
- `interim/`: Intermediate datasets generated during data cleaning, validation, transformation, and preparation.
- `processed/`: Final datasets prepared for exploratory analysis, dependence analysis, and model estimation.
- `external/`: Supplementary datasets obtained from external sources.

## Data Source

The initial empirical dataset consists of Limit Order Book data obtained from LOBSTER for:

- Microsoft Corporation (MSFT)
- Intel Corporation (INTC)

The current sample covers June 21, 2012.

## Data Processing

The data processing workflow follows these general stages:

1. Acquisition and storage of the original LOBSTER files.
2. Data validation and consistency checks.
3. Construction of order book depth variables at different levels.
4. Generation of derived liquidity measures and other explanatory variables.
5. Resampling and preparation of synchronized time series for cross-asset analysis.

## Data Access and Reproducibility

Raw and processed datasets are not committed to this repository by default. Their availability and redistribution are subject to the applicable data-provider terms.

The code required to load and process the data will be maintained separately in the project's source code.
