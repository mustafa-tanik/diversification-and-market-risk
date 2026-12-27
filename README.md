# Diversification and Market Risk in U.S. Equities

Mustafa Tanik

This project examines how portfolio size, capital concentration, and market exposure shape the risk of U.S. equity portfolios, and how precisely that exposure can be estimated. It uses monthly returns on 50 U.S.-listed stocks from January 2010 through November 2026.

**[Read the paper (PDF)](paper/Diversification_and_Market_Risk.pdf)**

## Research Overview

Portfolio theory implies that the variance of a large portfolio depends mainly on the covariances among its holdings. The paper asks three questions. How quickly is the benefit of adding stocks exhausted? Does concentration in a few large positions undo it? How precisely can the remaining market exposure be estimated?

The sample is drawn by stratified random sampling from five sectors and three S&P size indices. Nested portfolios of 5, 10, 25, and 50 stocks are formed in alphabetical order. Their variance is decomposed, equal and value weights are compared, return distributions are tested, and the beta of one stock is tracked through time.

## Main Findings

- **Most of the risk reduction occurs by 25 stocks:** Monthly volatility falls from 7.84% with 5 stocks to 5.10% with 25, and is 5.14% with 50. The small increase at the end is statistically indistinguishable from zero (p = 0.62).
- **Covariances dominate the variance of larger portfolios:** Individual variances account for 64.9% of portfolio variance with 5 stocks and 7.7% with 50. The average covariance implies a floor of 4.99% per month for this group of stocks.
- **Concentration does not necessarily raise volatility:** The 50-stock value-weighted portfolio has an effective size of about 11 stocks, yet its variance is 17% below that of the equal-weighted portfolio. Nearly all of the gap is matched by a lower market beta, 1.01 compared with 1.13.
- **Diversification does not remove common shocks:** Normality is rejected for the 50-stock portfolio, which lost 19.2% in March 2020. Without that month, normality is not rejected (p = 0.63).
- **Rolling betas are imprecise:** Betas for WESCO International (WCC) estimated over 12 months range from -1.02 to 4.34. Their standard deviation is 0.82. In simulations with a constant beta it averages 0.75, so the observed variation is not by itself evidence that beta changes.

## Selected Figures

**Portfolio size and volatility:** The dashed line shows the volatility implied by random selection from the 50 stocks.

<img src="figures/figure_1a_portfolio_volatility.png" alt="Monthly volatility of equal-weighted portfolios by number of stocks" width="430">

**Volatility and concentration under equal and value weights**, March 2011 through January 2026.

<img src="figures/figure_2a_weighting_volatility.png" alt="Volatility of equal- and value-weighted portfolios" width="410"> <img src="figures/figure_2b_effective_stocks.png" alt="Effective number of stocks in equal- and value-weighted portfolios" width="410">

**Expanding and 12-month rolling beta of WCC** with 95% confidence intervals.

<img src="figures/figure_4_beta_estimates.png" alt="Expanding and rolling market beta estimates for WCC" width="830">

## Methodology

- **Portfolios:** Equal-weighted portfolios are rebalanced monthly. Value weights use CRSP market capitalization at the end of the previous month. Concentration is measured by the Herfindahl-Hirschman Index and its inverse.
- **Variance decomposition:** Portfolio variance is divided into individual variances and pairwise covariances, and separately into market and residual components.
- **Random selection:** The alphabetical portfolios are compared with the expected variance under random selection and with 20,000 random draws of the same size.
- **Inference:** The tests include t-tests of mean returns with conventional and Newey-West standard errors, Jarque-Bera tests of normality, and Pitman-Morgan tests of equal variances for correlated portfolios.
- **Market model:** Returns of ten stocks, two drawn from each sector, are regressed on the S&P 500 return.
- **Rolling estimates:** Volatility and beta are estimated with expanding windows and 12-month rolling windows.
- **Constant-beta simulation:** Beta is held at its full-sample value and regression residuals are resampled in 5,000 histories.

## Data

| Source | Use | Access |
|---|---|---|
| Yahoo Finance | Adjusted monthly stock prices and the S&P 500 price index | Free download |
| CRSP through WRDS | Historical market capitalizations for value weights | Subscription |
| Wikipedia | S&P 500, S&P MidCap 400, and S&P SmallCap 600 constituents on December 26, 2026 | Public |

The return sample contains 203 months. The value-weighted comparison covers 179 months, from March 2011 through January 2026. Raw prices and CRSP data are not distributed. The frozen universe is in [`data/universe.csv`](data/universe.csv), and [`data/README.md`](data/README.md) describes the required files.

## Repository Structure

```
paper/       Final paper, LaTeX source, bibliography, and original figures
notebooks/   Replication notebook, organized by section of the analysis
src/         Data acquisition, analysis, simulation, figure, and validation code
figures/     Figures as PDF and PNG
tables/      Tables as CSV and a register of the numbers quoted in the text
data/        Frozen universe and data documentation
```

File names in `figures/` and `tables/` follow the numbering of the paper. Panels are marked with letters. `tables/reported_values.csv` lists the statistics quoted in the text by section, and the notebook compares each one with its computed value.

The files in `paper/figures/` keep the names used by the LaTeX source. They show the same data as the files in `figures/`, which are produced by the code in this repository and do not require LaTeX.

## Replication

The code was tested with Python 3.12 on Windows. The optional `wrds` package requires pandas 2.2, which does not support Python 3.14.

**1. Obtain the repository and create an environment**

Windows PowerShell:

```powershell
git clone https://github.com/<username>/diversification-and-market-risk.git
cd diversification-and-market-risk
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS or Linux:

```bash
git clone https://github.com/<username>/diversification-and-market-risk.git
cd diversification-and-market-risk
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**2. Download prices**

```
python src/data_acquisition.py
```

**3. Optional: download CRSP market capitalizations**

This step requires a WRDS account with access to CRSP. Without it, the notebook skips the value-weighted analysis and runs all other sections.

```
python -m pip install -r requirements-wrds.txt
python src/data_acquisition.py --crsp
```

**4. Run the notebook**

```
jupyter lab notebooks/diversification_and_market_risk.ipynb
```

To run it without opening a browser:

```
jupyter nbconvert --to notebook --execute --output-dir results notebooks/diversification_and_market_risk.ipynb
```

The notebook takes about one minute. It writes tables and figures to `results/` and compares them with the published versions. It does not overwrite `tables/` or `figures/`. The value-weighted section can also be disabled with `INCLUDE_VALUE_WEIGHTED = False`.

The universe, sample dates, and random seed (595) are fixed. Small differences from the published results can arise because Yahoo Finance revises adjusted prices.

**5. Optional: draw a new sample**

`python src/data_acquisition.py --refresh` applies the original sampling procedure to current index constituents and saves the result in a separate folder.

**6. Optional: compile the paper**

```
cd paper
latexmk -pdf -jobname=compiled Diversification_and_Market_Risk.tex
```

The separate job name writes `compiled.pdf` and leaves the published PDF unchanged.

## Limitations

- **Survivorship and look-ahead bias:** The stocks are current index members with nearly 17 years of continuous prices. Average returns are probably overstated and should not be read as returns that were available in advance.
- **Benchmark:** The S&P 500 price index excludes dividends, whereas stock returns include them. Regression intercepts are therefore overstated. Returns are not in excess of the risk-free rate.
- **Sample dependence:** The results depend on 50 stocks, five sectors, and one alphabetical ordering. The comparison with random portfolios indicates how much the ordering matters.
- **Inference:** Conventional standard errors for beta are probably too small. Rolling windows overlap, and the simulation has little power to detect moderate changes in beta.

## Acknowledgments

This research originated in Professor Tobias J. Moskowitz's Quantitative Investing course at the Yale School of Management and was subsequently developed further. The views and any errors are the author's own, and no endorsement by Professor Moskowitz or Yale University is implied.
