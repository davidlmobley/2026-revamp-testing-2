# Compound A dose-response fit

I fit the compound A dose-response data (`ic50_compound_A.csv`) to a 4-parameter logistic model with the bottom plateau fixed at 0% (`python fit_ic50.py`; use `--free-bottom` to fit the bottom too), giving the plot in `figure1.png` and the parameters in `results.csv`.
