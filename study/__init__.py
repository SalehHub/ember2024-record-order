"""Reproduce the EMBER2024 experiments using public feature records.

data      build the model inputs and check the order of the records
models    train the classifiers
metrics   compare the results and draw the figures

common.py holds the paths and the row order that all modules share. Start with
its load_index function. experiments.py runs the modules in order.

fetch.py downloads the data. one_bit.py and affected.py are smaller checks that
can run on their own.
"""
