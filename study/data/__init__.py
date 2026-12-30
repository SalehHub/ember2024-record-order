"""Build the model inputs and check the order of the records.

These modules run in this order.

prepare             turn the raw records into feature vectors and metadata
audit               count annotations in each copy and mark repeated hashes
repeat_check        check that the repeated hashes have the same inputs
tokenize_views      build the matrix of annotation names and index.npz
compare_versions    compare the two EMBER2024 releases
report_benchmarks   score the published EMBER2024 models
scan_ties           count equal scan dates within pairs
direct_input        rebuild a sample of inputs by a second path

pairs.py joins the two copies of a file. cross_dataset_audit.py checks other datasets.
"""
