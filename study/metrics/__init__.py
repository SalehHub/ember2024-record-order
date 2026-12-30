"""Compare the results and draw the figures.

These modules run in this order.

evaluate           main comparison of matched and merged inputs
sensitivity        weekly orders, partial repairs and single weeks left out
operating_points   intervals that redraw the calibration weeks
routing            files that may arrive with or without annotations
overlap            repeated static vectors and malware families
observed_names     names that never appeared in training
margins            scores before the sigmoid
direct_scores      scores of the rebuilt sample
permutation        names exchanged between files of the same week and type
reporting          annotated files and pairs of models
comparisons        differences between models, with intervals
similar_files      selection rules without near-duplicates of earlier files
figures            figures drawn from the saved tables
placement_figure   where the change in alerts comes from

bounds, resampling, allocation, policy_ranges and placement hold shared functions.
"""
