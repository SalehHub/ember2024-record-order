"""Train the classifiers.

These modules run in this order.

fit               one-bit rule, logistic regression and LightGBM
count_control     LightGBM with annotation counts
annotated         LightGBM on annotated files only
neural            MLPs under each copy rule
neural_controls   MLPs with counts, on all files and on annotated files only
"""
