# MATLAB Implementation of Multiblock ADMM

This repository provides a MATLAB implementation of the **multiblock alternating direction method of multipliers (ADMM)** algorithm from:

**Jan Harold Alcantara, Minh N. Dao, Akiko Takeda**, *Douglas–Rachford for multioperator comonotone inclusions with applications to multiblock optimization*, [[arXiv:2506.22928]](https://arxiv.org/abs/2506.22928).

## Overview
This implementation targets linearly constrained multiblock optimization problem, consisting of strongly convex and weakly convex functions. This repository contains the code for the implementation on a denoising problem.

## Miscellaneous
- Main experiments: **`exp1_admm_equal_vs_unequal.m`** and **`exp2_residuals_MSE.m`**. 
- A quick demo file is also included: **`demo_plot_recoveredsignals.m`**.  
