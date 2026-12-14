# MORE: Multi-modality Trustworthy Fuzzy Learning for Cancer Prognosis Estimation

This repository provides a MATLAB demonstration of **MORE**, the method introduced in the paper **“Multi-modality Trustworthy Fuzzy Learning for Prognosis Estimation of Human Cancer.”**

> **Note:** The current `MAIN.m` uses randomly generated data to demonstrate the program entry point and input format. To reproduce experiments, replace the example data with preprocessed real-world multi-modality data and tune the parameters for the target task.

## Repository Structure

```text
.
|-- MAIN.m
`-- nnnd_constraint/
    |-- sequence_bottomup.c
    |-- sequence.h
    `-- sequence_bottomup.mexw64
```

- `MAIN.m`: Main script and demonstration entry point. It covers input construction, time discretization, variable initialization, alternating optimization, and prediction.
- `nnnd_constraint/`: Projects event-rate sequences onto the non-negative and monotonic constraint set. A precompiled MEX binary for 64-bit Windows is included.

## Input Format

Let `N` be the number of samples and `M` the number of modalities:

| Variable   | Shape       | Description                                                         |
| ---------- | ----------- | ------------------------------------------------------------------- |
| `X{i}`   | `N x d_i` | Data matrix of the `i`-th modality                                |
| `T`      | `N x 1`   | Observed time for each sample                                       |
| `Status` | `N x 1`   | Event indicator:`1` for an observed event and `0` for censoring |

All modalities must contain the same samples in the same order. The demonstration uses three modalities and divides the maximum observed time into `Y_num` discrete intervals.
