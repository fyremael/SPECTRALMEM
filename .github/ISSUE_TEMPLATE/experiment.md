---
name: Experiment
description: Propose or report a SPECTRALMEM experiment
title: "[experiment] "
labels: [experiment]
body:
  - type: textarea
    id: claim
    attributes:
      label: Claim under test
      description: What should become true if the experiment works?
    validations:
      required: true
  - type: textarea
    id: setup
    attributes:
      label: Setup
      description: Dataset, model, rank, layers, gap settings, seed.
    validations:
      required: true
  - type: textarea
    id: metrics
    attributes:
      label: Metrics
      description: Recall, retain, gap, overlap, damping, relearning work.
    validations:
      required: true
  - type: textarea
    id: outcome
    attributes:
      label: Outcome
      description: Results or expected result.
