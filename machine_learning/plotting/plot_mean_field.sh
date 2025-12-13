#!/bin/bash

python3 plot_mean_field.py \
    --phase-dir ../dataset_phase_images \
    --sim-name sim_001 \
    --timestep 10 \
    --num-measurements 100 \
    --sparse-method grid \
    --output figures/mean_field_phase_field.png

