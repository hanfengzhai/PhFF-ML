# Phase-Field Fracture Modeling of Geo-Materials

> **Author:** Hanfeng Zhai  
> **Affiliation:** *Department of Mechanical Engineering, Stanford University*  
> **Email:** `hzhai@stanford.edu`

---

This repository provides an implementation of phase-field fracture mechanics for geo-materials using the FEniCS finite element framework. The formulation is based on the approach presented in [PHASE FIELD FRACTURE IMPLEMENTATION IN FENICS](https://www.empaneda.com/codes/#:~:text=PHASE%20FIELD%20FRACTURE%20IMPLEMENTATION,(.zip%20file)) by Martínez-Pañeda et al., and further extended to simulate complex fracture patterns in digital rocks.

## Overview

- **Phase-field fracture modeling:** Captures both crack initiation and propagation using a variational formulation.
- **FEniCS-based simulation:** Leverages the powerful FEniCS Project for finite element analysis and meshing.
- **Demo Cases:** Includes several `demo_*` scripts to showcase different fracture scenarios (e.g., slit cracks, spherical holes).
- **Parameter Flexibility:** Easily adjust material properties, fracture energy, length scale, and precrack geometry via command-line arguments.
- **Visualization Tools:** Comes with utilities to visualize the phase field, digital rock microstructure, and force-displacement responses.

## Getting Started

1. **Installation:**  
   Ensure you have FEniCS, mshr, NumPy, Matplotlib, and other dependencies installed. For example, using conda:
   ```bash
   conda install -c conda-forge fenics mshr numpy matplotlib


## References

> * FEniCS Project: https://fenicsproject.org/  
> * Martínez-Pañeda, E., et al. [Phase Field Fracture Implementation in FEniCS](https://www.empaneda.com/codes/#:~:text=PHASE%20FIELD%20FRACTURE%20IMPLEMENTATION,(.zip%20file))
