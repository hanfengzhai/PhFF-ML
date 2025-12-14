# Phase-Field Fracture Modeling using Machine Learning

---

This repository provides an implementation of phase-field fracture mechanics for geo-materials using the FEniCS finite element framework. The formulation is based on the approach by [Hirshikesh et al.](https://doi.org/10.1016/j.compositesb.2019.04.003), and further extended to simulate complex fracture patterns in digital rocks & geomaterials.

# Key question to be answered:
Given a final fractured porous media and some measurements of the displacements on the boundaries, what could be the loading path and fracturing process?

## Overview

- **Phase-field fracture modeling:** Captures both crack initiation and propagation using a variational formulation.
- **FEniCS-based simulation:** Leverages the powerful FEniCS Project for finite element analysis and meshing.
- **Demo Cases:** Includes several `demo_*` scripts to showcase different fracture scenarios (e.g., slit cracks, spherical holes).
- **Parameter Flexibility:** Easily adjust material properties, fracture energy, length scale, and precrack geometry via command-line arguments.
- **Visualization Tools:** Comes with utilities to visualize the phase field, digital rock microstructure, and force-displacement responses.

## TODO:
* 1. implement multi-material calculation for geomaterials in 2D
* 2. extend the fracture simulations to 3D
* 3. create the linear elasticity code for calculating the shear and bulk modulus of the overall rock in a homogenized sense.
* 4. create a case to examine the gassman theory of digital rocks for fluid saturation
* 5. create a case to calculate the permeability of the overall digital rocks
* 6. create a case for calculating Vp & Vs to estimate effects of anisotropy
* 7. create a case for numerical analysis -> effects of mesh size & orders

## Getting Started

1. **Installation:**  
   Ensure you have FEniCS, mshr, NumPy, Matplotlib, and other dependencies installed. For example, using conda:
   ```bash
   conda install -c conda-forge fenics mshr numpy matplotlib


## Contact

> **Author:** Hanfeng Zhai  
> **Affiliation:** Department of Mechanical Engineering, Stanford University  
> **Email:** `hzhai@stanford.edu`  

## References

> * FEniCS Project: https://fenicsproject.org/  
> * Martínez-Pañeda, E., et al. [Phase Field Fracture Implementation in FEniCS](https://www.empaneda.com/codes/#:~:text=PHASE%20FIELD%20FRACTURE%20IMPLEMENTATION,(.zip%20file))
