# ORBITA - Project Vision

__Working title__: ORBITA (ORBital and Interference Toolkit for Analysis)
__Working expansion__: Orbital Analysis and Radio Compatibility
__Status__: Early concept and planning
__Purpose__: Internal project compass


## 1. Vision
ORBITA aims to become an open-source scientific software framework for analysing satellite orbits, radio frequency interactions and spectrum compatibility between satellite systems.

Rather than building a single-purpose caculator, ORBITA should provide reusable scientific building blocks that can support multiple compatibility studies, orbital configurations and ITU-R recommendations.


## 2. Problems aiming to solve
Satellite compatibility studies can require several capabilites that work together
    - Orrbital propagation through state calculations
    - Coordinate frames, time systems and observation geometry
    - Satellite and terrestrial antenna models
    - Radio frequency propagation and interference calculations
    - Aggregate interference and equivalent power flux density (EPFD) analysis
    - Implementation of applicable ITU-R recommendations
    - Reproducible study configurations, results and validation

ORBITA aims to provide a modular framework in which these components can work together while remaining independently reusable.


## Core goals

**Goal A: Build reliable orbital foundations**
Provide reusable tools for satellite state propagation, orbital geometry, coordinate transformations, time handling and relevant visiblity calculations.

Where appropriate, evaluate established libraries. However, considerations are taken to situations where it is not possible to use external libraries. Therefore, ORBITA aims to be as self-sufficient as possible within reasonable measures.

**Goal B: Build a reusable radio-analysis framework**
Develop components for antenna patterns, frequency dependent parameters, propagation assumptions, link calculations and interference analysis.

**Goal C: Implement ITU-R recommendations transparently**
Develop implementations of selected ITU-R recommendations.

**Goal E: Support future extensions**
The architecture should accomodate additional recommendations, interference scenarios, constellation types and anlaysis methods without requiring the entire codebase to be rewritten.


## Project status

ORBITA is currently in the planning and early development stage.

Planned capabilities are not necessarily implemented. Numerical results should not be treated as validated or suitable for regulatory submissions until the relevant implementation, testing, and validation work has been completed and documented.


## Guiding statement

Build a transparent, reusable, and testable foundation for satellite orbital analysis and radio compatibility studies — starting with a narrow, verifiable use case and expanding only when the scientific and engineering foundations are sound.