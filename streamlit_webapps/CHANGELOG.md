# Changelog

Notable changes to the Linear Programming Learning Environment are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project adopts [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Introduced this changelog to record notable changes by version.

## [0.1.0]

Initial development baseline; not a production release.

### Added

- Three learning methods: graphical linear programming, algebraic simplex and combined graphical simplex.
- Reusable problem models, input validation, example problems and configurable decision-variable names.
- Two-dimensional feasible-region, constraint, vertex and objective-line visualisations.
- Educational two-phase simplex solver for maximisation and minimisation, with inequality and equality constraints and non-negative decision variables.
- Dantzig and Bland pivot rules, iteration history, degeneracy reporting and solver status reporting.
- Independent numerical verification using SciPy and analysis of alternative optima.
- Interactive tableau navigation, demonstration and practice modes, pivot-choice feedback and LaTeX row-operation explanations.
- Shared application state, solver-result caching, display preferences and reset controls.
- Home page, reusable result panels, diagnostics and light/dark plot and tableau palettes.
- Automated tests for mathematical computations, visualisation helpers and Streamlit components.
- Central project metadata and pytest configuration in `pyproject.toml`.
- Source-tree metadata reader and application version display in the sidebar, home page and diagnostics.
- Separate runtime and development requirements and a pinned runtime dependency snapshot.

### Changed

- Consolidated page layout, input controls, formatting, visual styles and result presentation into reusable modules.
- Distinguished the internal simplex objective Q from the original objective Z and the Phase I auxiliary objective W.
- Established Python 3.14.3 on Windows as the validated reference environment, with separate development and runtime virtual environments.

### Known limitations

- Graphical methods require exactly two decision variables.
- Alternative-optimum analysis may be inconclusive for degenerate bases.
- Practice-mode pivot feedback does not branch into a new solver history.
- The runtime dependency snapshot has been validated on Windows; Linux deployment and other Python versions have not yet been validated.
- Version 0.1.0 remains a development baseline pending final acceptance and deployment.
