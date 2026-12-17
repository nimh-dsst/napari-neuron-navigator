# napari-neuron-navigator

A napari plugin for navigating, visualizing, and analyzing neuronal morphology
data from SWC and Parquet files.

[![Tests](https://github.com/nimh-dsst/napari-neuron-navigator/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/nimh-dsst/napari-neuron-navigator/actions/workflows/test.yml)
[![Documentation](https://github.com/nimh-dsst/napari-neuron-navigator/actions/workflows/docs.yml/badge.svg?branch=main)](https://github.com/nimh-dsst/napari-neuron-navigator/actions/workflows/docs.yml)

[Documentation](https://nimh-dsst.github.io/napari-neuron-navigator/) ·
[PDF](https://nimh-dsst.github.io/napari-neuron-navigator/napari-neuron-navigator.pdf)

## Isocortex dataset

The isocortex dataset is available on Zenodo:
[DOI: 10.5281/zenodo.24303220](https://doi.org/10.5281/zenodo.24303220).

## Prerequisites

Install [Pixi](https://pixi.sh/latest/#installation) and
[Git](https://git-scm.com/downloads). The project supports Windows, macOS on
Apple Silicon, and Linux.

Pixi manages Python 3.13, napari 0.9.x, PyQt6/WebEngine, and the project's
dependencies using the repository lock file. The macOS environment requires
macOS 14 or newer on Apple Silicon.

Compound queries automatically create saved neuron sets. Recall keeps current
annotations; historical regeneration explicitly restores older annotations.
This release uses a new project format and rejects older project folders.
See [validation and platform coverage](COMPOUND_QUERY_VALIDATION.md).

## Installation

Clone the repository and enter its directory:

```bash
git clone https://github.com/nimh-dsst/napari-neuron-navigator.git
cd napari-neuron-navigator
```

Build and install the package in editable mode:

```bash
pixi run build
```

Editable mode allows you to make changes without reinstalling.

## Running

Launch napari with the plugin installed:

```bash
pixi run napari
```

This command automatically builds the package if needed before launching napari.

See the [documentation](https://nimh-dsst.github.io/napari-neuron-navigator/)
for workflows, debug logging, testing, compatibility, and attributions.

## AI Usage Statement

U.S. Department of Health and Human Services (HHS) ChatGPT models 5.5,
5.6 Sol, 6 Astra, and 6.1 Sol (Extra High Thinking), as well as Claude Opus 4.8, were used
for software-development assistance. All AI-assisted content was reviewed and
validated by the authors.
