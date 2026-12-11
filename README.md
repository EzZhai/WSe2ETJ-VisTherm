# ETJ VisTherm

Code for visible-thermal sensing simulation and five-class wildfire-scene classification using an excitonic tunneling junction (ETJ). The model provides 196 candidate voltage channels. Method details are described in the manuscript and source code.

## System requirements

Tested on Windows 11 Pro (10.0.26300), Python 3.11.14, and an Intel Core i5-13420H CPU. Dependencies and tested versions are listed in [requirements.txt](requirements.txt); optional acquisition/geospatial dependencies are in [requirements-acquisition.txt](requirements-acquisition.txt). The demo needs no GPU or non-standard hardware.

## Installation

From this directory:

```shell
python -m pip install -r requirements.txt
```

Installation took approximately 2.5 minutes in a fresh environment on the tested computer, including downloads. For satellite acquisition/geospatial scripts, also install `requirements-acquisition.txt`.

## Demo

The bundled `demo/synthetic_inputs.npz` (about 1.5 MB) contains independently generated spectra and a simulated ETJ response, with no EnMAP observations. Run:

```shell
python demo/run_demo.py
```

Expected outputs in `outputs/demo/` include `prediction.png`, `metrics.json`, a fitted model and numerical arrays. The example classifies a 16 x 16 scene into five classes using ten of 196 channels. Reference results are in `demo/expected_results.json`. Runtime is approximately 8 seconds on the tested computer.

This small example uses LDA ranking instead of the full validation-based channel search and demonstrates functionality rather than manuscript performance. Regenerate its input using `python demo/run_demo.py --generate-only` (seed 4201).

## Using your data

Use [examples/scene_manifest.csv](examples/scene_manifest.csv) to specify paths to aligned 192-band reflectance/TOA cubes, RGB, reference labels and scene metadata XML. Prepare ancillary and response archives with `code/00_prepare_inputs.py`; use `--help` for arguments. For new scenes, update `metadata/split_manifest.json` and resample coordinates with `dataset --resample`.

```shell
python code/run_pipeline.py features scenes.csv ancillary.npz response.npz outputs/features
python code/run_pipeline.py dataset outputs/features/feature_manifest.csv outputs/dataset
python code/run_pipeline.py train outputs/dataset outputs/results --counts 10
python code/run_pipeline.py infer outputs/features/feature_manifest.csv outputs/results --channels 10
```

Individual scripts also provide `--help`.

## License and data

Code and generated demo inputs use the [BSD 3-Clause License](LICENSE). EnMAP observations are not bundled and must be obtained from the [official provider](https://www.enmap.org/data_access/) under its data license. The software's main operations are described in the manuscript Methods.
