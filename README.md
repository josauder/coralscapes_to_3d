# CoralscapesV2 to 3D

Turn overlapping reef photos into a labeled point cloud with
[CoralscapesV2 SegFormer B5 (legacy 39 classes)](https://huggingface.co/EPFL-ECEO/segformer-b5-finetuned-coralscapesv2-1024-1024).

## Run

[Install uv](https://docs.astral.sh/uv/getting-started/installation/), download
and unzip this repository, then run from the project folder. Use your own photos
or [download the example reef photos](https://drive.google.com/drive/folders/1RyCoHPysVLTePbG4AVWc1VjT8el2suUJ?usp=sharing).

```sh
uv run --locked main.py --images "/path/to/reef photos"
```

The first run installs Python and COLMAP and downloads the model. Look in
`coralscapes-output/` for `point_cloud.ply` and `point_cloud.csv`.

GPU-enabled COLMAP produces a dense cloud. Other machines produce a sparse
cloud. On Windows, use the [CUDA build of COLMAP](https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip)
with `--colmap "C:\COLMAP\bin\colmap.exe"` for dense reconstruction.

## Cite

[CoralscapesV2 (ECCV 2026)](https://josauder.github.io/coralscapesv2/) · [BibTeX](CITATION.bib)
