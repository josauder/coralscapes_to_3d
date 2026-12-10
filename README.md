# CoralscapesV2 to 3D

Turn overlapping reef photos into a 3D point cloud colored by the legacy 39-class
[CoralscapesV2 DINOv3 ViT-L model](https://huggingface.co/EPFL-ECEO/coralscapesv2-dinov3-vitl-lora-dpt).

## Quick start

1. On GitHub, select **Code → Download ZIP** and unzip the project. Install
   [uv](https://docs.astral.sh/uv/getting-started/installation/), then open a
   terminal in the unzipped project folder. The project installs Python 3.12,
   PyTorch, and the [official PyCOLMAP wheels](https://colmap.github.io/pycolmap/index.html)
   automatically. GLOMAP is included in COLMAP's global mapper.
2. Sign into Hugging Face and request access to the
   [DINOv3 ViT-L encoder](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m).
   Once access is granted, run the command below and choose **Log in with
   your browser**. You can also paste a [read token](https://huggingface.co/settings/tokens)
   from the same account. You only need to do this once.

   ```sh
   uv run --locked hf auth login
   ```

3. Put your photos in one folder, or try the
   [example reef photos](https://drive.google.com/drive/folders/1RyCoHPysVLTePbG4AVWc1VjT8el2suUJ?usp=sharing).
   Start with sharp, well-lit photos with a lot of overlap between views. Replace
   the quoted path with your photo folder and keep the quotes.

   ```sh
   uv run --locked main.py --images "/path/to/reef photos"
   ```

   The first run downloads the model files, about 2.5 GB, and caches them for
   later runs. The terminal prints the location of the finished cloud under
   `coralscapes-output/`. Open `point_cloud.ply` in
   [CloudCompare](https://www.cloudcompare.org/) or [MeshLab](https://www.meshlab.net/).
   The companion `point_cloud.csv` has original RGB, semantic and blended
   colors, and a CoralscapesV2 class ID and name for each point.

## Dense and sparse point clouds

The quick start targets Apple Silicon Macs running macOS 14 or later, x64
Windows, and x64 Linux with glibc 2.28 or later. The default picks dense
reconstruction when GPU-enabled COLMAP is available. Otherwise it labels the
sparser set of 3D points that COLMAP can triangulate from matching features.

- **Linux with a compatible NVIDIA GPU.** The included CUDA 12 PyCOLMAP wheel
  supplies dense stereo. Install a driver that supports CUDA 12.8, then use the
  quick-start command.
- **Windows with a compatible NVIDIA GPU.** For a dense cloud, unzip the
  [official CUDA build of COLMAP](https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip).
  Pass the path to its `colmap.exe` with `--colmap` if it is outside your PATH.
  For example, in PowerShell:

  ```powershell
  uv run --locked main.py --images "C:\Reef photos" --mode dense --colmap "C:\COLMAP\bin\colmap.exe"
  ```

- **Macs and computers without a supported GPU.** The default builds a sparse
  cloud. Add `--mode sparse` on any platform to choose it explicitly, or
  `--mode dense` to require dense reconstruction.

Use `--workspace "path/to/new output folder"` to choose where to save the
result. You can also re-label an existing COLMAP dense workspace that contains
`images/`, `sparse/`, and geometric depth maps under `stereo/depth_maps/`:

```sh
uv run --locked main.py --dense-workspace "/path/to/existing/dense"
```

The class names and colors come from the
[official legacy palette](https://huggingface.co/EPFL-ECEO/coralscapesv2-dinov3-vitl-lora-dpt#classes-and-colors).
The projection omits fish, people, background, and unlabeled points.

## Citation

Please cite [CoralscapesV2](https://josauder.github.io/coralscapesv2/) if you
use this project in your work.

```bibtex
@inproceedings{sauder2026coralscapesv2,
  title={CoralscapesV2: Panoptic and Fine-Grained Visual Scene Understanding in Coral Reefs},
  author={Sauder, Jonathan and Ruckli, Thomas and Strodomskyt{\.e}, Gabriel{\.e}
    and Abdallah, Ibrahim Souleiman and Abdi, Rahma Hassan and Awaleh, Djama Goumaneh
    and Farah, Mohamed Houssein and Nour, Moustapha and Saad, Osama Sharhubil
    and Altaib, Mustafa Mohammed Khalafallah and Kteifan, Maysoon and Alsoqi, Farah
    and Zgool, Eyad and Al-Omari, Jafar and Gebreluel, Temesgen Gebremeskel
    and Abdulkerim, Zekaria Zekeria and Ghirmay, Meron and Beraki, Teklehaimanot
    and Tuia, Devis and Banc-Prandi, Guilhem},
  booktitle={Proceedings of the European Conference on Computer Vision (ECCV) Workshop on Marine Vision},
  year={2026}
}
```
