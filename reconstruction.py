"""Run the COLMAP stages through its Python wheels."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pycolmap


def dense_backend(use_cuda, colmap=None):
    """Return the bundled CUDA backend or a GPU-enabled COLMAP executable."""
    if colmap is None and use_cuda:
        return "pycolmap"

    executable = colmap or shutil.which("colmap")
    if executable:
        result = subprocess.run([str(executable), "-h"], capture_output=True, text=True)
        build = (result.stdout + result.stderr).splitlines()
        if build and any(flag in build[0] for flag in ("with CUDA", "with GPU support")):
            return executable
    if colmap is not None:
        raise RuntimeError(f"{colmap} needs to be a GPU-enabled COLMAP executable.")
    return None


def reconstruct(images, workspace, image_names, use_cuda):
    database = workspace / "database.db"
    sparse = workspace / "sparse"
    if database.exists() or (workspace / "dense").exists():
        raise RuntimeError(f"Choose a new output folder. A reconstruction already exists in {workspace}.")
    try:
        sparse.mkdir()
    except FileExistsError as error:
        raise RuntimeError(f"Choose a new output folder. {sparse} already exists.") from error

    print("Finding and matching features with COLMAP...", flush=True)
    device = pycolmap.Device.cuda if use_cuda else pycolmap.Device.cpu
    pycolmap.extract_features(
        database, images,
        image_names=image_names,
        reader_options=pycolmap.ImageReaderOptions(camera_model="RADIAL"),
        extraction_options=pycolmap.FeatureExtractionOptions(num_threads=4),
        device=device,
    )
    pycolmap.match_exhaustive(database, device=device)
    print("Aligning the photos with COLMAP's global mapper...", flush=True)
    models = pycolmap.global_mapping(database, images, sparse)
    candidates = [(key, model) for key, model in models.items() if model.num_points3D()]
    if not candidates:
        raise RuntimeError(
            "COLMAP could not reconstruct the scene. Try sharper photos with more overlap "
            "and visible features, or use the example photos in the README."
        )
    key, model = max(candidates, key=lambda candidate: (
        candidate[1].num_reg_images(), candidate[1].num_points3D(),
    ))
    print(f"Registered {model.num_reg_images()} of {len(image_names)} photos.", flush=True)
    return sparse / str(key)


def build_depth_maps(images, model_path, dense, backend):
    print("Building dense depth maps with COLMAP. This can take a while...", flush=True)
    pycolmap.undistort_images(
        dense, model_path, images,
        undistort_options=pycolmap.UndistortCameraOptions(max_image_size=2000),
    )
    if backend == "pycolmap":
        pycolmap.patch_match_stereo(
            dense, options=pycolmap.PatchMatchOptions(
                cache_size=8, filter=True, window_step=2, geom_consistency=True,
            ),
        )
    else:
        executable = Path(backend).resolve()
        subprocess.run([
            str(executable), "patch_match_stereo", "--workspace_path", str(dense),
            "--PatchMatchStereo.cache_size", "8", "--PatchMatchStereo.filter", "1",
            "--PatchMatchStereo.window_step", "2", "--PatchMatchStereo.geom_consistency", "1",
        ], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("mode", choices=("auto", "dense", "sparse"))
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--colmap", type=Path)
    args = parser.parse_args()

    try:
        use_cuda = args.cuda and pycolmap.has_cuda
        backend = dense_backend(use_cuda, args.colmap) if args.mode != "sparse" else None
        if args.mode == "dense" and backend is None:
            raise RuntimeError("Dense reconstruction needs GPU-enabled COLMAP. See the README, or use --mode sparse.")
        if backend is None and args.mode == "auto":
            print("GPU-enabled COLMAP is unavailable. Building a sparse labeled cloud.", flush=True)

        model_path = reconstruct(args.images, args.workspace, json.load(sys.stdin), use_cuda)
        if backend:
            build_depth_maps(args.images, model_path, args.workspace / "dense", backend)
        else:
            (args.workspace / "sparse" / "selected_model.txt").write_text(model_path.name, encoding="utf-8")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
