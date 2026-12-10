"""Reconstruct reef photos and export a CoralscapesV2-labeled point cloud."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def project_sparse(model_path, images, segment):
    import numpy as np
    from PIL import Image
    from tqdm import tqdm

    from colmap_utils import read_images_binary, read_points3D_binary
    from coralscapes_utils import COLORS, EXCLUDED_IDS

    views = read_images_binary(model_path / "images.bin")
    point_cloud = read_points3D_binary(model_path / "points3D.bin")
    point_ids = np.array(sorted(point_cloud), dtype=np.int64)
    points = [point_cloud[point_id] for point_id in point_ids]
    votes = np.zeros((len(points), len(COLORS)), dtype=np.uint32)
    for image_id in tqdm(sorted(views), desc="Labeling photos"):
        view = views[image_id]
        observations = view.point3D_ids >= 0
        if not observations.any():
            continue
        with Image.open(images / view.name) as photo:
            labels = segment(photo)
        height, width = labels.shape
        xy = np.floor(view.xys[observations]).astype(int)
        x = xy[:, 0].clip(0, width - 1)
        y = xy[:, 1].clip(0, height - 1)
        rows = np.searchsorted(point_ids, view.point3D_ids[observations])
        np.add.at(votes, (rows, labels[y, x]), 1)

    # Class 0 is the checkpoint's ignore label and does not get a vote.
    classes = votes[:, 1:].argmax(axis=1) + 1
    keep = (votes[:, 1:].sum(axis=1) > 0) & ~np.isin(classes, EXCLUDED_IDS)
    return np.array([point.xyz for point in points])[keep], np.array(
        [point.rgb for point in points], dtype=np.uint8,
    )[keep], classes[keep]


def project_dense(dense, segment):
    import numpy as np
    from PIL import Image
    from scipy.spatial import cKDTree
    from tqdm import tqdm

    from colmap_utils import read_array, read_cameras_binary, read_images_binary
    from coralscapes_utils import EXCLUDED_IDS

    cameras = read_cameras_binary(dense / "sparse" / "cameras.bin")
    images = read_images_binary(dense / "sparse" / "images.bin")
    depth_dir = dense / "stereo" / "depth_maps"
    xyz = np.empty((0, 3), dtype=np.float32)
    rgb = np.empty((0, 3), dtype=np.uint8)
    classes = np.empty(0, dtype=np.uint8)
    depths = np.empty(0, dtype=np.float32)
    found_depth_map = False

    for image_id in tqdm(sorted(images), desc="Projecting labels onto depth maps"):
        view = images[image_id]
        depth_path = depth_dir / (view.name + ".geometric.bin")
        if not depth_path.is_file():
            continue
        found_depth_map = True
        depth = read_array(depth_path)
        height, width = depth.shape
        with Image.open(dense / "images" / view.name) as photo:
            photo = photo.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
            labels = segment(photo)

        y, x = np.where(np.isfinite(depth) & (depth > 0) & ~np.isin(labels, EXCLUDED_IDS))
        if not x.size:
            continue
        z = depth[y, x]
        camera = cameras[view.camera_id]
        if camera.model == "PINHOLE":
            fx, fy, cx, cy = camera.params
        elif camera.model == "SIMPLE_PINHOLE":
            fx, cx, cy = camera.params
            fy = fx
        else:
            raise RuntimeError(f"Expected an undistorted pinhole camera for {view.name}.")
        # COLMAP image coordinates locate the top-left pixel at (0.5, 0.5).
        u = (x + 0.5) * camera.width / width
        v = (y + 0.5) * camera.height / height
        camera_points = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
        world_points = ((camera_points - view.tvec) @ view.qvec2rotmat()).astype(np.float32)
        image_colors = np.asarray(photo)[y, x]
        image_classes = labels[y, x]

        if len(xyz):
            distances, neighbors = cKDTree(xyz, balanced_tree=False).query(world_points)
            new_points = distances >= 0.01
            better = np.flatnonzero(~new_points & (z < depths[neighbors]))
            # Several pixels can match one point. Keep the closest observation.
            closest_first = better[np.argsort(z[better], kind="stable")]
            _, first = np.unique(neighbors[closest_first], return_index=True)
            source = closest_first[first]
            target = neighbors[source]
            depths[target] = z[source]
            rgb[target] = image_colors[source]
            classes[target] = image_classes[source]
        else:
            new_points = slice(None)

        xyz = np.concatenate((xyz, world_points[new_points]))
        rgb = np.concatenate((rgb, image_colors[new_points]))
        classes = np.concatenate((classes, image_classes[new_points]))
        depths = np.concatenate((depths, z[new_points]))

    if not found_depth_map:
        raise RuntimeError(f"No geometric depth maps were found in {depth_dir}.")

    if len(xyz) > 20:
        tree = cKDTree(xyz)
        mean_distances = np.empty(len(xyz))
        for start in range(0, len(xyz), 50_000):
            batch = slice(start, start + 50_000)
            distances, _ = tree.query(xyz[batch], k=21)
            mean_distances[batch] = distances[:, 1:].mean(axis=1)
        cutoff = mean_distances.mean() + mean_distances.std(ddof=1)
        statistical = np.flatnonzero(mean_distances <= cutoff)
        neighbors = tree.query_ball_point(xyz[statistical], r=0.04, return_length=True)
        inliers = statistical[neighbors > 20]
        if not inliers.size:
            # The radius threshold depends on the reconstruction's arbitrary scale.
            inliers = statistical

        # Keep the original 10% sample of the filtered dense cloud.
        sample = np.random.default_rng(0).choice(
            inliers, size=max(1, round(0.1 * len(inliers))), replace=False,
        )
        xyz, rgb, classes = xyz[sample], rgb[sample], classes[sample]

    return xyz, rgb, classes


def export_cloud(folder, xyz, rgb, classes):
    import csv

    import numpy as np

    from coralscapes_utils import COLORS, ID_TO_LABEL

    if not len(xyz):
        raise RuntimeError("No reef points remained after applying the CoralscapesV2 labels.")

    semantic_rgb = COLORS[classes]
    vertices = np.empty(len(xyz), dtype=[("position", "<f8", 3), ("rgb", "u1", 3)])
    vertices["position"] = xyz
    vertices["rgb"] = semantic_rgb
    ply = folder / "point_cloud.ply"
    with ply.open("wb") as file:
        file.write((
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(vertices)}\n"
            "property double x\nproperty double y\nproperty double z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        ).encode("ascii"))
        vertices.tofile(file)

    columns = (
        "x", "y", "z", "r", "g", "b", "r_seg", "g_seg", "b_seg",
        "r_combined", "g_combined", "b_combined", "class_id", "class_name",
    )
    combined_rgb = (rgb.astype(np.uint16) + semantic_rgb) // 2
    with (folder / "point_cloud.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(
            (*point, *original, *semantic, *combined, class_id, ID_TO_LABEL[class_id])
            for point, original, semantic, combined, class_id
            in zip(xyz, rgb, semantic_rgb, combined_rgb, classes, strict=True)
        )
    print(f"Saved {len(xyz):,} labeled points. Open this file in CloudCompare or MeshLab:", flush=True)
    print(ply)
    print(f"CSV with colors and class names: {folder / 'point_cloud.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path, help="folder containing overlapping reef photos")
    source.add_argument("--dense-workspace", type=Path, help="existing COLMAP dense folder with geometric depth maps")
    parser.add_argument("--workspace", type=Path, help="output folder (default: a new folder under coralscapes-output)")
    parser.add_argument("--mode", choices=("auto", "dense", "sparse"), default="auto",
                        help="reconstruct densely when a GPU-enabled COLMAP is available (default: auto)")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto",
                        help="device for CoralscapesV2 inference (default: auto)")
    parser.add_argument("--colmap", type=Path, help="path to an installed GPU-enabled COLMAP executable")
    args = parser.parse_args()

    try:
        run(args, parser)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Error: {error}\n")


def run(args, parser):
    from coralscapes_utils import Segmenter, check_encoder_access

    if args.dense_workspace:
        dense = args.dense_workspace.expanduser().resolve()
        if args.mode == "sparse":
            parser.error("--dense-workspace requires --mode auto or dense")
        if not (dense / "stereo" / "depth_maps").is_dir():
            parser.error("Choose a COLMAP dense folder containing stereo/depth_maps")
    else:
        images = args.images.expanduser().resolve()
        if not images.is_dir():
            parser.error(f"Image folder does not exist: {images}")
        image_names = sorted(
            path.relative_to(images).as_posix() for path in images.rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
        )
        if len(image_names) < 3:
            parser.error("Add at least three overlapping JPG, PNG, or TIFF photos to the image folder")

    check_encoder_access()

    if args.workspace is None:
        base = Path("coralscapes-output").resolve()
        base.mkdir(exist_ok=True)
        workspace = Path(tempfile.mkdtemp(prefix="reef-", dir=base))
    else:
        workspace = args.workspace.expanduser().resolve()
        workspace.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {workspace}", flush=True)

    if args.dense_workspace:
        output = workspace / "labeled"
        output.mkdir()
        points = project_dense(dense, Segmenter(args.device))
    else:
        # Keep native COLMAP and PyTorch in separate processes because their
        # wheels can load incompatible OpenMP runtimes.
        command = [
            sys.executable, str(Path(__file__).with_name("reconstruction.py")),
            str(images), str(workspace), args.mode,
        ]
        if sys.platform == "linux":
            import torch

            if torch.cuda.is_available():
                command.append("--cuda")
        if args.colmap:
            command += ["--colmap", str(args.colmap.expanduser().resolve())]
        result = subprocess.run(command, input=json.dumps(image_names), text=True)
        if result.returncode:
            raise SystemExit(result.returncode)

        dense = workspace / "dense"
        if dense.is_dir():
            output = dense
            points = project_dense(output, Segmenter(args.device))
        else:
            output = workspace / "sparse"
            model_path = output / (output / "selected_model.txt").read_text(encoding="utf-8")
            points = project_sparse(model_path, images, Segmenter(args.device))
    export_cloud(output, *points)


if __name__ == "__main__":
    main()
