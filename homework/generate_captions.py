from pathlib import Path

import fire
import json
from matplotlib import pyplot as plt

from .generate_qa import draw_detections, extract_frame_info, extract_kart_objects


def generate_caption(info_path: str, view_index: int, img_width: int = 150, img_height: int = 100) -> list:
    """
    Generate caption for a specific view.
    Returns a list of caption strings describing the scene.
    """
    with open(info_path) as f:
        info = json.load(f)

    kart_names = info["karts"]
    track_name = info["track"]

    # Ego kart for view i is karts[i]
    if view_index >= len(kart_names):
        return []
    ego_kart_name = kart_names[view_index]

    karts = extract_kart_objects(info_path, view_index, img_width, img_height)

    captions = []

    # 1. Ego car
    captions.append(f"{ego_kart_name} is the ego car.")

    # 2. Counting
    captions.append(f"There are {len(karts)} karts in the scene.")

    # 3. Track name
    captions.append(f"The track is {track_name}.")

    # 4. Relative position: relative to ego kart's position if visible
    ego_det = next((k for k in karts if k["instance_id"] == view_index), None)
    if ego_det is not None:
        ego_cx, ego_cy = ego_det["center"]
        for kart in karts:
            if kart["instance_id"] == view_index:
                continue
            kx, ky = kart["center"]
            is_left = kx < ego_cx
            is_front = ky < ego_cy  # smaller y = higher in image = in front
            if is_left and is_front:
                pos = "to the left and ahead"
            elif not is_left and is_front:
                pos = "to the right and ahead"
            elif is_left and not is_front:
                pos = "to the left and behind"
            else:
                pos = "to the right and behind"
            captions.append(f"{kart['kart_name']} is {pos} of the ego car.")

    return captions


def generate_all(split: str = "train", data_dir: str = None):
    """
    Generate captions for all images in a split and save to a JSON file.
    """
    from collections import defaultdict

    if data_dir is None:
        data_dir = Path(__file__).parent.parent / "data"
    else:
        data_dir = Path(data_dir)

    split_dir = data_dir / split
    info_files = sorted(split_dir.glob("*_info.json"))
    print(f"Found {len(info_files)} info files in {split_dir}")

    # Build index of image files by frame_hex (single directory scan)
    images_by_frame = defaultdict(list)
    for img in split_dir.glob("*_im.jpg"):
        parts = img.stem.split("_")
        if len(parts) >= 2:
            images_by_frame[parts[0]].append(img)

    all_captions = []

    for info_path in info_files:
        frame_hex = info_path.stem.replace("_info", "")
        image_files = sorted(images_by_frame.get(frame_hex, []))

        for image_file in image_files:
            parts = image_file.stem.split("_")
            view_index = int(parts[1])

            try:
                captions = generate_caption(str(info_path), view_index)
            except Exception as e:
                print(f"Error generating caption for {info_path} view {view_index}: {e}")
                continue

            for caption in captions:
                all_captions.append({
                    "image_file": f"{split}/{image_file.name}",
                    "caption": caption,
                })

    output_file = split_dir / "generated_captions.json"
    with open(output_file, "w") as f:
        json.dump(all_captions, f, indent=2)
    print(f"Generated {len(all_captions)} captions, saved to {output_file}")



def check_caption(info_file: str, view_index: int):
    captions = generate_caption(info_file, view_index)

    print("\nCaption:")
    print("-" * 50)
    for i, caption in enumerate(captions):
        print(f"{i + 1}. {caption}")
        print("-" * 50)

    info_path = Path(info_file)
    base_name = info_path.stem.replace("_info", "")
    image_file = list(info_path.parent.glob(f"{base_name}_{view_index:02d}_im.jpg"))[0]

    annotated_image = draw_detections(str(image_file), info_file)

    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_image)
    plt.axis("off")
    plt.title(f"Frame {extract_frame_info(str(image_file))[0]}, View {view_index}")
    plt.show()


"""
Usage Example: Visualize QA pairs for a specific file and view:
   python generate_captions.py check --info_file ../data/valid/00000_info.json --view_index 0

You probably need to add additional commands to Fire below.
"""


def main():
    fire.Fire({"check": check_caption, "generate_all": generate_all})


if __name__ == "__main__":
    main()
