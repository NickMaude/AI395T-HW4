import json
from pathlib import Path

import fire
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

# Define object type mapping
OBJECT_TYPES = {
    1: "Kart",
    2: "Track Boundary",
    3: "Track Element",
    4: "Special Element 1",
    5: "Special Element 2",
    6: "Special Element 3",
}

# Define colors for different object types (RGB format)
COLORS = {
    1: (0, 255, 0),  # Green for karts
    2: (255, 0, 0),  # Blue for track boundaries
    3: (0, 0, 255),  # Red for track elements
    4: (255, 255, 0),  # Cyan for special elements
    5: (255, 0, 255),  # Magenta for special elements
    6: (0, 255, 255),  # Yellow for special elements
}

# Original image dimensions for the bounding box coordinates
ORIGINAL_WIDTH = 600
ORIGINAL_HEIGHT = 400


def extract_frame_info(image_path: str) -> tuple[int, int]:
    """
    Extract frame ID and view index from image filename.

    Args:
        image_path: Path to the image file

    Returns:
        Tuple of (frame_id, view_index)
    """
    filename = Path(image_path).name
    # Format is typically: XXXXX_YY_im.png where XXXXX is frame_id and YY is view_index
    parts = filename.split("_")
    if len(parts) >= 2:
        frame_id = int(parts[0], 16)  # Convert hex to decimal
        view_index = int(parts[1])
        return frame_id, view_index
    return 0, 0  # Default values if parsing fails


def draw_detections(
    image_path: str, info_path: str, font_scale: float = 0.5, thickness: int = 1, min_box_size: int = 5
) -> np.ndarray:
    """
    Draw detection bounding boxes and labels on the image.

    Args:
        image_path: Path to the image file
        info_path: Path to the corresponding info.json file
        font_scale: Scale of the font for labels
        thickness: Thickness of the bounding box lines
        min_box_size: Minimum size for bounding boxes to be drawn

    Returns:
        The annotated image as a numpy array
    """
    # Read the image using PIL
    pil_image = Image.open(image_path)
    if pil_image is None:
        raise ValueError(f"Could not read image at {image_path}")

    # Get image dimensions
    img_width, img_height = pil_image.size

    # Create a drawing context
    draw = ImageDraw.Draw(pil_image)

    # Read the info.json file
    with open(info_path) as f:
        info = json.load(f)

    # Extract frame ID and view index from image filename
    _, view_index = extract_frame_info(image_path)

    # Get the correct detection frame based on view index
    if view_index < len(info["detections"]):
        frame_detections = info["detections"][view_index]
    else:
        print(f"Warning: View index {view_index} out of range for detections")
        return np.array(pil_image)

    # Calculate scaling factors
    scale_x = img_width / ORIGINAL_WIDTH
    scale_y = img_height / ORIGINAL_HEIGHT

    # Draw each detection
    for detection in frame_detections:
        class_id, track_id, x1, y1, x2, y2 = detection
        class_id = int(class_id)
        track_id = int(track_id)

        if class_id != 1:
            continue

        # Scale coordinates to fit the current image size
        x1_scaled = int(x1 * scale_x)
        y1_scaled = int(y1 * scale_y)
        x2_scaled = int(x2 * scale_x)
        y2_scaled = int(y2 * scale_y)

        # Skip if bounding box is too small
        if (x2_scaled - x1_scaled) < min_box_size or (y2_scaled - y1_scaled) < min_box_size:
            continue

        if x2_scaled < 0 or x1_scaled > img_width or y2_scaled < 0 or y1_scaled > img_height:
            continue

        # Get color for this object type
        if track_id == 0:
            color = (255, 0, 0)
        else:
            color = COLORS.get(class_id, (255, 255, 255))

        # Draw bounding box using PIL
        draw.rectangle([(x1_scaled, y1_scaled), (x2_scaled, y2_scaled)], outline=color, width=thickness)

    # Convert PIL image to numpy array for matplotlib
    return np.array(pil_image)


def extract_kart_objects(
    info_path: str, view_index: int, img_width: int = 150, img_height: int = 100, min_box_size: int = 5
) -> list:
    """
    Extract kart objects from the info.json file, including their center points and identify the center kart.
    Filters out karts that are out of sight (outside the image boundaries).

    Args:
        info_path: Path to the corresponding info.json file
        view_index: Index of the view to analyze
        img_width: Width of the image (default: 150)
        img_height: Height of the image (default: 100)

    Returns:
        List of kart objects, each containing:
        - instance_id: The track ID of the kart
        - kart_name: The name of the kart
        - center: (x, y) coordinates of the kart's center
        - is_center_kart: Boolean indicating if this is the kart closest to image center
    """
    with open(info_path) as f:
        info = json.load(f)

    kart_names = info["karts"]

    if view_index >= len(info["detections"]):
        return []

    frame_detections = info["detections"][view_index]

    scale_x = img_width / ORIGINAL_WIDTH
    scale_y = img_height / ORIGINAL_HEIGHT

    karts = []
    for detection in frame_detections:
        class_id, track_id, x1, y1, x2, y2 = detection
        class_id = int(class_id)
        track_id = int(track_id)

        if class_id != 1:
            continue

        x1_s = x1 * scale_x
        y1_s = y1 * scale_y
        x2_s = x2 * scale_x
        y2_s = y2 * scale_y

        # Filter out too-small bounding boxes
        if (x2_s - x1_s) < min_box_size or (y2_s - y1_s) < min_box_size:
            continue

        # Filter out karts entirely outside the image
        if x2_s < 0 or x1_s > img_width or y2_s < 0 or y1_s > img_height:
            continue

        center_x = (x1_s + x2_s) / 2
        center_y = (y1_s + y2_s) / 2

        kart_name = kart_names[track_id] if track_id < len(kart_names) else f"unknown_{track_id}"

        karts.append({
            "instance_id": track_id,
            "kart_name": kart_name,
            "center": (center_x, center_y),
            "is_center_kart": False,
        })

    # Identify the kart closest to the image center
    if karts:
        img_center = (img_width / 2, img_height / 2)
        min_dist = float("inf")
        center_idx = 0
        for i, kart in enumerate(karts):
            dx = kart["center"][0] - img_center[0]
            dy = kart["center"][1] - img_center[1]
            dist = dx * dx + dy * dy
            if dist < min_dist:
                min_dist = dist
                center_idx = i
        karts[center_idx]["is_center_kart"] = True

    return karts


def extract_track_info(info_path: str) -> str:
    """
    Extract track information from the info.json file.

    Args:
        info_path: Path to the info.json file

    Returns:
        Track name as a string
    """
    with open(info_path) as f:
        info = json.load(f)
    return info["track"]


def generate_qa_pairs(info_path: str, view_index: int, img_width: int = 150, img_height: int = 100) -> list:
    """
    Generate question-answer pairs for a given view.

    Args:
        info_path: Path to the info.json file
        view_index: Index of the view to analyze
        img_width: Width of the image (default: 150)
        img_height: Height of the image (default: 100)

    Returns:
        List of dictionaries, each containing a question and answer
    """
    karts = extract_kart_objects(info_path, view_index, img_width, img_height)
    track_name = extract_track_info(info_path)

    if not karts:
        return []

    # Find ego car (track_id == 0)
    ego_kart = None
    for kart in karts:
        if kart["instance_id"] == 0:
            ego_kart = kart
            break

    if ego_kart is None:
        return []

    qa_pairs = []

    # 1. Ego car question
    qa_pairs.append({
        "question": "What kart is the ego car?",
        "answer": ego_kart["kart_name"],
    })

    # 2. Total karts question
    qa_pairs.append({
        "question": "How many karts are there in the scenario?",
        "answer": str(len(karts)),
    })

    # 3. Track information question
    qa_pairs.append({
        "question": "What track is this?",
        "answer": track_name,
    })

    # Compute spatial relationships for non-ego karts
    ego_cx, ego_cy = ego_kart["center"]
    other_karts = [k for k in karts if k["instance_id"] != 0]

    left_count = 0
    right_count = 0
    front_count = 0
    behind_count = 0

    for kart in other_karts:
        kx, ky = kart["center"]
        is_left = kx < ego_cx
        is_front = ky < ego_cy  # smaller y = higher in image = in front

        if is_left:
            left_count += 1
        else:
            right_count += 1

        if is_front:
            front_count += 1
        else:
            behind_count += 1

        lr = "left" if is_left else "right"
        fb = "front" if is_front else "back"

        # 4a. Left or right question
        qa_pairs.append({
            "question": f"Is {kart['kart_name']} to the left or right of the ego car?",
            "answer": lr,
        })

        # 4b. Front or behind question
        qa_pairs.append({
            "question": f"Is {kart['kart_name']} in front of or behind the ego car?",
            "answer": fb,
        })

        # 4c. Combined relative position question
        qa_pairs.append({
            "question": f"Where is {kart['kart_name']} relative to the ego car?",
            "answer": f"{fb} and {lr}",
        })

    # 5. Counting questions (only if there are other karts)
    if other_karts:
        qa_pairs.append({
            "question": "How many karts are to the left of the ego car?",
            "answer": str(left_count),
        })
        qa_pairs.append({
            "question": "How many karts are to the right of the ego car?",
            "answer": str(right_count),
        })
        qa_pairs.append({
            "question": "How many karts are in front of the ego car?",
            "answer": str(front_count),
        })
        qa_pairs.append({
            "question": "How many karts are behind the ego car?",
            "answer": str(behind_count),
        })

    return qa_pairs


def check_qa_pairs(info_file: str, view_index: int):
    """
    Check QA pairs for a specific info file and view index.

    Args:
        info_file: Path to the info.json file
        view_index: Index of the view to analyze
    """
    # Find corresponding image file
    info_path = Path(info_file)
    base_name = info_path.stem.replace("_info", "")
    image_file = list(info_path.parent.glob(f"{base_name}_{view_index:02d}_im.jpg"))[0]

    # Visualize detections
    annotated_image = draw_detections(str(image_file), info_file)

    # Display the image
    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_image)
    plt.axis("off")
    plt.title(f"Frame {extract_frame_info(str(image_file))[0]}, View {view_index}")
    plt.show()

    # Generate QA pairs
    qa_pairs = generate_qa_pairs(info_file, view_index)

    # Print QA pairs
    print("\nQuestion-Answer Pairs:")
    print("-" * 50)
    for qa in qa_pairs:
        print(f"Q: {qa['question']}")
        print(f"A: {qa['answer']}")
        print("-" * 50)


"""
Usage Example: Visualize QA pairs for a specific file and view:
   python generate_qa.py check --info_file ../data/valid/00000_info.json --view_index 0

You probably need to add additional commands to Fire below.
"""


def batch_generate(data_dir: str = None, split: str = "train", output_file: str = None):
    """
    Batch-generate QA pairs for all info.json files in a data split.

    Args:
        data_dir: Root data directory (default: data/)
        split: Dataset split to process (default: "train")
        output_file: Output JSON file path (default: data/{split}/balanced_qa_pairs.json)
    """
    if data_dir is None:
        data_dir = Path(__file__).parent.parent / "data"
    else:
        data_dir = Path(data_dir)

    split_dir = data_dir / split
    if output_file is None:
        output_file = split_dir / "balanced_qa_pairs.json"
    else:
        output_file = Path(output_file)

    info_files = sorted(split_dir.glob("*_info.json"))
    print(f"Found {len(info_files)} info files in {split_dir}")

    all_qa_pairs = []
    for info_file in info_files:
        base_name = info_file.stem.replace("_info", "")

        # Read info to get the number of views
        with open(info_file) as f:
            info = json.load(f)
        num_views = len(info["detections"])

        for view_index in range(num_views):
            # Check that the corresponding image exists
            image_name = f"{base_name}_{view_index:02d}_im.jpg"
            image_path = split_dir / image_name
            if not image_path.exists():
                continue

            qa_pairs = generate_qa_pairs(str(info_file), view_index)
            for qa in qa_pairs:
                qa["image_file"] = f"{split}/{image_name}"
            all_qa_pairs.extend(qa_pairs)

    print(f"Generated {len(all_qa_pairs)} QA pairs")

    with open(output_file, "w") as f:
        json.dump(all_qa_pairs, f, indent=2)

    print(f"Saved to {output_file}")


def main():
    fire.Fire({"check": check_qa_pairs, "generate": batch_generate})


if __name__ == "__main__":
    main()
