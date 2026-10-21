import os
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

XML_PATH = Path("objectlocation/trainingdata2/annotations.xml")
IMAGE_DIR = Path("objectlocation/trainingdata2/images")
OUTPUT_DIR = Path("objectlocation/trainingdata2/yolo_obb")

# How many decimal places to use for normalized coordinates
DECIMALS = 6


# ------------------------------------------------------------
# CVAT RLE decoder
# ------------------------------------------------------------

def decode_cvat_rle(rle_string, width, height):
    """
    Decode CVAT's RLE as stored in annotations.xml.

    The XML stores:
        rle   = run lengths only
        width = mask bounding-box width
        height = mask bounding-box height

    The runs alternate:
        background, foreground, background, foreground, ...

    Pixels are stored row-major:
        left -> right, then top -> bottom.
    """

    runs = [
        int(x.strip())
        for x in rle_string.split(",")
        if x.strip()
    ]

    expected_pixels = width * height
    actual_pixels = sum(runs)

    # if actual_pixels != expected_pixels:
    #     raise ValueError(
    #         f"RLE size mismatch: "
    #         f"runs contain {actual_pixels} pixels, "
    #         f"but bounding box contains "
    #         f"{expected_pixels} ({width} x {height})"
    #     )

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    index = 0
    value = 0  # 0 = background, 1 = foreground

    for count in runs:

        if value == 1:

            end = index + count

            mask.flat[index:end] = 255

        index += count
        value = 1 - value

    return mask



# ------------------------------------------------------------
# Convert mask to OBB
# ------------------------------------------------------------

def mask_to_obb(mask, left, top):
    """
    Convert a binary mask to a minimum-area rotated rectangle.

    Returns four corner points in image coordinates.
    """

    # Find connected components/contours
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return None

    # Use the largest connected component.
    #
    # This is generally appropriate when one SAM mask represents
    # one object. It also prevents tiny stray pixels from
    # determining the OBB.
    contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(contour) <= 0:
        return None

    # Minimum-area rotated rectangle
    rect = cv2.minAreaRect(contour)

    # Four corners, relative to the cropped mask
    box = cv2.boxPoints(rect)

    # Move from mask coordinates into full-image coordinates
    box[:, 0] += left
    box[:, 1] += top

    return box


# ------------------------------------------------------------
# Normalize OBB for YOLO
# ------------------------------------------------------------

def normalize_box(box, image_width, image_height):
    """
    Convert pixel coordinates to YOLO's [0,1] coordinates.
    """

    normalized = box.copy().astype(float)

    normalized[:, 0] /= image_width
    normalized[:, 1] /= image_height

    # Keep values safely inside [0, 1]
    normalized[:, 0] = np.clip(normalized[:, 0], 0, 1)
    normalized[:, 1] = np.clip(normalized[:, 1], 0, 1)

    return normalized

# ------------------------------------------------------------
# Visualize OBBs on original image
# ------------------------------------------------------------

def visualize_image(image_element, image_path, output_path, label_to_id):
    """
    Draw every derived OBB on the original image.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read {image_path}")
        return

    for mask_element in image_element.findall("mask"):

        label_name = mask_element.get("label")

        rle = mask_element.get("rle")

        left = int(mask_element.get("left"))
        top = int(mask_element.get("top"))
        width = int(mask_element.get("width"))
        height = int(mask_element.get("height"))

        try:
            mask = decode_cvat_rle(
                rle,
                width,
                height,
            )
        except ValueError as e:
            print(f"Could not decode mask: {e}")
            continue

        box = mask_to_obb(
            mask,
            left,
            top,
        )

        if box is None:
            continue

        # Convert corners to integer pixel coordinates
        box = np.int32(box)

        # Draw OBB
        cv2.polylines(
            image,
            [box],
            isClosed=True,
            color=(0, 255, 0),
            thickness=2,
        )

        # Put label near the first corner
        x = int(box[0][0])
        y = int(box[0][1])

        cv2.putText(
            image,
            label_name,
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cv2.imwrite(
        str(output_path),
        image,
    )

# ------------------------------------------------------------
# Main conversion
# ------------------------------------------------------------

def main():

    if not XML_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {XML_PATH}"
        )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Could not find {IMAGE_DIR}"
        )

    OUTPUT_DIR.mkdir(exist_ok=True)

    label_dir = OUTPUT_DIR / "labels"
    label_dir.mkdir(exist_ok=True)

    # Parse XML
    tree = ET.parse(XML_PATH)
    root = tree.getroot()

    # --------------------------------------------------------
    # Get label names from CVAT metadata
    # --------------------------------------------------------

    label_names = []

    for label in root.findall(".//labels/label"):
        name = label.findtext("name")

        if name is not None:
            label_names.append(name)

    # Remove duplicates while preserving order
    label_names = list(dict.fromkeys(label_names))

    # If metadata isn't available, collect labels from masks
    if not label_names:

        for image in root.findall(".//image"):

            for mask in image.findall("mask"):

                name = mask.get("label")

                if name and name not in label_names:
                    label_names.append(name)

    if not label_names:
        raise RuntimeError("No labels found in annotations.xml")

    label_to_id = {
        name: i
        for i, name in enumerate(label_names)
    }

    print("Classes:")
    for name, idx in label_to_id.items():
        print(f"  {idx}: {name}")

    # --------------------------------------------------------
    # Process every image
    # --------------------------------------------------------

    image_count = 0
    mask_count = 0
    skipped_count = 0

    for image_element in root.findall(".//image"):

        image_name = image_element.get("name")

        if not image_name:
            continue

        image_path = IMAGE_DIR / Path(image_name).name

        if not image_path.exists():

            print(
                f"WARNING: image not found: {image_path}"
            )

            skipped_count += 1
            continue

        # Read image to get actual dimensions
        image = cv2.imread(str(image_path))

        if image is None:
            print(
                f"WARNING: could not read {image_path}"
            )

            skipped_count += 1
            continue

        image_height, image_width = image.shape[:2]

        # Make sure XML and actual image agree
        xml_width = int(image_element.get("width"))
        xml_height = int(image_element.get("height"))

        if (
            image_width != xml_width
            or image_height != xml_height
        ):
            print(
                f"WARNING: dimension mismatch for {image_name}: "
                f"XML={xml_width}x{xml_height}, "
                f"actual={image_width}x{image_height}"
            )

        # Output .txt file
        output_name = Path(image_name).stem + ".txt"
        output_path = label_dir / output_name

        lines = []

        # ----------------------------------------------------
        # Each CVAT mask becomes one OBB
        # ----------------------------------------------------

        for mask_element in image_element.findall("mask"):

            label_name = mask_element.get("label")

            if label_name not in label_to_id:
                print(
                    f"WARNING: unknown label "
                    f"{label_name}"
                )
                continue

            rle = mask_element.get("rle")

            if not rle:
                print(
                    f"WARNING: empty RLE in {image_name}"
                )
                continue

            try:

                left = int(mask_element.get("left"))
                top = int(mask_element.get("top"))
                width = int(mask_element.get("width"))
                height = int(mask_element.get("height"))

                mask = decode_cvat_rle(
                    rle,
                    width,
                    height,
                )


            except ValueError as e:

                print(
                    f"ERROR decoding {image_name}: {e}"
                )

                skipped_count += 1
                continue

            # Convert mask → OBB
            box = mask_to_obb(
                mask,
                left,
                top,
            )

            if box is None:

                print(
                    f"WARNING: empty mask in {image_name}"
                )

                skipped_count += 1
                continue

            # Normalize coordinates
            normalized = normalize_box(
                box,
                image_width,
                image_height,
            )

            class_id = label_to_id[label_name]

            # YOLO OBB:
            #
            # class x1 y1 x2 y2 x3 y3 x4 y4
            #
            values = [str(class_id)]

            for x, y in normalized:

                values.append(
                    f"{x:.{DECIMALS}f}"
                )

                values.append(
                    f"{y:.{DECIMALS}f}"
                )

            lines.append(" ".join(values))

            mask_count += 1

        # Write annotation file
        with open(
            output_path,
            "w",
            encoding="utf-8",
        ) as f:

            f.write("\n".join(lines))

        image_count += 1

    # --------------------------------------------------------
    # Write data.yaml
    # --------------------------------------------------------

    yaml_path = OUTPUT_DIR / "data.yaml"

    with open(
        yaml_path,
        "w",
        encoding="utf-8",
    ) as f:

        f.write("path: .\n")
        f.write("train: ../images\n")
        f.write("val: ../images\n\n")
        f.write("names:\n")

        for idx, name in enumerate(label_names):

            # YAML-safe enough for ordinary CVAT labels
            f.write(
                f"  {idx}: {name}\n"
            )

    print()
    print("Conversion complete!")
    print(f"Images processed: {image_count}")
    print(f"Masks converted:  {mask_count}")
    print(f"Skipped/errors:   {skipped_count}")
    print()
    print(f"Output: {OUTPUT_DIR}")

    debug_dir = OUTPUT_DIR / "debug"

    debug_path = (
        debug_dir /
        Path(image_name).name
    )

    visualize_image(
        image_element,
        image_path,
        debug_path,
        label_to_id,
    )



if __name__ == "__main__":
    main()
