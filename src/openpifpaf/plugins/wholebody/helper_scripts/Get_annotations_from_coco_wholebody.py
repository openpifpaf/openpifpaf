import json
import copy
import numpy as np


DEFAULT_ANN_TYPES = [
    "keypoints", "foot_kpts", "face_kpts", "lefthand_kpts", "righthand_kpts",
]
PART_VALIDITY = {
    "face_kpts": ("face", 0),
    "foot_kpts": ("foot", 1),
    "lefthand_kpts": ("lefthand", 2),
    "righthand_kpts": ("righthand", 3),
}
DROP_ATTRIBUTES = [
    "face_box", "face_kpts", "face_valid", "foot_kpts", "foot_valid",
    "lefthand_box", "lefthand_kpts", "lefthand_valid",
    "num_keypoints", "righthand_box", "righthand_kpts",
    "righthand_valid", "segmentation",
]


def convert_annotations(orig_data, ann_types=None, handle_validity=True):
    """Convert COCO WholeBody annotations to OpenPifPaf format for ann_types."""
    if ann_types is None:
        ann_types = DEFAULT_ANN_TYPES

    new_data = copy.deepcopy(orig_data)
    new_data["annotations"] = []
    discard_count = 0
    crowd_count = 0

    for ann_dict in orig_data["annotations"]:
        if all(x == 0 for x in ann_dict["keypoints"]):  # If all zero, only bbox
            discard_count += 1
            continue

        new_dict = copy.deepcopy(ann_dict)
        for entry in DROP_ATTRIBUTES:
            new_dict.pop(entry, None)

        ann = []
        crowd_boxes = []
        for key in ann_types:
            part = list(ann_dict[key])
            part_info = PART_VALIDITY.get(key)
            if handle_validity and part_info is not None:
                name, part_idx = part_info
                if not ann_dict[name + "_valid"]:
                    if np.any(np.array(part) > 0):
                        print(name)
                    part = [0.0] * len(part)
                    if name != "foot":
                        crowd_boxes.append((part_idx, ann_dict[name + "_box"]))
            ann.extend(part)

        old_id = ann_dict["id"]
        im_id = ann_dict["image_id"]
        for part_idx, bb in crowd_boxes:
            area = bb[2] * bb[3]
            if area > 0.0:
                mask_id = int(str(old_id) + '00' + str(part_idx))
                new_data["annotations"].append({
                    'image_id': im_id,
                    'category_id': 1,
                    'iscrowd': 1,
                    'id': mask_id,
                    'area': area,
                    'bbox': bb,
                    'num_keypoints': 0,
                    'keypoints': [0.0] * len(ann),
                    'segmentation': [],
                })
                crowd_count += 1

        new_dict["keypoints"] = ann
        new_dict['num_keypoints'] = sum(x > 0 for x in ann[2::3])
        new_data["annotations"].append(new_dict)

    return new_data, crowd_count, discard_count


def main():
    # List of all the annotation types that should be used
    ann_types = list(DEFAULT_ANN_TYPES)

    orig_file = "../../data-mscoco/annotations_wholebody/coco_wholebody_train_v1.0.json"
    new_file = (
        "../../data-mscoco/annotations/"
        "final_person_keypoints_train2017_wholebody_pifpaf_style.json"
    )

    # =============================================================================
    # orig_file = "../../data-mscoco/annotations_wholebody/coco_wholebody_val_v1.0.json"
    # new_file = (
    #     "../../data-mscoco/annotations/"
    #     "final_person_keypoints_val2017_wholebody_pifpaf_style.json"
    # )
    # =============================================================================

    handle_validity = True
    with open(orig_file, 'r') as f:
        orig_data = json.load(f)
    new_data, crowd_count, discard_count = convert_annotations(
        orig_data, ann_types=ann_types, handle_validity=handle_validity,
    )
    with open(new_file, 'w') as f:
        json.dump(new_data, f)
    print(
        f"\nCreated a new json file with {len(new_data['annotations'])} annotations "
        f"of which {crowd_count} were crowd annotations and discarded "
        f"{discard_count} annotations from the original file."
    )


if __name__ == "__main__":
    main()
