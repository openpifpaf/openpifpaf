import importlib.util
import os

import numpy as np


def _load_helper():
    path = os.path.join(
        os.path.dirname(__file__),
        '..',
        'src',
        'openpifpaf',
        'plugins',
        'wholebody',
        'helper_scripts',
        'Get_annotations_from_coco_wholebody.py',
    )
    spec = importlib.util.spec_from_file_location(
        'get_annotations_from_coco_wholebody', path,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sample_data():
    return {
        'images': [{'id': 1}],
        'annotations': [
            {
                'id': 10,
                'image_id': 1,
                'category_id': 1,
                'iscrowd': 0,
                'area': 100.0,
                'bbox': [0.0, 0.0, 10.0, 10.0],
                'segmentation': [],
                'num_keypoints': 17,
                'keypoints': [10.0, 20.0, 2.0] * 17,
                'foot_kpts': [1.0, 2.0, 1.0] * 6,
                'foot_valid': False,
                'foot_box': [0.0, 0.0, 5.0, 5.0],
                'face_kpts': [3.0, 4.0, 1.0] * 68,
                'face_valid': False,
                'face_box': [1.0, 1.0, 4.0, 4.0],
                'lefthand_kpts': [5.0, 6.0, 1.0] * 21,
                'lefthand_valid': False,
                'lefthand_box': [2.0, 2.0, 3.0, 3.0],
                'righthand_kpts': [7.0, 8.0, 1.0] * 21,
                'righthand_valid': False,
                'righthand_box': [3.0, 3.0, 2.0, 2.0],
            }
        ],
    }


def test_convert_annotations_full_invalid_parts():
    helper = _load_helper()
    converted, crowd_count, discard_count = helper.convert_annotations(_sample_data())

    assert discard_count == 0
    assert crowd_count == 3
    person_anns = [a for a in converted['annotations'] if not a['iscrowd']]
    assert len(person_anns) == 1
    kps = np.asarray(person_anns[0]['keypoints'], dtype=np.float32).reshape(-1, 3)
    assert kps.shape == (133, 3)
    assert np.all(kps[17:] == 0.0)
    for crowd_ann in converted['annotations']:
        if crowd_ann['iscrowd']:
            assert len(crowd_ann['keypoints']) == 133 * 3


def test_convert_annotations_subset_without_feet():
    helper = _load_helper()
    subset = ['keypoints', 'face_kpts', 'lefthand_kpts', 'righthand_kpts']
    converted, crowd_count, discard_count = helper.convert_annotations(
        _sample_data(), ann_types=subset,
    )

    assert discard_count == 0
    assert crowd_count == 3
    person_anns = [a for a in converted['annotations'] if not a['iscrowd']]
    assert len(person_anns) == 1
    kps = np.asarray(person_anns[0]['keypoints'], dtype=np.float32).reshape(-1, 3)
    assert kps.shape == (127, 3)
    for crowd_ann in converted['annotations']:
        if crowd_ann['iscrowd']:
            assert len(crowd_ann['keypoints']) == 127 * 3


def test_convert_annotations_subset_face_only():
    helper = _load_helper()
    subset = ['keypoints', 'face_kpts']
    converted, crowd_count, discard_count = helper.convert_annotations(
        _sample_data(), ann_types=subset,
    )

    assert discard_count == 0
    assert crowd_count == 1
    person_anns = [a for a in converted['annotations'] if not a['iscrowd']]
    assert len(person_anns) == 1
    kps = np.asarray(person_anns[0]['keypoints'], dtype=np.float32).reshape(-1, 3)
    assert kps.shape == (85, 3)
    crowd_anns = [a for a in converted['annotations'] if a['iscrowd']]
    assert len(crowd_anns) == 1
    assert len(crowd_anns[0]['keypoints']) == 85 * 3
