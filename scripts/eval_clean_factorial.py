"""Evaluate the four clean-image detector and repair settings (Table XXI)."""
import argparse
import csv
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.manifest import ManifestDataset
from evaluation.run import (
    add_frozen_eval_arguments, load_frozen_clean_detector, load_frozen_defense,
)
from models.defense import boxes_to_mask
from utils.io import write_json
from utils.metrics import compact, metric_bundle


SETTINGS = {
    'A': ('clean-trained', 'off'),
    'B': ('clean-trained', 'on'),
    'C': ('stage-2', 'off'),
    'D': ('stage-2', 'on'),
}


@torch.inference_mode()
def evaluate_factorial(model, clean_detector, dataset, settings, device):
    predictions = {key: [] for key in SETTINGS}
    ground_truth = []
    nonempty_masks = false_boxes = 0
    threshold = settings['mask_threshold']
    for sample in dataset:
        image_id = sample['record']['id']
        image = sample['image'][None].to(device)
        patch = model.localizer.predict(image)
        mask = boxes_to_mask(patch, image.shape[-2:], threshold)
        nonempty_masks += int(mask.any().item())
        false_boxes += int((patch[0]['scores'] >= threshold).sum().item())
        repaired = model.repair(image, mask)
        for key, (training, repair) in SETTINGS.items():
            detector = clean_detector if training == 'clean-trained' else model.person
            result = detector.predict(repaired if repair == 'on' else image)[0]
            predictions[key].append({
                'image_id': image_id,
                'boxes': result['boxes'].cpu().tolist(),
                'scores': result['scores'].cpu().tolist(),
            })
        target = sample['target']
        ground_truth.append({'image_id': image_id, 'boxes': target['boxes'].tolist(),
                             'iscrowd': target['iscrowd'].tolist()})
    diagnostics = {
        'nonempty_mask_images': nonempty_masks,
        'nonempty_mask_rate_pct': nonempty_masks / len(dataset) * 100,
        'total_false_patch_boxes': false_boxes,
        'mean_false_patch_boxes_per_image': false_boxes / len(dataset),
    }
    return predictions, ground_truth, diagnostics


def summarize_factorial(predictions, ground_truth):
    results = {}
    for key, (training, repair) in SETTINGS.items():
        metrics = compact(metric_bundle(predictions[key], ground_truth))
        results[key] = {'detector_training': training, 'repair': repair,
                        'AP50_pct': metrics['AP50_coco101'] * 100, **metrics}
    a, b, c, d = (results[key]['AP50_pct'] for key in SETTINGS)
    total = a - d
    effects = {
        'total_drop_pp': total,
        'detector_training_drop_pp': a - c,
        'detector_training_share_pct': (a - c) / total * 100 if total else None,
        'repair_drop_pp': c - d,
        'repair_share_pct': (c - d) / total * 100 if total else None,
        'clean_detector_repair_drop_pp': a - b,
    }
    return results, effects


def write_factorial_csv(path, results, diagnostics, effects):
    columns = ['setting', 'detector_training', 'repair', 'AP50_pct', *diagnostics, *effects]
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for key, result in results.items():
            writer.writerow({'setting': key, **{name: result[name] for name in columns[1:4]}})
        writer.writerow({'setting': 'A -> C -> D', **diagnostics, **effects})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_frozen_eval_arguments(parser, '--stage2-checkpoint')
    parser.add_argument('--clean-detector', type=Path, required=True)
    args = parser.parse_args()
    if args.checkpoint and args.stage1_weights:
        parser.error('--stage2-checkpoint already contains Stage-1 weights')
    model, settings = load_frozen_defense(args)
    clean_detector = load_frozen_clean_detector(args.clean_detector, args.device, settings)
    dataset = ManifestDataset(args.manifest, settings['size'], task='person')
    args.output.mkdir(parents=True, exist_ok=False)
    predictions, ground_truth, diagnostics = evaluate_factorial(model, clean_detector, dataset, settings, args.device)
    results, effects = summarize_factorial(predictions, ground_truth)
    write_json(args.output / 'table21_clean_factorial.json', {
        'images': len(dataset),
        'protocol': {key: settings[key] for key in (
            'size', 'mask_threshold', 'detector_score_threshold', 'detector_nms_threshold', 'max_detections',
        )},
        'settings': results,
        **diagnostics,
        'decomposition_A_C_D': effects,
    })
    write_factorial_csv(args.output / 'table21_clean_factorial.csv', results, diagnostics, effects)


if __name__ == '__main__':
    main()
