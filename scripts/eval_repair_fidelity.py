"""Evaluate paired-image fidelity (Table XIV) with a frozen defense."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.manifest import ManifestDataset
from evaluation.masks import patch_box_mask
from evaluation.quality import (
    FIDELITY_METRICS, FIDELITY_REGIONS, FIDELITY_STATES, regional_image_quality,
)
from evaluation.run import add_frozen_eval_arguments, load_frozen_defense
from utils.io import write_json


def mean_comparison(comparisons):
    if not comparisons:
        return None
    infinite = any(item['perfect_reconstruction'] for item in comparisons)
    return {
        'PSNR_dB': None if infinite else mean(item['PSNR_dB'] for item in comparisons),
        'perfect_reconstruction': infinite,
        'SSIM': mean(item['SSIM'] for item in comparisons),
        'MAE_8bit': mean(item['MAE_8bit'] for item in comparisons),
    }


def aggregate_fidelity(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['attack']].append(row)

    per_attack = {}
    for attack, samples in sorted(groups.items()):
        values = {
            'images': len(samples),
            'predicted_mask_area_pct': mean(row['predicted_mask_area_pct'] for row in samples),
            'outside_mask_max_abs_diff': max(row['outside_mask_max_abs_diff'] for row in samples),
        }
        for region in FIDELITY_REGIONS:
            valid = [row[region] for row in samples if row[region] is not None]
            values[region] = {
                'nonempty_images': len(valid),
                **{state: mean_comparison([item[state] for item in valid]) for state in FIDELITY_STATES},
            }
        per_attack[attack] = values

    macro_regions = {}
    for region in FIDELITY_REGIONS:
        available = [attack[region] for attack in per_attack.values() if attack[region]['nonempty_images']]
        macro_regions[region] = {
            'nonempty_images': sum(item['nonempty_images'] for item in available),
            'nonempty_attacks': len(available),
            **{state: mean_comparison([item[state] for item in available]) for state in FIDELITY_STATES},
        }
    maximum = max(row['outside_mask_max_abs_diff'] for row in rows)
    summary = {
        'images': len(rows),
        'attacks': len(per_attack),
        'table14_a': {
            'per_attack': {attack: values['whole_image'] for attack, values in per_attack.items()},
            'macro_average': macro_regions['whole_image'],
        },
        'table14_b': {
            'regions': macro_regions,
            'predicted_mask_area_pct': mean(row['predicted_mask_area_pct'] for row in rows),
            'macro_predicted_mask_area_pct': mean(item['predicted_mask_area_pct'] for item in per_attack.values()),
            'outside_mask_max_abs_diff': maximum,
            'outside_mask_unchanged': maximum == 0.0,
        },
        'psnr_convention': 'Null PSNR with perfect_reconstruction=true denotes positive infinity, including means containing infinity.',
        'averaging': 'Per-image metrics averaged within each attack, then equally across attacks with a nonempty region.',
    }
    return per_attack, summary


def write_attack_csv(path, per_attack):
    records = []
    for attack, values in per_attack.items():
        row = {'attack': attack, 'images': values['images'],
               'predicted_mask_area_pct': values['predicted_mask_area_pct'],
               'outside_mask_max_abs_diff': values['outside_mask_max_abs_diff']}
        for region in FIDELITY_REGIONS:
            row[f'{region}_nonempty_images'] = values[region]['nonempty_images']
            for state in FIDELITY_STATES:
                for metric in (*FIDELITY_METRICS, 'perfect_reconstruction'):
                    row[f'{region}_{state}_{metric}'] = (values[region][state] or {}).get(metric)
        records.append(row)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


@torch.inference_mode()
def evaluate_fidelity(model, dataset, device):
    rows = []
    for sample in dataset:
        record = sample['record']
        attacked = sample['image'][None].to(device)
        mask, _ = model.mask(attacked)
        repaired = model.repair(attacked, mask)
        gt_mask = patch_box_mask(record, attacked.shape[-2:], device)
        # Keep the same raw repair tensor used by the detector and legacy evaluator.
        metrics = regional_image_quality(
            attacked[0], repaired[0], sample['clean'], mask[0],
            gt_mask[0] if gt_mask is not None else None,
        )
        rows.append({'image_id': record['id'], 'attack': record.get('attack', 'unspecified'), **metrics})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_frozen_eval_arguments(parser, '--checkpoint')
    args = parser.parse_args()
    if args.checkpoint and args.stage1_weights:
        parser.error('--checkpoint already contains Stage-1 weights')
    model, settings = load_frozen_defense(args)
    dataset = ManifestDataset(args.manifest, settings['size'], require_clean=True, task=None)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = evaluate_fidelity(model, dataset, args.device)
    per_attack, summary = aggregate_fidelity(rows)
    write_json(args.output / 'per_image_fidelity.json', rows)
    write_attack_csv(args.output / 'per_attack_fidelity.csv', per_attack)
    write_json(args.output / 'summary_table14.json', summary)
    if not summary['table14_b']['outside_mask_unchanged']:
        raise RuntimeError('Repair changed pixels outside the predicted mask; see fidelity outputs')


if __name__ == '__main__':
    main()
