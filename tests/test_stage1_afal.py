import math
import unittest

import torch
from skimage.metrics import structural_similarity

from evaluation.quality import regional_image_quality
from models.localizer import SpectralPatchLocalizer
from models.roi_backend import HigherOrderMultiScaleRoIAlign
from training.gradients import stage1_optimizer
from training.objectives import stage1_objective


class Stage1AFALTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(2026)
        self.model = SpectralPatchLocalizer(size=64, width=4, tiny=True)

    def test_fixed_highpass_kernel_not_trainable(self):
        model = self.model
        self.assertEqual(model.mode, 'paper_literal')
        self.assertFalse(any(p.requires_grad for p in model.enhancement.parameters()))
        self.assertNotIn('enhancement.kernel', dict(model.named_parameters()))
        kernel = dict(model.named_buffers())['enhancement.kernel']
        self.assertFalse(kernel.requires_grad)
        self.assertTrue(torch.equal(model.state_dict()['enhancement.kernel'], kernel))
        torch.testing.assert_close(kernel.sum((-2, -1)), torch.zeros(3, 1), atol=1e-6, rtol=0)

        # A former parameter is serialized under the same state-dict key.
        legacy = model.state_dict()
        legacy['enhancement.kernel'] = torch.nn.Parameter(kernel.clone())
        model.load_state_dict(legacy, strict=True)
        self.assertFalse(model.enhancement.kernel.requires_grad)

    def test_stage1_alignment_updates_detector_not_H(self):
        model = self.model
        self.assertEqual(model.mode, 'paper_literal')
        self.assertIsInstance(model.detection.detector.roi_heads.box_roi_pool, HigherOrderMultiScaleRoIAlign)
        before = model.enhancement.kernel.clone()
        image = torch.rand(1, 3, 64, 64)
        targets = [{'boxes': torch.tensor([[12., 15., 32., 39.]]), 'labels': torch.tensor([1])}]
        optimizer = stage1_optimizer(model, {})
        loss, terms = stage1_objective(model, image, targets, {})

        terms['alignment'].backward(retain_graph=True)
        detector_gradients = [p.grad for p in model.detection.parameters() if p.grad is not None]
        self.assertTrue(detector_gradients)
        self.assertTrue(all(torch.isfinite(grad).all() for grad in detector_gradients))
        self.assertTrue(any(torch.count_nonzero(grad).item() for grad in detector_gradients))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.equal(model.enhancement.kernel, before))
        self.assertGreater((model.enhancement(image) - image).norm().item(), 0.0)

        model.enhancement.register_parameter('unexpected', torch.nn.Parameter(torch.ones(())))
        with self.assertRaisesRegex(ValueError, 'high-pass enhancement must be fixed'):
            stage1_optimizer(model, {})

    def test_regional_image_quality_metrics(self):
        clean = torch.full((3, 12, 12), .5)
        mask = torch.zeros(1, 12, 12, dtype=torch.bool)
        mask[:, 3:9, 3:9] = True
        gt = torch.zeros(12, 12, dtype=torch.bool)
        gt[4:8, 4:8] = True
        attacked, repaired = clean.clone(), clean.clone()
        attacked[:, mask[0]] += .25
        repaired[:, mask[0]] += .125

        quality = regional_image_quality(attacked, repaired, clean, mask, gt)
        self.assertEqual(quality['outside_mask_max_abs_diff'], 0.0)
        self.assertEqual(quality['predicted_mask_area_pct'], 25.0)
        for state, image, error in (('attacked', attacked, .25), ('repaired', repaired, .125)):
            whole_ssim, ssim_map = structural_similarity(
                image.permute(1, 2, 0).double().numpy(), clean.permute(1, 2, 0).double().numpy(),
                data_range=1.0, channel_axis=-1, full=True,
            )
            self.assertAlmostEqual(quality['whole_image'][state]['SSIM'], whole_ssim)
            self.assertAlmostEqual(quality['whole_image'][state]['PSNR_dB'], -10 * math.log10(error**2 / 4))
            for region, selection in (('predicted_mask', mask[0]), ('gt_patch_box', gt)):
                metrics = quality[region][state]
                self.assertAlmostEqual(metrics['PSNR_dB'], -20 * math.log10(error))
                self.assertAlmostEqual(metrics['SSIM'], ssim_map[selection.numpy()].mean())
                self.assertAlmostEqual(metrics['MAE_8bit'], error * 255)

        empty = regional_image_quality(clean, clean, clean, torch.zeros_like(mask))
        self.assertIsNone(empty['predicted_mask'])
        self.assertIsNone(empty['gt_patch_box'])
        self.assertIsNone(empty['whole_image']['repaired']['PSNR_dB'])
        self.assertTrue(empty['whole_image']['repaired']['perfect_reconstruction'])


if __name__ == '__main__':
    unittest.main()
