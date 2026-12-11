"""Full-image PSNR/SSIM to paired clean reference, not a detection surrogate."""
import numpy as np
from skimage.metrics import structural_similarity

def image_quality(repaired,clean):
    a=repaired.detach().cpu().permute(1,2,0).numpy()
    b=clean.detach().cpu().permute(1,2,0).numpy()
    mse=np.mean((a-b)**2)
    return {'PSNR_dB':float(-10*np.log10(mse)) if mse else None,
            'perfect_reconstruction':bool(mse==0),'zero_MSE_PSNR_convention':'null denotes positive infinity',
            'SSIM':float(structural_similarity(a,b,data_range=1.,channel_axis=-1))}


FIDELITY_REGIONS = ('whole_image', 'predicted_mask', 'gt_patch_box')
FIDELITY_STATES = ('attacked', 'repaired')
FIDELITY_METRICS = ('PSNR_dB', 'SSIM', 'MAE_8bit')


def regional_image_quality(attacked, repaired, clean, predicted_mask, gt_mask=None):
    """Compare paired CHW RGB images and use the full-image SSIM map for regions."""
    if clean.ndim != 3 or clean.shape[0] != 3 or any(
        image.shape != clean.shape for image in (attacked, repaired)
    ):
        raise ValueError('Expected matching [3, H, W] RGB images')
    height, width = clean.shape[-2:]
    win_size = min(7, height, width)
    win_size = win_size if win_size % 2 else win_size - 1
    if win_size < 3:
        raise ValueError('SSIM requires image dimensions of at least 3 pixels')

    def spatial_mask(mask):
        if mask.shape == (1, height, width):
            mask = mask[0]
        if mask.shape != (height, width):
            raise ValueError('Expected [H, W] or [1, H, W] mask')
        binary = mask.detach().cpu().numpy()
        if not np.all((binary == 0) | (binary == 1)):
            raise ValueError('Expected a binary mask')
        return binary.astype(bool)

    def rgb(image):
        array = image.detach().double().cpu().permute(1, 2, 0).numpy()
        if not np.isfinite(array).all():
            raise ValueError('Expected finite RGB values')
        return array

    predicted = spatial_mask(predicted_mask)
    regions = {'whole_image': np.ones((height, width), dtype=bool),
               'predicted_mask': predicted,
               'gt_patch_box': spatial_mask(gt_mask) if gt_mask is not None else None}
    result = {name: {} if mask is not None and mask.any() else None
              for name, mask in regions.items()}
    reference, before, after = map(rgb, (clean, attacked, repaired))
    for state, image in zip(FIDELITY_STATES, (before, after)):
        ssim, ssim_map = structural_similarity(
            image, reference, data_range=1.0, channel_axis=-1, full=True, win_size=win_size
        )
        difference = image - reference
        for name, mask in regions.items():
            if result[name] is None:
                continue
            pixels = difference[mask]
            mse = np.square(pixels).mean()
            result[name][state] = {
                'PSNR_dB': float(-10 * np.log10(mse)) if mse else None,
                'perfect_reconstruction': bool(mse == 0),
                'SSIM': float(ssim if name == 'whole_image' else ssim_map[mask].mean()),
                'MAE_8bit': float(np.abs(pixels).mean() * 255),
            }
    result['predicted_mask_area_pct'] = float(predicted.mean() * 100)
    result['outside_mask_max_abs_diff'] = float(np.abs((after - before)[~predicted]).max(initial=0))
    return result
