# Implementation notes

The paper does not specify every implementation detail. This code uses explicit
choices for the spectral input interface, repair network widths and layers, wavelet boundaries,
training phase boundaries, and data/evaluation setup. These choices are defined
in the configurations and source; exact equivalence to an unavailable original
implementation is not claimed.

- The patch localizer uses four-level symmetric db2 decomposition; the repair
  branch uses four-level symmetric db6 decomposition. Both use learned encoders.
  In the default `paper_literal` mode, the main detection loss uses the
  original wavelet coefficients. The enhanced view is used for AFAL.
- Stage 1 uses a fixed 3×3 zero-sum high-pass convolution with center 1 and
  eight neighbors of −1/8. The non-trainable buffer retains the
  `enhancement.kernel` state-dict key and is excluded from SGD.
- The localizer uses torchvision's torch ROIAlign backend for higher-order
  derivatives. With `higher_order=true`, the sub-band sensitivity gradients
  retain the differentiation graph. The alignment loss updates the
  patch-detector parameters through the adaptive weights. The global
  alignment coefficient and sub-band base weight are each 10.0.
- The repair network concatenates spatial and frequency features to predict a
  masked residual. Network widths and layer topology are implementation choices.
- The person detector uses a separately obtained initializer. Training consumes
  patched training images and paired clean images as specified by the dataset
  manifest, and uses the phase boundaries specified by the configuration.

The current configuration was aligned to the paper without retraining or
re-evaluating models. The paper specifies Python 3.8 and PyTorch 1.13.1, whereas
this repository's supported environment uses Python 3.10/3.11 and PyTorch 2.1;
equivalence across environments and results has not been established.
Earlier checkpoints remain loadable for inference through the same kernel key.
Checkpoints trained with an optimized kernel are historical models. Use a new
Stage-1 run to train with the fixed kernel and one-group SGD configuration.
