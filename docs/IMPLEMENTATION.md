# Implementation notes

The configuration files and source define the spectral input interface, repair
network widths and layers, wavelet boundary handling, training phases, and
data and evaluation protocols.

- The patch localizer uses four-level symmetric db2 decomposition; the repair
  branch uses four-level symmetric db6 decomposition. Both use learned encoders.
  In the default `paper_literal` mode, the main detection loss uses the
  original wavelet coefficients. The enhanced view is used for AFAL.
- Stage 1 uses a fixed 3×3 zero-sum high-pass convolution with center 1 and
  eight neighbors of −1/8. The non-trainable buffer retains the
  `enhancement.kernel` state-dict key for weight loading and is excluded from
  SGD.
- The localizer defaults to torchvision's `torch` ROIAlign backend, which
  supports higher-order derivatives. With `higher_order=True` by default, the
  sub-band sensitivity gradients retain the differentiation graph. The
  alignment loss updates the patch-detector parameters through the adaptive
  weights. The global alignment coefficient and sub-band base weight are
  each 10.0.
- The repair network concatenates spatial and frequency features to predict a
  masked residual. Network widths and layer topology are implementation choices.
- The person detector uses a separately obtained initializer. Training consumes
  patched training images and paired clean images as specified by the dataset
  manifest, and uses the phase boundaries specified by the configuration.

This repository supports Python 3.10 or 3.11 with PyTorch 2.1. The paper's
original experiments used Python 3.8 and PyTorch 1.13.1. Numerical results may
vary across software versions and hardware platforms.
