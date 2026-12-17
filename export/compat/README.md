# MobileOne integration

The Apple block definitions and the project stage wrapper are kept in MobileOne.py. The setup script installs them into separate, locally generated training and export trees. Both parsers treat MobileOne as a base module with explicit input and output channels. The block count is the second argument after the output width and downsampling flag. Each configured stage contains a single depthwise and pointwise pair. The first two stages use multiple branches and the last two start in single-branch form. The reference program checks the effect of folding on three fixed training images.

See [the notices](../../NOTICE.md) for the terms on this component.
