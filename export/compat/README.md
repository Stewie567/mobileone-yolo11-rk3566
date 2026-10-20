# MobileOne checkpoint compatibility

The author-designated training source supplies SEBlock, MobileOneBlock and the project-specific MobileOne stage wrapper. The designated exporter has matching class/function ASTs. Use this snapshot only to reconstruct a separate compatible checkout; do not overwrite an existing deployment export project automatically.

SEBlock and MobileOneBlock computational ASTs match Apple ml-mobileone after removal of docstrings. The file header identifies Apple and RepVGG terms, which are retained separately from the project AGPL license. The stage wrapper is adapted. See ../../provenance/mobileone_upstream.json and ../../NOTICE.md.

This snapshot does not replace the required Rockchip export_rknn path or establish an exact revision for the complete external exporter fork.
