# Data and fixed partitions

This page describes the top-level reference implementation and measurements. For the two-partition conveyor study, see the [article guide](PAPER.md) and [study package](../studies/conveyor-deployment/README.md).

## Conveyor images

Obtain **dataset-all**, version 1, [Roboflow Universe, zdzdzdfive workspace](https://universe.roboflow.com/zdzdzdfive/dataset-all-qtfpq/dataset/1), as a YOLO11 export. The distributed export notes identify the provider as “Provided by a Roboflow user”, give the version date as 27 February 2025 and record the export at 02:44 GMT on 16 April 2025. The [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) attribution comes from those notes. A web challenge prevented independent confirmation of the displayed license on the landing page during this audit. No source image is republished.

The export contains 2,252 square images at 640 × 640 pixels and 6,520 boxes. The numeric class IDs are interpreted as 0 block (material block), 1 foreign (foreign object), 2 hole and 3 crack. The export uses numeric names. These study labels leave class IDs, coordinates and channel order intact. All source files were under the export's training directory. Use the [fixed manifest](../data/belt/manifest.csv) for the experiment. It retains the existing assignment of 23 primary groups to 11 scene groups. A group is a visual scene identifier. The split archive used to verify assignments had SHA-256 `e77434df08c781a9bdc357e9339f1eb2bd39fbb8bf06205c08487d8cc09a1589`. The repository supplies the required assignments directly. The names of the files do not define the groups or splits.

| Split | Scenes | Images | Block | Foreign | Hole | Crack |
|---|---:|---:|---:|---:|---:|---:|
| Training | 2 | 1,489 | 2,884 | 1,500 | 321 | 283 |
| Validation | 2 | 541 | 182 | 849 | 0 | 53 |
| Test | 7 | 222 | 84 | 189 | 44 | 131 |

The four rightmost columns count boxes. The [group table](../data/belt/support.csv) also gives positive-image counts. Test group 0004 contains every test hole and crack. For leave-one-group-out analyses, the shared two-class measure covers foreign objects and material blocks. A four-class mean is undefined after removing 0004.

## Steel images

Use [NEU-DET, Kaggle mirror by zy12345, version 1](https://www.kaggle.com/datasets/zy12345/neudet). The license field is Unknown. Observe applicable permissions and provider access terms. The archive SHA-256 is `83ec71682d6d3f33be44dee70aeadbdb00fe840af7045b64355c8666ca0ab3ce`. [He et al.](https://doi.org/10.1109/TIM.2019.2915404) describe the detection dataset. This study retains the [fixed split](../data/neu/manifest.csv), independently of the directory partition inside the source archive.

Each nominal category contributes 240, 30 and 30 images to training, validation and testing. Images can carry boxes in other categories. In order, the six class names are crazing, inclusion, patches, pitted_surface, rolled-in_scale and scratches. The six strata describe filename categories and do not identify scenes. The [support table](../data/neu/support.csv) gives per-label counts. There are 3,352 training, 430 validation and 407 test boxes. Three redundant boxes within training files are collapsed by the training loader. Both training files patches_101 and patches_105 are kept. They share image bytes and carry different annotations.

XML objects retain source order. For each 200 × 200 image, multiply the midpoint of each coordinate pair and the corresponding differences by 1/200. No pixel is added to the extents. The converter preserves the floating-point operation order and line endings used in the fixed YOLO files. The [complete XML check](../data/neu/xml_check.csv) covers all 1,800 images. The manifest column `xml` records a preliminary comparison against a partial local XML collection. A missing entry in that column describes the partial collection only. The separate public archive supplied every XML record.

## Reconstruction and checks

Run these commands from the repository root. The first uses the published manifests only. The second accepts a folder or ZIP for each original source and writes verified copies for a new run.

```sh
python src/rebuild_data.py
python src/rebuild_data.py --belt /path/to/export --neu /path/to/NEU-DET.zip --materialize
```

The script checks SHA-256 for each image and detector label, decoded pixels, within-file duplicates, class support, the group map, calibration eligibility and the actual shuffled lists. It refuses a conflicting existing file. It also verifies the XML identities against the NEU archive. No export is modified. For a verification-only pass, omit `--materialize`.

The 64-bit perceptual hash uses the top-left 8 × 8 DCT block of a 32 × 32 grayscale image and a median threshold. Screening at Hamming distance at most six identified 1,497 cross-split conveyor pairs and none in NEU-DET. The conveyor screen flagged 986 training–validation pairs, 429 training–test pairs and 82 validation–test pairs. The 429 training–test pairs involved 24 distinct test images. Neither dataset has identical decoded images in different splits. Recurring backgrounds remain possible in distinct conveyor groups. The screen changed no assignments.

The [sampling rule](../protocol/sampling.md) fixes 500 distinct training images per dataset and a separate set of 35 conveyor validation images for the Normal diagnostics. The conveyor calibration set includes 414 images from group 0000 and 86 from 0001, with 118 hole boxes across 26 images. [Calibration lists](../data) and replay orders are validated from the manifest. Image identifiers in the de-identified measurement ledger use the first letters of dataset and split plus the zero-based, four-digit position in lexicographic filename order. The [board image ledger](../records/board/images.csv) maps these identifiers to source digests and presentation order.
