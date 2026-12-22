# Row-level outputs for Airlines and HIGGS

[Replication release v1.2.0](https://github.com/gangqipengye-hub/tabular-ranking-calibration/releases/tag/v1.2.0) supplies the archived predictions for *Choosing Tabular Classifiers Under a Calibration Error Limit*. The [v1.8.0 analysis](https://github.com/gangqipengye-hub/tabular-ranking-calibration/releases/tag/v1.8.0) reuses the unchanged v1.2.0 row ZIP. Its 80 original NPZ files cover the six task and seed combinations. Keep the release checksums outside the analysis directory. The [selection-source replay](POOL_RESULTS.md), half-split validation, original-partition check and two refit checks read the intact ZIP. For programs that take a directory, extract only the original_npz/ subtree so neither internal checksum manifest replaces the other.

## How the files fit together

The archive contains 80 original NumPy NPZ files with a combined payload of 1,581,112,996 bytes, this guide and `SHA256SUMS.txt`. The computational methods and summary results are maintained in the separate reproducibility package. This archive contains no training code, model checkpoints, original feature tables, regenerated bootstrap scores or resampling weights.

Use the same row order for all predictors and all seeds of a task. All array positions are zero-based. Read the arrays with `numpy.load(path, allow_pickle=False)`. Each task has three training seeds, 42, 102 and 202.

- Two `rows.npz` files hold `id_train`, `id_stop`, `id_cal`, `id_test` and the corresponding binary labels `y_train`, `y_stop`, `y_cal`, `y_test`. The four partitions contain 9,000,000 or 10,000,000 training rows, 250,000 stopping rows, 250,000 calibration rows and 500,000 test rows per task.
- Forty-eight predictor files contain `z_stop`, `z_cal` and `z_test` logits and test probabilities `p_raw`, `p_temperature` and `p_isotonic`. Each task and seed has seven ranked classifiers plus `OOF-XGBoost-Ens`, the five-fold prior used as a separate control.
- Thirty fold files contain the held-out training margins `hold` and their offsets `hold_idx` into the corresponding training partition, with `stop`, `cal` and `test` margins for the three outer partitions. To map a held-out case back to its source position, use `id_train[hold_idx]`. The prior uses out-of-fold margins for training cases and the mean of the five margins for each outer case.

## Sources, transformations and terms

**Airlines.** [OpenML 42728, Airlines_DepDelay_10M, version 1](https://www.openml.org/d/42728) cites the US Bureau of Transportation Statistics as the original source. Its [OpenML record](https://www.openml.org/api/v1/json/data/42728) lists CC0. The study used the [Parquet release](https://data.openml.org/datasets/0004/42728/dataset_42728.pq), with SHA-256 `cecbd882816be5936646a75b59416b57240e3be0addc3cc8255449632390d6d2`. We thresholded the recorded DepDelay field at 15 without converting its units. The [BTS field dictionary](https://transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ) describes minutes and the OpenML description mentions seconds. The executable rule is DepDelay >= 15. The experiment kept original Parquet row positions, made stratified partitions, encoded flight attributes and produced model outputs.

**HIGGS.** D. Whiteson deposited [HIGGS at the UCI Machine Learning Repository in 2014](https://doi.org/10.24432/C5V312). The original study was by P. Baldi, P. Sadowski and D. Whiteson. The [UCI dataset record](https://archive.ics.uci.edu/dataset/280/higgs) identifies [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) as the source license. Preserve attribution, the license link and a description of changes when sharing covered material. This study used [the jxie/higgs Parquet release](https://huggingface.co/datasets/jxie/higgs/tree/d53733cf80e5059f189f38c1b542d581377629a0). It kept the binary labels and the supplied test partition, divided the ordered training rows into training, stopping and calibration subsets, and recorded row positions, logits, fold margins and probabilities. Row positions follow the ordered training shards followed by the dedicated test shard. The companion analysis records the resolved filenames and hashes in `higgs_resolution.json`.

The source terms above apply to their respective materials. They do not assign a blanket license to the mirror, the study code or the derived outputs. Respect the applicable source terms and retain attribution when redistributing covered material.

## Verification, replay and training

1. Verify the archive with `python -B tools/package_rows.py --verify row_outputs.zip` using the companion packaging script. It checks the exact path list, byte counts and hashes against a pinned inventory and reads each member to the end. Alternatively, after extraction into an empty directory, run `sha256sum -c SHA256SUMS.txt` from its root. The text manifest covers the 80 payloads and this guide. It cannot cover itself.
2. For a replay of the saved fits, use `original_npz/` as the input root, with `airlines/` and `higgs/` directly below it. Follow the separate reproducibility guide and write derived files to a fresh workspace. For the joint sensitivity calculations, use the same test multiplicities across all three seeds of each task. Calibration refits use separately sampled calibration rows and the stored logits. The labels of the test cases are reserved for evaluation.
3. For fresh training, prepare a separate working copy with the command `python -B tools/prepare_training.py ../fresh-training`. This installs the corrected HIGGS filename mapping in that copy. Use the documented software versions and a fresh output directory. Record a new inventory. The original replay checks expect the exact files listed here. A new fit can produce different bytes even with the same seeds. Keep both inventories separate.

## Payload inventory

The SHA-256 values below cover the original NPZ bytes. Paths are relative to the archive root. The canonical inventory digest is `20d3d433af40fe929b9c96a0bf57968ad1ce334d3bf9696bd385788a858e7391`.

| Relative path | Bytes | SHA-256 |
|---|---:|---|
| `original_npz/airlines/102/CatBoost.npz` | 20001504 | `022e18618e517714152a65e94c908fd50c99de1a054750c43078606bdf467894` |
| `original_npz/airlines/102/GPR-Net.npz` | 16001504 | `60f84569c53ec52b601006d3f29dd30dfc39df40092723763413b4f79796519c` |
| `original_npz/airlines/102/LightGBM.npz` | 20001504 | `e9067c1bf71ec4517aba73097f729f2211aa16ba190e9ca6ab082124dc0c4b2c` |
| `original_npz/airlines/102/OOF-XGBoost-Ens.npz` | 16001504 | `dbaa180e8a73aefc78fe09744a4771c383fe963202896f21d8d47253196b3d5c` |
| `original_npz/airlines/102/PLRResNet.npz` | 16001504 | `6cdbfbd0cd14aa14b43952ce2828c0eaaea03040de3c094cc51058852d045c4f` |
| `original_npz/airlines/102/TabularMLP.npz` | 16001504 | `2afec1d713abeb7387b26220552679cfb3b5c800624d29616599f1962ac6696e` |
| `original_npz/airlines/102/TabularResNet.npz` | 16001504 | `abd7863f8c60a8eba658ae798f4d5dfa0ef4b198093ddd443f50385070834f32` |
| `original_npz/airlines/102/XGBoost.npz` | 16001504 | `c4f3b8c943ecdceb781f7c3278fe8a16ed837ed11ccce5a1773e1eed78e4f2a3` |
| `original_npz/airlines/102/folds/fold0.npz` | 18401228 | `bdf6977e267271982ebac5b0470b8f8508e6bd82ec956b6d4decdb698b8b7bb3` |
| `original_npz/airlines/102/folds/fold1.npz` | 18401228 | `9d37d833c8cd6a682ad4c958338defd29baee6c263589eae1753db6bd27afc92` |
| `original_npz/airlines/102/folds/fold2.npz` | 18401228 | `c3b0d7e4c67ae76a02f76c67dd7943ae2a148c9913ffaf1ab2dae15ac96db63a` |
| `original_npz/airlines/102/folds/fold3.npz` | 18401228 | `dcb34d87f43524410333f05544f9a686ca981a9cf878b9e44cc64c828236b380` |
| `original_npz/airlines/102/folds/fold4.npz` | 18401228 | `fde3fabf317937662ad3b25998103d6db981c01d6e6ba5b0e24ed7029bb367b6` |
| `original_npz/airlines/202/CatBoost.npz` | 20001504 | `127b8a321d6ec0d1fac8f7ca92524dfdef5bc84ca5f532acc6c8c72cc3f2ad54` |
| `original_npz/airlines/202/GPR-Net.npz` | 16001504 | `6cc0642cc913752ddf82b564478930a256346b0d43bcafde6681782b2131eb5d` |
| `original_npz/airlines/202/LightGBM.npz` | 20001504 | `976850bc9611a86fdf820c2094153b8f774cac7aac9dd9554ec3fcd79e526083` |
| `original_npz/airlines/202/OOF-XGBoost-Ens.npz` | 16001504 | `e212f668584163b50c0a8e9c54341f2b87f21211eeaf89cea62e4aa881775f68` |
| `original_npz/airlines/202/PLRResNet.npz` | 16001504 | `df41eb9cfcc01e1342da143b0ecdf6ca4284bb0d1d46235dd334d1cce854247a` |
| `original_npz/airlines/202/TabularMLP.npz` | 16001504 | `c3208f75dfecb1554f9d3a1c79cb457760e2c5248ca9b20116618ac52200c7d0` |
| `original_npz/airlines/202/TabularResNet.npz` | 16001504 | `d3b375a238c7eeb4d63de72780cfff68d74c6e7bd3ddf6dd16ce12a78f240cf8` |
| `original_npz/airlines/202/XGBoost.npz` | 16001504 | `7f2bec6358fc9aba53ad146afd1a9d4d5ee4975216bb8f1fa621a7385cf98068` |
| `original_npz/airlines/202/folds/fold0.npz` | 18401228 | `244f1c94535cedfd86f69360b843e267a3afee48a7ecbef49b90ad8fc81af207` |
| `original_npz/airlines/202/folds/fold1.npz` | 18401228 | `d974374c8759f7cbf8ba37728968ec09c955f2d8325ee409a2fda8f5bb9387dc` |
| `original_npz/airlines/202/folds/fold2.npz` | 18401228 | `46b65f469cb63ea80f7ac11dd93040672552960599ef22eeedb6a3edb31295bf` |
| `original_npz/airlines/202/folds/fold3.npz` | 18401228 | `6095da57eed0a2d744d0c626502a35d1548f05bf987ae3e9f936126f2d17dadc` |
| `original_npz/airlines/202/folds/fold4.npz` | 18401228 | `9d92c7d88633fcbfbe67d60b2dbbdc4add1f4d60c2cb31d4b2ec634390fce5cf` |
| `original_npz/airlines/42/CatBoost.npz` | 20001504 | `7c804f2e77a768dc4d11b83e1b8b452a2e544d1488d65d2b39abc8308fd0fba7` |
| `original_npz/airlines/42/GPR-Net.npz` | 16001504 | `6c3767e5db78d6c166bd0cf779d0f37012365045958945b938cdd27f29c93e48` |
| `original_npz/airlines/42/LightGBM.npz` | 20001504 | `f88ca2560bea96de66e88523b320626961212ac3ad544bdb311cf8a4f9c5a715` |
| `original_npz/airlines/42/OOF-XGBoost-Ens.npz` | 16001504 | `a17e863aa6a41ccf7c8780ca596ecbc2b829430f72ea541129576669dd025bc7` |
| `original_npz/airlines/42/PLRResNet.npz` | 16001504 | `00cd0036c8ca10de61287e2fa48d838a8d1e3098f90a654047e2f5c59fd9e4ad` |
| `original_npz/airlines/42/TabularMLP.npz` | 16001504 | `fa3e97c835b16e1b2afc3a4e938da05abf760c72ffdd14c1ddf94e2b24219f88` |
| `original_npz/airlines/42/TabularResNet.npz` | 16001504 | `17bdf57f2d2d3dff899ea68006d7eb7104d95f4cd5765897301aafef6811deb2` |
| `original_npz/airlines/42/XGBoost.npz` | 16001504 | `f0b2a7b2d9d1d19ccd60820818247e155e03d38159fdebb22cd527ad4e6161e3` |
| `original_npz/airlines/42/folds/fold0.npz` | 18401228 | `9aed4f3f329128bda2c2b722915574ca21fe4d18869d604a0ea6a9d793a754a5` |
| `original_npz/airlines/42/folds/fold1.npz` | 18401228 | `05e4d06bc8154b38216927887dafca49621f438712c6d667929967432ee81126` |
| `original_npz/airlines/42/folds/fold2.npz` | 18401228 | `2198739f978c5cb9453bf0261823b44ad4660190ad2c22327607fdaf3768cd13` |
| `original_npz/airlines/42/folds/fold3.npz` | 18401228 | `e95720e8dabe299854fecbe462e5460c7ba70ae82f1ba761e253d9f381cb9ba5` |
| `original_npz/airlines/42/folds/fold4.npz` | 18401228 | `e956d85d98b5494b63a20e917aeaa3320cd6c8fcb1299e5febb46d8d962037ae` |
| `original_npz/airlines/rows.npz` | 90001982 | `9c44cd39089d69ff0d48e057546413af7fb7c734a47b129da30112c26f5474fa` |
| `original_npz/higgs/102/CatBoost.npz` | 20001504 | `9301589002d73e418e204061dd5f4f134e53114c40f769aee1b0adcfbd830ca7` |
| `original_npz/higgs/102/GPR-Net.npz` | 16001504 | `9e70ef7925e8bd372404bb3b7d0a0f1ad75d04f9f86bb8dd01cfef33751f1e2a` |
| `original_npz/higgs/102/LightGBM.npz` | 20001504 | `672d46dc97c8113efdd0d6c4afa90249c34883be50d2e6bc69149e754bd50172` |
| `original_npz/higgs/102/OOF-XGBoost-Ens.npz` | 16001504 | `575010948ac0cdd04ce6fb608fb56596432723bea9e2a398454c7b45abd81774` |
| `original_npz/higgs/102/PLRResNet.npz` | 16001504 | `021786e0224404ecb2104538b7480779df8c5985e494161a15bd72d924662dc5` |
| `original_npz/higgs/102/TabularMLP.npz` | 16001504 | `ec4875f484d26250138fef00394b2b1714ab3ecaa56b786e03d8e04d4394b918` |
| `original_npz/higgs/102/TabularResNet.npz` | 16001504 | `fc11adb90834009b166a9515bdbac60e238935828f95c90670c275c9feb1702a` |
| `original_npz/higgs/102/XGBoost.npz` | 16001504 | `5a5abcabf30c956eb98486e124581afeefb8861ce1ce4c2fca7bc9751aca28b9` |
| `original_npz/higgs/102/folds/fold0.npz` | 20001228 | `b6278221e23afb68d2e2e1335931d773600e17bc3d2e15e64e2df34083899cc4` |
| `original_npz/higgs/102/folds/fold1.npz` | 20001228 | `73135334237001cfdd5a632d01b69ed4b57aea25930de9aa5b43291c90a3e047` |
| `original_npz/higgs/102/folds/fold2.npz` | 20001228 | `ca063ead476b6d266e8082d1ca9b9c663ed7edd615de1dc643728796f79b83a5` |
| `original_npz/higgs/102/folds/fold3.npz` | 20001228 | `70cec60e5c435a7da46a2644484078b454d3a847d70170ac057421ba3dd1e739` |
| `original_npz/higgs/102/folds/fold4.npz` | 20001228 | `177e8628a81ffc45558761b4120bfa19ff6c9ade17b0cd46b283a466844122d3` |
| `original_npz/higgs/202/CatBoost.npz` | 20001504 | `7b176b9a4287f9022f857133d37b0d8646635d1b69128247d07abc6055f0fe56` |
| `original_npz/higgs/202/GPR-Net.npz` | 16001504 | `964205f5817b97491464a29233f23aea664f5eb2792f1611071ad866988aa105` |
| `original_npz/higgs/202/LightGBM.npz` | 20001504 | `d37e55ef2f4c41ecbb5d193ddfade014a70a1b280c330a983f2cd10cc42d3da6` |
| `original_npz/higgs/202/OOF-XGBoost-Ens.npz` | 16001504 | `4aea054d7d4af9bc802751f796911a6055b1e118a88013f8d2a7aa73784a2111` |
| `original_npz/higgs/202/PLRResNet.npz` | 16001504 | `0da383d27b483bf479fb6defb8dfaf1fbaf9b84467d66256301fc9dc9221b816` |
| `original_npz/higgs/202/TabularMLP.npz` | 16001504 | `764d5f5fb5802b41b55ee68ad74dc2633b097660cfd9cd793e889a15671c5d07` |
| `original_npz/higgs/202/TabularResNet.npz` | 16001504 | `46a8c029edbb2a0fe667127ee07ac99cdf5abe374331ae49d74aac83adda7067` |
| `original_npz/higgs/202/XGBoost.npz` | 16001504 | `4e7ad60a33857aaae60c4849d65ef28d192eb25b1d7b652be68399e5b743629e` |
| `original_npz/higgs/202/folds/fold0.npz` | 20001228 | `7d7eaf909c0f617cedad4601ff9da0bc4db18a5e385c9c52845a007c9f1e6198` |
| `original_npz/higgs/202/folds/fold1.npz` | 20001228 | `19875c4f8c3a35cc3d43ac48cbb3dd8b800ac400aacdb393d47a8b3243aa6566` |
| `original_npz/higgs/202/folds/fold2.npz` | 20001228 | `7324be9dea756abf3e85c6bd08a81a30021c7022f5ab6d3a191dc7fd7c43da83` |
| `original_npz/higgs/202/folds/fold3.npz` | 20001228 | `5bfe20528958c127c1be7f0df20d78b811b99f022a2557f38503caa32eb4fbcf` |
| `original_npz/higgs/202/folds/fold4.npz` | 20001228 | `21ba01d5e2fab7a98996cbdde93de8bd667ee2371e48c16d140c7d51aaedcca3` |
| `original_npz/higgs/42/CatBoost.npz` | 20001504 | `0f0eed980ebd9a7f5f900af0c10e7cd7202f57330dfbb88345ff7ff751d44aed` |
| `original_npz/higgs/42/GPR-Net.npz` | 16001504 | `9275f7faca26b48d37a73a176bb6710def9456ce5f5aada26d7c1e71b1954d1d` |
| `original_npz/higgs/42/LightGBM.npz` | 20001504 | `afa0f98a599c8200b9faaf1e5d9244c327afbc738aaba334a58cf338e778c33d` |
| `original_npz/higgs/42/OOF-XGBoost-Ens.npz` | 16001504 | `4e32546ca24a17fe6a6d26050428570608240b48866c3e6c5ad314523518a2d7` |
| `original_npz/higgs/42/PLRResNet.npz` | 16001504 | `a268d770848de1beb0e45e72eeea4edc070764c64abed589128062105e4d7bf5` |
| `original_npz/higgs/42/TabularMLP.npz` | 16001504 | `049f1fe6307ddfd10d18870690237ca4f3dc969251c99d4227bc3049969961e0` |
| `original_npz/higgs/42/TabularResNet.npz` | 16001504 | `5318946773706be58988d9b68d74b003dfdb07e5986ee1e15a1c872ebb33b84f` |
| `original_npz/higgs/42/XGBoost.npz` | 16001504 | `e12a1abe8fd60eb79bd1a5c24241660a6bde6282aa83986478762b60c6a02749` |
| `original_npz/higgs/42/folds/fold0.npz` | 20001228 | `2bfd8a5452ec602ff9cc4ddeab8a75f2aaad8417c4517fea7dd42b5189935116` |
| `original_npz/higgs/42/folds/fold1.npz` | 20001228 | `15a97de9984f2c2f99003439f3fb5c9764d848f4c2214504ba6d713e5173a433` |
| `original_npz/higgs/42/folds/fold2.npz` | 20001228 | `21e9e2e612aea20605c8d8e29f149e8a3e4f36bd14c12cceaf864fe721a8b86e` |
| `original_npz/higgs/42/folds/fold3.npz` | 20001228 | `9da7cbe09a12ccce66b223696cf40df2ef1bf2bbca8f099a9931c7a0c53ad01a` |
| `original_npz/higgs/42/folds/fold4.npz` | 20001228 | `48ce8aadbeed852f5219fbda64c7740985834cd76b02aa4ba64f2f73d124c3b7` |
| `original_npz/higgs/rows.npz` | 99001982 | `dbb18abb2ff9c5b6a7d2640389f71e34b243933f932a3134092bfeb3e5e83fb4` |

See [VALIDATION.md](VALIDATION.md) for the added post hoc HIGGS subset and fixed-pool replays. The 21 raw prediction vectors use this same archive.
