# DGeoRank

**Anchoring Visual Geometry with Class Semantics for Zero-Shot Recognition**

DGeoRank transfers class descriptors into visual densities. Quantile marginals score queries, Gaussian marginals select image anchors, and paths to those anchors complement graph diffusion. Atlas reranks unseen candidates on the same graph. In GZSL, a calibrated gate selects between a seen centroid and the refined unseen candidate.

## Benchmark results

Mean per-class top-1 accuracy (%). CZSL uses the unseen-only cohort. 
| Dataset | CZSL | U | S | H |
|---|---:|---:|---:|---:|
| [AWA2](configs/AWA2.json) | 90.2 | 84.4 | 95.9 | 89.8 |
| [CUB](configs/CUB.json) | 94.3 | 89.2 | 84.8 | 87.0 |
| [SUN](configs/SUN.json) | 83.9 | 68.9 | 59.0 | 63.6 |

**Density, graph, Atlas, and routing hyperparameters are screened on validation folds formed from held-out seen training classes.** The final routing settings are selected on separate confirmation folds and frozen before official evaluation. Table II reuses the geometry and Atlas settings selected by official CZSL and GZSL scores in the earlier comparison of the validation-screened shortlist and a fixed reference.

Run `python -m dgeorank config CUB` to inspect the saved settings.

## Data

Use Python 3.11 or later and a C compiler available as `cc`. The encoder is frozen ViT-B/16 at 384 px. Use CUDA for feature extraction and run the density and graph stages on CPU.

```sh
python -m pip install -r requirements.txt
hf download google/vit-base-patch16-224-in21k config.json preprocessor_config.json model.safetensors \
    --revision b4569560a39a0f1af58e3ddaf17facf20ab919b0 --local-dir backbone
```

Place images under `images/DATASET/` and retain their class directories. Put `att_splits.mat` and `res101.mat` in `splits/DATASET/`. Add `sent_splits.mat` for CUB to use the 1,024-dimensional class descriptions. [Benchmark splits](https://datasets.d2.mpi-inf.mpg.de/xian/xlsa17.zip) · [CUB descriptors](https://github.com/Hanzy1996/CE-GZSL/blob/7bf5358ac4727ea1dc2dc9dec2f453b014500bd8/data/CUB/sent_splits.mat)

The [split definitions](configs/splits.json) list the duplicate training rows removed in the paper. All official test rows are retained. Training and evaluation read the resulting four visual views in official row order.

## Fit and evaluate

```sh
for role in train test; do
    python -m dgeorank.prepare CUB --splits splits/CUB --images images/CUB \
        --backbone backbone --out data/CUB --role "$role"
done

python -m dgeorank evaluate CUB CZSL --data data/CUB
python -m dgeorank evaluate CUB GZSL --data data/CUB
```

Evaluation fits the density models and Atlas from the seen training images, builds the graph on the unlabeled evaluation cohort, and scores the predictions with the official labels. Use `--predictions runs/CUB/GZSL.npz` to save predictions, `--without-atlas` for the base readout, or `--compare-readouts` for the matched geometric inference comparison.

GZSL uses the saved routing coefficients by default. The following commands refit the gate on the 20 training calibration folds and evaluate it.

```sh
python -m dgeorank.calibrate CUB --data data/CUB --out runs/CUB/routing.json
python -m dgeorank evaluate CUB GZSL --data data/CUB --routing runs/CUB/routing.json
```
