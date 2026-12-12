# DGeoRank

**Test-Time Semantic Anchoring of Visual Geometry for Zero-Shot Recognition**

See Section V-A, *Evaluation Protocols* and *Implementation Details*, for the configuration selection rules. Use `--profile main` for Table II, `--profile validation` for the held-out comparison in Table III, and `--compare-readouts` with `main` for Fig. 3.

## Environment

Use Python 3.11 or later, a C compiler available as `cc`, and CUDA for feature extraction.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
hf download google/vit-base-patch16-224-in21k config.json preprocessor_config.json model.safetensors \
    --revision b4569560a39a0f1af58e3ddaf17facf20ab919b0 --local-dir backbone
```

## Data and features

Place each dataset under `images/DATASET/` with its class directories. Put `att_splits.mat` and `res101.mat` from the [benchmark splits](https://datasets.d2.mpi-inf.mpg.de/xian/xlsa17.zip) in `splits/DATASET/`. Add [sent_splits.mat](https://github.com/Hanzy1996/CE-GZSL/blob/7bf5358ac4727ea1dc2dc9dec2f453b014500bd8/data/CUB/sent_splits.mat) to `splits/CUB/`. Set `ds` to `AWA2`, `CUB` or `SUN`.

```sh
ds=CUB
for role in train test; do
    python -m dgeorank.prepare "$ds" --splits "splits/$ds" --images "images/$ds" \
        --backbone backbone --out "data/$ds" --role "$role"
done
```

## Reproduce Tables II and III

```sh
for profile in main validation; do
    python -m dgeorank config "$ds" --profile "$profile"
    for protocol in CZSL GZSL; do
        python -m dgeorank evaluate "$ds" "$protocol" --profile "$profile" --data "data/$ds"
    done
done
```

## Save predictions without loading evaluation labels

```sh
python -m dgeorank predict "$ds" GZSL --profile main --data "data/$ds" \
    --predictions "runs/$ds/main_GZSL.npz"
```

## Reproduce Fig. 3

```sh
for protocol in CZSL GZSL; do
    python -m dgeorank evaluate "$ds" "$protocol" --profile main --data "data/$ds" --compare-readouts
done
```

## Refit the routing gate on the training folds

```sh
python -m dgeorank.calibrate "$ds" --profile main --data "data/$ds" --out "runs/$ds/routing.json"
python -m dgeorank evaluate "$ds" GZSL --profile main --data "data/$ds" --routing "runs/$ds/routing.json"
```
