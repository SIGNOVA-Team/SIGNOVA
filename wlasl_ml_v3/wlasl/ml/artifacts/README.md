# artifacts/

The trained models that can be used without training again. One folder per vocabulary size:

```
artifacts/
  wlasl100/final.pt
  wlasl2000/final.pt      <- the model of the main experiment (when it is finished)
```

`src/wlasl_inference.py` loads the **largest** model it finds here (2000 > 1000 > 300 > 100), or the file you pass.

Create a file by training the final model and copying it:

```
python src/wlasl_train_final.py --processed processed2000 --out final_model2000 --name WLASL2000
copy final_model2000\final.pt artifacts\wlasl2000\final.pt        (Linux/macOS: cp)
```

A `final.pt` is a PyTorch dictionary with: the model name and settings, the weights, the class names
(`label_names`), `max_len`, the dataset name, how many clips it was trained on, and the **preprocessing
definition** (`preprocess`) it was trained with. The loader refuses a model whose feature layout or
preprocessing version differs from `src/wlasl_preprocessing.py`.
