# CLINC150 Intent Classification

This repository contains `KD04403_NLP_Group_ASM_Coding_Group_15.ipynb`, a Jupyter notebook that trains and compares intent classifiers using the [CLINC150 OOS dataset](https://github.com/clinc/oos-eval).

The notebook:

- Downloads the CLINC150 train, validation, and test splits, including out-of-scope (`oos`) queries.
- Maps 150 in-scope intents plus `oos` to 151 class IDs.
- Creates baseline centroid classifiers using frozen embeddings from BERT and DistilBERT.
- Fine-tunes BERT Base and DistilBERT as 151-class sequence classifiers.
- Compares accuracy, macro precision/recall/F1, in-scope F1, and OOS detection.
- Benchmarks inference latency, throughput, memory usage, and model size.
- Provides single-query, batch, and interactive intent prediction.

A GPU is recommended for model training and benchmarking, but the notebook detects and uses CPU automatically when a GPU is unavailable.

## Requirements

- Python 3.9 or newer
- JupyterLab, Jupyter Notebook, or Google Colab
- Internet access for downloading the dataset and Hugging Face model checkpoints

Install the Python dependencies:

```bash
pip install numpy pandas requests torch matplotlib seaborn scikit-learn transformers datasets accelerate ipywidgets
```

## Run the Notebook

### Jupyter locally

```bash
git clone https://github.com/mzj4213/2627-nlp-asm.git
cd 2627-nlp-asm
jupyter lab
```

Open `KD04403_NLP_Group_ASM_Coding_Group_15.ipynb`, choose a Python 3 kernel, and run all cells from the top.

### Google Colab

1. Upload `KD04403_NLP_Group_ASM_Coding_Group_15.ipynb` to Colab.
2. Run this in a first code cell if the packages are not already installed:

   ```bash
   %pip install numpy pandas requests torch matplotlib seaborn scikit-learn transformers datasets accelerate ipywidgets
   ```

3. Optionally enable a GPU under **Runtime > Change runtime type > T4 GPU**.
4. Use **Runtime > Run all**.

The notebook downloads `bert-base-uncased`, `distilbert-base-uncased`, and the CLINC150 dataset automatically. No manual dataset setup is required.

## Generated Outputs

Running the complete notebook creates model directories and result files in the current working directory:

- `models/distilbert-clinc150/`
- `models/bert-base-clinc150/`
- `label_mapping.json`
- `evaluation_summary.json`
- `clinc150_model_comparison.csv`
- `clinc150_combined_model_comparison.csv`
- `clinc150_computational_performance.csv`
- `clinc150_computational_performance.json`

## Inference

After training, set `SELECTED_MODEL` in the inference section to `"distilbert"` or `"bert"` and run the inference cells. The notebook supports:

- `predict_intent(query, top_k=5)` for a single query and top predictions
- `predict_batch(queries)` for a list of queries
- An interactive text box for notebook-based classification
