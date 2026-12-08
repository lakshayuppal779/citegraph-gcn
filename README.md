# CiteGraph -- Citation Network-Based Research Paper Classification

CiteGraph is a machine learning project that classifies scientific
research papers into **seven research topics** using the **Cora citation
network**. It compares a Random Forest baseline with a two-layer Graph
Convolutional Network (GCN), then exports the trained GCN to ONNX for
inference through a FastAPI application.

## Live Demo

**[Open CiteGraph](https://citegraph-gcn.onrender.com)**

## Overview

In the Cora dataset: - Each research paper is represented as a **node**
in a graph. - Citation relationships are represented as **edges**. -
Each paper has a 1,433-dimensional binary word-feature vector. - The
task is to classify each paper into one of seven topics.

The project explores whether combining paper features with
citation-network information improves classification compared with a
feature-based baseline.

## Models

### 1. Random Forest baseline

-   Uses the Cora paper-word feature vectors.
-   Applies `TfidfTransformer` to reweight the binary word indicators.
-   Trains a `RandomForestClassifier`.
-   Evaluates using Accuracy and Macro-F1.

### 2. Two-layer Graph Convolutional Network (GCN)

-   Uses node features and citation edges.
-   Applies two `GCNConv` layers with ReLU activation and dropout.
-   Trains with cross-entropy loss and Adam.
-   Uses the validation set for early stopping.
-   Evaluates using Accuracy and Macro-F1.

## Cora Classes

    Class ID Research topic
  ---------- ------------------------
           0 Case-Based
           1 Genetic Algorithms
           2 Neural Networks
           3 Probabilistic Methods
           4 Reinforcement Learning
           5 Rule Learning
           6 Theory

## Tech Stack

-   Python
-   PyTorch
-   PyTorch Geometric
-   Scikit-learn
-   NumPy and Pandas
-   Matplotlib and Seaborn
-   NetworkX
-   ONNX
-   ONNX Runtime
-   FastAPI

## Repository Structure

``` text
CORA-Project/
├── main.py
├── cora_citation_network_classification.ipynb
├── simple_gcn_cora.onnx
├── requirements.txt
├── .gitignore
└── static/
    └── index.html
```

The Cora dataset is downloaded by PyTorch Geometric when required and is
not intended to be committed to the repository. The ONNX model file is
required by the API at startup.

## Run Locally

### 1. Clone the repository

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd CORA-Project
```

### 2. Create and activate a virtual environment

**Linux / macOS**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

``` powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

If you do not have a `requirements.txt` yet, install the API
dependencies:

``` bash
pip install fastapi uvicorn numpy onnxruntime torch torch-geometric
```

For running the training notebook, also install:

``` bash
pip install scikit-learn pandas matplotlib seaborn networkx jupyter onnxscript
```

### 4. Start the FastAPI application

Make sure `simple_gcn_cora.onnx` is present in the project root, then
run:

``` bash
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

Interactive API documentation: `http://127.0.0.1:8000/docs`

## API Endpoints

  -----------------------------------------------------------------------
  Method                  Endpoint                Description
  ----------------------- ----------------------- -----------------------
  GET                     `/`                     Serves the frontend if
                                                  the `static/` directory
                                                  is available; otherwise
                                                  returns service status.

  GET                     `/health`               Returns API health and
                                                  ONNX Runtime execution
                                                  providers.

  GET                     `/info`                 Returns model metadata,
                                                  input/output details,
                                                  feature dimension, and
                                                  class mapping.

  POST                    `/predict`              Predicts classes for a
                                                  custom graph supplied
                                                  through node features
                                                  and optional edge
                                                  indices.

  POST                    `/predict/cora_node`    Predicts selected
                                                  node(s) from the Cora
                                                  dataset using their
                                                  node indices.
  -----------------------------------------------------------------------

### Example request: Predict Cora nodes

``` json
{
  "node_indices": [0, 10, 25]
}
```

Send this JSON body to:

``` text
POST /predict/cora_node
```

### Example request: Predict a custom graph

The `/predict` endpoint expects: - `node_features`: a list of node
feature vectors, each containing exactly 1,433 values. - `edge_indices`:
optional edge list in `[2, number_of_edges]` format.

If `edge_indices` is omitted, the API creates self-loops for the
supplied nodes. For meaningful graph-based predictions, provide the
actual graph connectivity.

## Model Export and Inference

The trained GCN is exported from the notebook to `simple_gcn_cora.onnx`.
The FastAPI service loads this model using ONNX Runtime with the CPU
execution provider, allowing inference without loading the PyTorch model
for the prediction step.

## Evaluation

The notebook compares both models using: - **Accuracy:** proportion of
correctly classified papers. - **Macro-F1:** F1 score calculated per
class and averaged equally across all seven classes.

The notebook generates model comparison results and confusion matrices.
Results may vary with package versions, hardware, and training runs.
Refer to the notebook outputs for the results from the recorded run.

## Notes

-   The API expects 1,433 features per node.
-   The `simple_gcn_cora.onnx` file must exist at the project root for
    the API to start.
-   The `/predict/cora_node` endpoint downloads or loads the Cora
    dataset through PyTorch Geometric; the first request may take longer
    if the dataset is not already cached.
-   The project uses the standard Cora benchmark dataset and split.
-   The GCN uses citation relationships through message passing; this
    demonstrates association in the graph and does not imply that
    citations cause a paper's topic.

## Future Improvements

-   Compare performance across multiple random seeds and report mean and
    standard deviation.
-   Experiment with other citation datasets such as CiteSeer and PubMed.
-   Compare GCN with additional graph-learning approaches.
-   Improve validation, input handling, and deployment monitoring.

## Disclaimer

This project is developed for educational and research purposes to demonstrate the application of Graph Neural Networks in citation network analysis and research paper classification.

The model is trained and evaluated using the publicly available Cora benchmark dataset. Predictions are based on learned patterns in the dataset and should not be considered authoritative classifications of research papers.

The project is not intended to replace expert academic judgment.
