# Signature forgery detection

## Problem
Checking signatures by hand is slow and subjective. Given one known genuine
signature (reference) and a new one (questioned), this service returns a
similarity score and flags possible forgeries, so a person knows what to review.
It is a course demo trained on a small dataset. Do not use it to decide real
banking or legal cases.

## Data
CEDAR: 55 people, each with 24 genuine and 24 forged signatures.
Download it from Kaggle (search "CEDAR signature") and unzip into `data/`.
Files must be named like `original_1_1.png` and `forgeries_1_1.png`
(any subfolders are fine).

## Approach
Siamese ResNet18 (pretrained), classifying the absolute difference of two
embeddings. People are split into train, validation and test, so test signers
are unseen. The threshold is the equal error rate point on validation.

## Setup (Python 3.11)
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements-train.txt

## Train
    jupyter notebook notebook.ipynb   # EDA and tuning, writes best_params.json
    python train.py                # final model, saved to model/

## Run locally
    uvicorn predict:app --port 9696
    python test.py data/full_org/original_1_1.png data/full_forg/forgeries_1_1.png
Interactive docs: http://localhost:9696/docs

## Docker
    docker build -t signature-service:v1 .
    docker run --rm -p 9696:9696 signature-service:v1

## Kubernetes (kind)
    kind create cluster
    kind load docker-image signature-service:v1
    kubectl apply -f k8s/deployment.yaml
    kubectl rollout status deployment/signature
    kubectl port-forward service/signature 9696:80
Then run test.py as above.

## Deployment proof
![Service running on kind](screenshot.png)

## EDA
See `notebook.ipynb`: class balance, image sizes, ink density, genuine and
forged examples, and mean and variation images.

## Model selection
3 epochs per run, compared by best validation AUC.

| lr | dropout | embedding | extra layer | val AUC |
|----|---------|-----------|-------------|---------|
| 1e-4 | 0.3 | 128 | no | **0.802** |
| 1e-4 | 0.3 | 128 | yes | 0.795 |
| 1e-4 | 0.3 | 256 | no | 0.791 |
| 3e-4 | 0.3 | 128 | no | 0.791 |
| 1e-4 | 0.5 | 128 | no | 0.787 |
| 1e-4 | 0.0 | 128 | no | 0.783 |
| 3e-5 | 0.3 | 128 | no | 0.756 |

## Results
Final model: first row above, 10 epochs, best epoch by validation AUC (0.855).

| Test AUC | Test EER | Test accuracy |
|----------|----------|---------------|
| 0.919 | 0.146 | 0.854 |

## Limitations
- Validation has only 7 people and test 8. Validation AUC swung from 0.64 to
  0.85 between epochs, so the test score could differ a lot with another split.
- Training loss falls to near zero while validation AUC does not improve
  steadily, which suggests overfitting.
- The model was trained and tested on CEDAR only. Other pens, scanners or
  signing styles will likely perform worse.
