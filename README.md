# Two-stage recommender system

A learning project that recommends musical instruments and accessories, built from raw
review files to a running web service. It uses the Amazon Reviews 2023 dataset.

**Two stages** means that a fast step first picks 100 candidates out of nearly
200,000 items, and a slower, more careful step then puts them in the best order.

```mermaid
flowchart LR
    A[Raw reviews] --> B[DuckDB warehouse]
    B --> C[Retrieval: two-tower and item-to-item]
    C --> D[Ranking: LightGBM]
    D --> E[Saved recommendations]
    E --> F[FastAPI service]
    F --> G[Monitoring]
```

## Results

Recall@10 is the share of the items a user went on to like that were in their top 10.
The questions and settings were fixed and committed before the test split was scored,
and the test split was scored once.

| Musical_Instruments, test split | Popular items | Final system |
|---|---|---|
| All 160,481 users | 2.29% [2.22, 2.36] | **2.55% [2.47, 2.63]** |
| 35,633 known users, known items | 1.07% [0.97, 1.16] | **2.34% [2.21, 2.49]** |

The brackets are 95% ranges. The final system beat popularity with all three random
starts.

What did not work: on the smaller All_Beauty dataset, few people come back, and a
simple popular list was as good as anything else or better in most runs. The final
system also cannot recommend items that have no reviews yet. See
[docs/stage_5.md](docs/stage_5.md).

## The stages

| Stage | What it does | Notes |
|---|---|---|
| 1 | Loads and cleans the data, and splits it by time | [stage_1.md](docs/stage_1.md) |
| 2 | Simple baselines to beat | [stage_2.md](docs/stage_2.md) |
| 3 | Two-tower retrieval in PyTorch | [stage_3.md](docs/stage_3.md) |
| 4 | Ranking with LightGBM | [stage_4.md](docs/stage_4.md) |
| 5 | Final evaluation | [stage_5.md](docs/stage_5.md) |
| 6 | Service, Docker and monitoring | [stage_6.md](docs/stage_6.md) |

## Run it

The commands are for Windows PowerShell. No GPU is needed.

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download the review and metadata files for Musical_Instruments from the
[dataset site](https://amazon-reviews-2023.github.io/), unpack them, and put
`Musical_Instruments.jsonl` and `meta_Musical_Instruments.jsonl` in `data/raw`. Then
build the warehouse:

```powershell
.venv\Scripts\python.exe src\pipeline.py Musical_Instruments
```

The notes for each stage give the commands that follow. Some of the tests read the
warehouses of both datasets, so they need All_Beauty as well:

```powershell
.venv\Scripts\python.exe -m pytest
```

## Data

The data is not included in this repository. It comes from
[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), collected by the McAuley
Lab, and has its own terms. This is a non-commercial learning project. It is not
connected to or approved by Amazon.

> Yupeng Hou, Jiacheng Li, Zhankui He, An Yan, Xiusi Chen, Julian McAuley.
> *Bridging Language and Items for Retrieval and Recommendation.* 2024.
> [arXiv:2403.03952](https://arxiv.org/abs/2403.03952)
