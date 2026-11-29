# GRAFT: Grafting Behavioral and Content Graphs into a Lightweight Pure-Forward Sequential Recommender

GRAFT is a lightweight sequential recommender designed to improve next-item prediction for items with few interactions. During training, it uses a behavioral graph of item transitions and a content graph of related items to guide learning. At inference, it uses precomputed content features to score items in a single forward pass.

## Coming soon

The code will be available here when the project is released.

## Architecture

[![GRAFT architecture with content-graph supervision, a shared Transformer backbone, and behavior-graph supervision](assets/graft-architecture.png)](assets/graft-architecture.png)

[Download Fig. 3 (PDF)](assets/graft-architecture.pdf)
