# Assignment 5 - Finding Clusters using Node2Vec Embedding

## Project Overview
This project implements a fraud detection system using Node2Vec embeddings and K-means clustering to identify clusters in payment transaction networks. The approach involves creating a graph representation of financial transactions and using graph neural network techniques to detect potential fraudulent patterns.

## Team Members
- **Priyanshi Peswani** (CS24MTECH14007)
- **Anya Arun Gupta** (CS24MTECH11020)  
- **Kshitij Shrivastava** (SM24MTECH14005)

## Table of Contents
- [Project Overview](#project-overview)
- [Dependencies](#dependencies)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Implementation Details](#implementation-details)
- [Results](#results)
- [File Structure](#file-structure)
- [Usage Instructions](#usage-instructions)
- [Technical Architecture](#technical-architecture)

## Dependencies

The project requires the following Python libraries:

```python
pandas              # Data manipulation and analysis
numpy               # Numerical computing
torch               # Deep learning framework
sklearn             # Machine learning library
matplotlib          # Plotting and visualization
gdown               # Google Drive file download
collections         # Data structures
random              # Random number generation
```

### Installation
```bash
pip install pandas numpy torch scikit-learn matplotlib gdown
```

## Dataset

- **Source**: Payment transaction data stored in Google Drive
- **Format**: Excel file (`Payments.xlsx`)
- **Structure**: Contains transaction records with Sender and Receiver information
- **Access**: Downloaded programmatically using `gdown` library
- **Graph Representation**: Transactions are modeled as directed edges in a multigraph where:
  - Nodes represent payment entities (senders/receivers)
  - Edges represent financial transactions
  - Edge weights represent aggregated transaction amounts

## Methodology

### 1. Graph Construction
- **Directed Multigraph**: Built from transaction data where multiple transactions between the same entities are aggregated
- **Node Representation**: Each unique sender/receiver becomes a node
- **Edge Aggregation**: Multiple transactions between same entities are summed to create edge weights

### 2. Node2Vec Implementation
- **Random Walks**: Generated biased random walks using Node2Vec algorithm
- **Parameters**:
  - Walk length: 10 steps
  - Number of walks per node: 10
  - Return parameter (p): 1.0 (controls backtracking probability)
  - In-out parameter (q): 1.0 (controls exploration vs exploitation)

### 3. Skip-Gram with Negative Sampling
- **Architecture**: Custom PyTorch implementation of Skip-Gram model
- **Embedding Dimension**: 64
- **Window Size**: 2 (context window for training)
- **Negative Samples**: 5 per positive sample
- **Training**:
  - Optimizer: Adam (learning rate: 0.01)
  - Batch size: 128
  - Epochs: 20

### 4. Clustering Analysis
- **Custom K-Means**: From-scratch implementation of K-means clustering
- **Optimization Methods**:
  - Elbow Method: For determining optimal number of clusters
  - Silhouette Analysis: For validating cluster quality
- **Cluster Range**: Testing K values from 2 to 10

## Implementation Details

### Core Components

#### 1. Graph Generation (`generate_walk`)
```python
def generate_walk(graph, start_node, walk_length, p=1.0, q=1.0)
```
- Implements biased random walks with return and in-out parameters
- Handles backtracking, neighbor exploration, and distant node transitions
- Returns walk sequences for embedding training

#### 2. Skip-Gram Model (`SkipGramNegSampling`)
```python
class SkipGramNegSampling(nn.Module)
```
- Target and context embedding layers
- Negative sampling for efficient training
- Sigmoid activation with numerical stability

#### 3. Custom K-Means (`KMeansCluster`)
```python
class KMeansCluster
```
- Random centroid initialization
- Iterative assignment and update steps
- Convergence detection based on centroid movement
- Inertia computation for elbow method

#### 4. Cluster Optimization (`find_optimal_k`)
```python
def find_optimal_k(X, k_min=2, k_max=10, random_state=42)
```
- Systematic evaluation of different K values
- Inertia and silhouette score calculation
- Visualization of optimization metrics

### Key Features

- **Reproducibility**: Fixed random seeds (61625) for consistent results
- **Scalability**: Efficient batch processing for large graphs
- **Visualization**: PCA-based 2D projection of high-dimensional embeddings
- **Evaluation**: Multiple clustering quality metrics

## Results

### Optimal Cluster Analysis
- **Method**: Combination of Elbow method and Silhouette analysis
- **Optimal K**: 2 clusters identified as optimal
- **Evaluation Metrics**:
  - Inertia values across different K values
  - Silhouette scores for cluster quality assessment

### Visualization
- **Dimensionality Reduction**: PCA to 2D for visualization
- **Cluster Visualization**: Color-coded scatter plot showing cluster assignments
- **Components**: Principal components capture main variance in embeddings

## File Structure

```
Assignment5/
├── Fraud_assignment_5.ipynb    # Main implementation notebook
├── Fraud_Assignment_5.pdf      # Assignment description
├── Payments.xlsx              # Transaction dataset
├── README.md                  # This documentation
└── my_file.xlsx              # Downloaded dataset copy
```

## Usage Instructions

### 1. Environment Setup
```bash
# Clone/download the project
# Install required dependencies
pip install pandas numpy torch scikit-learn matplotlib gdown
```

### 2. Running the Analysis
```bash
# Open Jupyter notebook
jupyter notebook Fraud_assignment_5.ipynb

# Execute cells in sequence:
# 1. Import libraries
# 2. Download and load dataset
# 3. Create graph representation
# 4. Generate Node2Vec embeddings
# 5. Perform clustering analysis
# 6. Visualize results
```

### 3. Key Execution Steps

1. **Data Loading**: Automatically downloads dataset from Google Drive
2. **Graph Construction**: Builds directed multigraph from transactions
3. **Embedding Training**: Trains Node2Vec embeddings (20 epochs)
4. **Cluster Analysis**: Evaluates K=2 to K=10 clusters
5. **Visualization**: Generates PCA plots and cluster visualizations

## Technical Architecture

### Data Flow
```
Raw Transaction Data → Directed Multigraph → Random Walks → 
Skip-Gram Training → Node Embeddings → K-Means Clustering → 
Cluster Analysis & Visualization
```

### Algorithm Pipeline
1. **Preprocessing**: Convert transaction records to graph structure
2. **Feature Learning**: Generate node embeddings via Node2Vec
3. **Clustering**: Apply K-means to learned representations
4. **Optimization**: Determine optimal cluster count
5. **Evaluation**: Assess cluster quality and visualize results

### Performance Considerations
- **Memory Efficiency**: Batch processing for large datasets
- **Computational Complexity**: O(V × W × L) for walk generation where V=nodes, W=walks per node, L=walk length
- **Training Stability**: Gradient clipping and numerical stability measures

## Model Parameters Summary

| Parameter | Value | Description |
|-----------|-------|-------------|
| Embedding Dimension | 64 | Size of node embeddings |
| Walk Length | 10 | Steps in each random walk |
| Walks per Node | 10 | Number of walks starting from each node |
| Window Size | 2 | Context window for Skip-Gram |
| Negative Samples | 5 | Negative samples per positive sample |
| Learning Rate | 0.01 | Adam optimizer learning rate |
| Batch Size | 128 | Training batch size |
| Epochs | 20 | Training iterations |
| Random Seed | 61625 | For reproducible results |

## Future Enhancements

1. **Advanced Graph Features**: Incorporate edge attributes and temporal information
2. **Hierarchical Clustering**: Explore hierarchical clustering methods
3. **Dynamic Graphs**: Handle time-evolving transaction networks
4. **Anomaly Detection**: Implement outlier detection algorithms
5. **Performance Optimization**: GPU acceleration for large-scale graphs
6. **Cross-Validation**: Robust evaluation with multiple train/test splits

## References

- Node2Vec: Scalable Feature Learning for Networks (Grover & Leskovec, 2016)
- Skip-Gram model with Negative Sampling (Mikolov et al., 2013)
- K-means clustering algorithm (MacQueen, 1967)
- Silhouette analysis for cluster validation (Rousseeuw, 1987)

---

*This implementation serves as a foundation for graph-based fraud detection using modern machine learning techniques.*