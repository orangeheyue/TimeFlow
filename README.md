# TimeFlow: Time-Aware Rectified Flow for Generative Multimodal Recommendation

TimeFlow is a novel generative multimodal recommendation model that integrates **Rectified Flow (RF)** and **Temporal Graph Augmentation**. It learns continuous transformation paths from historical interaction distributions to future interaction distributions, conditioned on multimodal features.

## 🌟 Key Features

1. **Temporal Graph Augmentation**
   - Splits interactions temporally into a historical graph ($X_0$) and an augmented graph ($X_1$) based on `temporal_ratio`.
   - Captures the temporal evolution of user preferences and item popularity.

2. **Conditional Rectified Flow**
   - Employs a velocity-predicting neural network (`SimpleVelocityNet`) with Residual Blocks and Sinusoidal Time Embeddings.
   - Learns the Ordinary Differential Equation (ODE) trajectory from historical embeddings to augmented embeddings.
   - Conditioned on explicit multimodal features (Image and Text).

3. **Two-Stage Reflow Mechanism**
   - Supports both `1-step` and `2-step` reflow modes (`rf_reflow_mode`).
   - The 2-step mode first trains a multi-step RF, then uses it to generate data to train a straighter, 1-step RF, enabling ultra-fast and high-quality inference.

4. **Contrastive Learning Integration**
   - Incorporates InfoNCE contrastive loss alongside the RF velocity matching loss to ensure generated embeddings closely align with the target augmented embeddings.



## 🧠 Model Architecture

- **Input State ($X_0$)**: Node embeddings derived from the historical interaction graph.
- **Target State ($X_1$)**: Node embeddings derived from the augmented (full) interaction graph.
- **Conditions ($C$)**: Concatenated explicit image and text embeddings.
- **Velocity Network ($v$)**: Predicts the derivative $\frac{dX_t}{dt}$. The model is trained using MSE loss between predicted velocity and target velocity ($X_1 - X_0$).
- **Inference**: During inference, the ODE is solved (via Euler method) to predict future node embeddings, which are then mixed with original embeddings using `rf_inference_mix_ratio`.



## 📊 Datasets

The model has been evaluated on the following real-world datasets:

- **baby**: Amazon Review data for Baby products.
- **sports**: Amazon Review data for Sports and Outdoors.
- **clothing**: Amazon Review data for Clothing, Shoes and Jewelry.
- **games**: Amazon Review data for Video Games.
- **microlens**: Micro-video recommendation dataset.

## 🚀 How to Run

You can run the model using the `main.py` script and specifying the model name and dataset. Below are examples of how to run the experiments in the background:

```bash
# Run on Baby dataset
nohup python main.py -m TimeFlow -d baby > output_TimeFlow_baby_exp1.log 2>&1 &

# Run on Sports dataset
nohup python main.py -m TimeFlow -d sports > output_TimeFlow_sports_exp1.log 2>&1 &

# Run on Clothing dataset
nohup python main.py -m TimeFlow -d clothing > output_TimeFlow_clothing_exp1.log 2>&1 &

# Run on MicroLens dataset
nohup python main.py -m TimeFlow -d microlens > output_TimeFlow_microlens_exp1.log 2>&1 &

# Run on Video Games dataset
nohup python main.py -m TimeFlow -d games > output_TimeFlow_games_exp1.log 2>&1 &
```
