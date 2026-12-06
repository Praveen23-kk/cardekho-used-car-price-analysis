---
name: deep-learning
description: 'Train, fine-tune and debug neural networks: loss choice, optimization, initialization, normalization, regularization, and reference recipes for ResNet, Transformer and BERT. Use for images, text, audio, sequences or any network training question.'
---

# Deep learning

Goal: a network that trains, generalizes, and was worth using instead of something simpler.

## When to use it

- Images, audio, text, long sequences, very large datasets, or a suitable pretrained model exists.
- For ordinary tabular data, try tree ensembles first (`classical-modeling`).
- Default strategy: start from a pretrained network and fine-tune. Train from scratch only with a lot of data and a reason.

## Loss from likelihood

Recipe: choose a distribution for the output, let the network predict its parameters, minimize the negative log-likelihood, and at inference return the distribution or its peak.

| Output | Distribution | Loss | Final layer |
|---|---|---|---|
| Real number | Gaussian | Squared error | Linear |
| Real number with input-dependent noise | Gaussian, predicted variance | Gaussian negative log-likelihood | Linear + positive transform for variance |
| Two classes | Bernoulli | Binary cross-entropy | Sigmoid |
| K classes | Categorical | Cross-entropy | Softmax |
| Counts | Poisson | Poisson negative log-likelihood | Exponential |
| Several outputs | Independent product | Sum of the losses | One head each |

## Optimization

- Mini-batch SGD: the noise from batches helps escape poor regions and each step is cheap.
- Momentum smooths the path. Adam adapts the step per parameter and is the usual default; AdamW when using weight decay.
- **Learning rate is the setting that matters most.** Sweep it on a log scale. Then add a schedule: short warmup, then decay (step, cosine or inverse square root).
- Larger batches allow larger rates; very small batches make normalization statistics noisy.

## Initialization and signal flow

- He initialization for ReLU layers keeps the variance of activations and gradients steady through depth. Poor initialization makes them vanish or explode.
- **BatchNorm** standardizes each unit over the batch, then applies a learned scale and shift. It uses batch statistics in training and stored statistics at inference: switch the mode correctly.
- **LayerNorm** normalizes within each example; standard in Transformers.
- **Residual connections** let very deep networks train (see ResNet card).
- Gradient clipping for exploding gradients, especially in sequence models.

## Regularization

Four mechanisms:

1. **Smoother function:** weight decay (L2).
2. **More effective data:** augmentation, self-supervised or transfer pretraining, multi-task learning.
3. **Combining models:** ensembles; dropout approximates this.
4. **Wider minima:** noise in inputs, weights or labels (label smoothing); SGD itself has this effect.

Plus early stopping: watch validation loss and keep the best checkpoint.

## Debugging order

1. **Loss at initialization** equals the value for random guessing (for K balanced classes, about ln K). If not, the loss or output layer is wrong.
2. **Overfit one small batch** to near-zero loss. If it cannot, there is a bug in the model, loss or data wiring.
3. **Learning-rate sweep** on a short run.
4. **Full run**; plot train and validation curves.
5. Only now add regularization (validation worse than train) or capacity (both poor).

```python
import torch

def overfit_one_batch(model, loss_fn, batch, lr=1e-3, steps=200):
    x, y = batch
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for step in range(steps):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print(step, round(loss.item(), 4))
    return loss.item()  # should approach 0
```

## Card: ResNet (He et al.)

- **Problem solved.** Plain networks get worse *training* error as depth grows: 28.54% top-1 error for a 34-layer plain network against 27.94% for 18 layers on ImageNet. This is an optimization failure, not overfitting.
- **Idea.** Each block learns a residual F(x) and outputs F(x) + x through an identity shortcut that adds no parameters. With shortcuts the 34-layer network reaches 25.03%.
- **Details.** Projection (1×1 convolution) only where dimensions change. Bottleneck blocks (1×1, 3×3, 1×1) for 50/101/152 layers. BatchNorm after each convolution, before the activation. Global average pooling before the classifier.
- **Reported training recipe.** SGD, batch 256, momentum 0.9, weight decay 1e-4, learning rate 0.1 divided by 10 at plateaus, no dropout, scale and flip augmentation. Very deep variants used a brief low-rate warmup.
- **Limit.** A 1,202-layer network trained fine on CIFAR-10 but tested worse than the 110-layer one (7.93% against 6.43%), attributed to overfitting on a small dataset.
- **Use.** Pretrained backbone, new head, fine-tune with a small rate; freeze early layers when data is scarce.

## Card: Transformer (Vaswani et al.)

- **Attention.** Attention(Q, K, V) = softmax(QKᵀ / √d_k) V. Dividing by √d_k keeps large dot products from pushing the softmax into regions with tiny gradients.
- **Multi-head.** Several attention functions run in parallel on projected subspaces and are concatenated. Base model: 6 layers per side, 8 heads, model width 512, feed-forward width 2048, about 65M parameters.
- **Block.** Each sub-layer is wrapped as LayerNorm(x + Sublayer(x)). Positional encodings are added to the embeddings to supply order. The decoder masks later positions and also attends to the encoder output.
- **Cost.** Any two positions connect in one step and layers parallelize; per-layer cost is O(n²·d) in sequence length n. Long inputs need restricted or sparse attention.
- **Reported training recipe.** Adam (β₁ 0.9, β₂ 0.98), learning rate rising linearly over 4,000 warmup steps then falling with the inverse square root of the step, dropout 0.1, label smoothing 0.1, averaged checkpoints, beam search (size 4) at inference.

## Card: BERT (Devlin et al.)

- **What it is.** Encoder-only Transformer pretrained on unlabeled text. Base: 12 layers, width 768, 12 heads, 110M parameters. Large: 24 layers, 1024, 16 heads, 340M.
- **Pretraining tasks.** Masked language modelling: 15% of tokens chosen; of those, 80% replaced by a mask token, 10% by a random token, 10% left unchanged. Next-sentence prediction on sentence pairs.
- **Fine-tuning.** Add one output layer and train all parameters. Use the `[CLS]` vector for sequence-level tasks and per-token vectors for tagging and span extraction. Sentence pairs go in as one sequence with a separator.
- **Search grid reported to work across tasks.** Batch 16 or 32; Adam learning rate 5e-5, 3e-5 or 2e-5; 2–4 epochs; dropout 0.1.
- **Stability.** Small datasets make fine-tuning unstable: run several seeds and select on validation. Datasets above roughly 100k examples are far less sensitive.
- **Size.** Larger pretrained models helped even on tasks with a few thousand labels.
- **Frozen features.** Concatenating the top four hidden layers into a small downstream model came within 0.3 F1 of full fine-tuning on named-entity recognition. Use when compute is tight or many experiments reuse the same embeddings.
- **Choosing the family.** Encoders for classification, tagging, extraction, retrieval. Left-to-right decoders for generation. Encoder-decoder for translation-like mapping.

## Honest limits

Why heavily over-parameterized deep networks generalize is not fully understood. Treat architecture and training choices as empirical: change one thing at a time and verify on validation data. Reported recipes are starting points for those datasets, not guarantees for yours.

## Output: training plan or run report

```
Task / data size / input type:
Model and pretrained source:
Loss / output layer:
Optimizer, rate, schedule, batch, epochs:
Regularization:
Sanity checks:        init loss ok? one-batch overfit ok?
Curves:               train vs validation (final values)
Seeds run:            (mean ± spread)
Result vs baseline:
Next change to try:   (one)
```
