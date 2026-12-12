# Transformer architecture notes

Transformers process token sequences with self-attention rather than recurrence. In a standard attention layer, each token is projected into a query, key, and value. Scaled dot-product attention computes softmax(QK^T / sqrt(d_k))V, allowing tokens to exchange information in parallel. The attention matrix makes full self-attention quadratic in sequence length, or O(n^2), in both pairwise work and attention-score storage.

Multi-head attention runs several projections in parallel so the model can represent different relationships. Positional encodings or positional embeddings add sequence order information because attention alone is permutation-equivariant. Encoder blocks commonly combine attention and a feed-forward network with residual connections and layer normalization. Decoder blocks add causal masking so a position cannot attend to future tokens. Encoder-decoder models also use cross-attention from decoder queries to encoder outputs.

During autoregressive generation, a key-value cache stores prior keys and values. This avoids recomputing old projections at every decoding step, although the cache grows with sequence length, layer count, and hidden size. Chunking long source documents before retrieval is a separate technique: it limits the evidence passed to generation and helps preserve focused passages.
