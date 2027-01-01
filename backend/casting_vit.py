"""Casting adaptation of DeepLearning/visionTransformer_fromScratch.py."""
import torch
from torch import nn
from torch.nn import functional as F

IMAGE_SIZE = 64
PATCH_SIZE = 8
EMBEDDING_SIZE = 64
NUM_HEADS = 4
NUM_LAYERS = 2
NUM_CLASSES = 2
NUM_PATCHES = (IMAGE_SIZE // PATCH_SIZE) ** 2
PATCH_DIM = PATCH_SIZE * PATCH_SIZE


def create_model():

    model = nn.ModuleDict({

        "patch_embedding": nn.Linear(
            PATCH_DIM,
            EMBEDDING_SIZE
        ),

        "position_embedding": nn.Embedding(
            NUM_PATCHES,
            EMBEDDING_SIZE
        ),

        "layers": nn.ModuleList(),

        "final_norm": nn.LayerNorm(
            EMBEDDING_SIZE
        ),

        "output_layer": nn.Linear(
            EMBEDDING_SIZE,
            NUM_CLASSES
        )
    })

    head_size = EMBEDDING_SIZE // NUM_HEADS

    # Create Transformer encoder layers

    for _ in range(NUM_LAYERS):

        layer = nn.ModuleDict({

            "heads": nn.ModuleList(),

            "attention_projection": nn.Linear(
                EMBEDDING_SIZE,
                EMBEDDING_SIZE
            ),

            "norm1": nn.LayerNorm(
                EMBEDDING_SIZE
            ),

            "feed_forward": nn.Sequential(

                nn.Linear(
                    EMBEDDING_SIZE,
                    4 * EMBEDDING_SIZE
                ),

                nn.ReLU(),

                nn.Linear(
                    4 * EMBEDDING_SIZE,
                    EMBEDDING_SIZE
                )
            ),

            "norm2": nn.LayerNorm(
                EMBEDDING_SIZE
            )
        })

        # Create individual attention heads

        for _ in range(NUM_HEADS):

            head = nn.ModuleDict({

                "query": nn.Linear(
                    EMBEDDING_SIZE,
                    head_size
                ),

                "key": nn.Linear(
                    EMBEDDING_SIZE,
                    head_size
                ),

                "value": nn.Linear(
                    EMBEDDING_SIZE,
                    head_size
                )
            })

            layer["heads"].append(head)

        model["layers"].append(layer)

    return model


# ============================================================
# 4. SCALED DOT-PRODUCT SELF-ATTENTION
# ============================================================

def self_attention(x, head_parameters):

    head_size = EMBEDDING_SIZE // NUM_HEADS

    # Query, Key and Value projections

    query = head_parameters["query"](x)
    key = head_parameters["key"](x)
    value = head_parameters["value"](x)

    # Calculate attention scores

    scores = torch.matmul(
        query,
        key.transpose(-2, -1)
    )

    # Scale attention scores

    scores = scores / (head_size ** 0.5)

    # Convert scores into attention weights

    weights = F.softmax(
        scores,
        dim=-1
    )

    # Calculate weighted sum of values

    attention_output = torch.matmul(
        weights,
        value
    )

    return attention_output


# ============================================================
# 5. MULTI-HEAD ATTENTION
# ============================================================

def multi_head_attention(x, layer):

    head_outputs = []

    for head in layer["heads"]:

        head_output = self_attention(
            x,
            head
        )

        head_outputs.append(head_output)

    # Concatenate all attention head outputs

    concatenated = torch.cat(
        head_outputs,
        dim=-1
    )

    # Apply final linear projection

    output = layer["attention_projection"](
        concatenated
    )

    return output


# ============================================================
# 6. FEED-FORWARD NETWORK
# ============================================================

def feed_forward(x, layer):

    return layer["feed_forward"](x)


# ============================================================
# 7. FORWARD PROPAGATION
# ============================================================

def forward(images, model):

    batch_size = images.size(0)

    # --------------------------------------------------------
    # Step 1: Split images into non-overlapping patches
    # --------------------------------------------------------

    patches = images.unfold(
        2,
        PATCH_SIZE,
        PATCH_SIZE
    )

    patches = patches.unfold(
        3,
        PATCH_SIZE,
        PATCH_SIZE
    )

    # Flatten each patch

    patches = patches.contiguous().view(
        batch_size,
        NUM_PATCHES,
        PATCH_DIM
    )

    # Shape: (B, 64, 64)

    # --------------------------------------------------------
    # Step 2: Patch embedding
    # --------------------------------------------------------

    x = model["patch_embedding"](patches)

    # Shape: (B, 64, 64)

    # --------------------------------------------------------
    # Step 3: Positional embedding
    # --------------------------------------------------------

    positions = torch.arange(
        NUM_PATCHES,
        device=images.device
    )

    position_embeddings = model[
        "position_embedding"
    ](positions)

    x = x + position_embeddings.unsqueeze(0)

    # --------------------------------------------------------
    # Step 4: Transformer encoder layers
    # --------------------------------------------------------

    for layer in model["layers"]:

        # Multi-head attention

        attention_output = multi_head_attention(
            x,
            layer
        )

        # Residual connection and layer normalization

        x = layer["norm1"](
            x + attention_output
        )

        # Feed-forward network

        ff_output = feed_forward(
            x,
            layer
        )

        # Residual connection and layer normalization

        x = layer["norm2"](
            x + ff_output
        )

    # --------------------------------------------------------
    # Step 5: Final layer normalization
    # --------------------------------------------------------

    x = model["final_norm"](x)

    # --------------------------------------------------------
    # Step 6: Mean pooling
    # --------------------------------------------------------

    x = x.mean(dim=1)

    # Shape: (B, 64)

    # --------------------------------------------------------
    # Step 7: Classification layer
    # --------------------------------------------------------

    logits = model["output_layer"](x)

    # Shape: (B, 2)

    return logits


class CastingViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = create_model()
        nn.init.normal_(self.encoder["position_embedding"].weight, std=0.02)

    def forward(self, images):
        # Apply the same intensity scaling in training, validation and prediction.
        return forward((images - 0.5) / 0.25, self.encoder)
