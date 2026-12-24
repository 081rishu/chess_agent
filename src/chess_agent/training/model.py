
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(channels)

        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x

        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))

        return F.relu(x + residual)


class ChessMoveModel(nn.Module):
    def __init__(
        self,
        input_channels=18,
        channels=64,
        residual_blocks=3,
        embedding_dim=128,
        promotion_types=5,
    ):
        super().__init__()

        # Board feature extractor
        self.stem = nn.Sequential(
            nn.Conv2d(
                input_channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )

        # Residual feature extraction
        self.residual_tower = nn.Sequential(
            *[
                ResidualBlock(channels)
                for _ in range(residual_blocks)
            ]
        )

        # Preserve spatial information from all 64 squares
        self.board_projection = nn.Sequential(
            nn.Linear(channels * 8 * 8, embedding_dim),
            nn.ReLU(),
        )

        # Candidate move embeddings
        self.square_embedding = nn.Embedding(
            64, embedding_dim
        )

        self.promotion_embedding = nn.Embedding(
            promotion_types, embedding_dim
        )

        # Candidate move scoring network
        self.move_scorer = nn.Sequential(
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim, 1),
        )

    def forward(
        self,
        boards,
        from_squares,
        to_squares,
        promotions,
        candidate_mask,
    ):
        # Expected board shape: (B, 18, 8, 8)

        # Extract board features
        x = self.stem(boards)
        x = self.residual_tower(x)

        # Flatten spatial dimensions without losing square-specific features
        # (B, 64, 8, 8) -> (B, 4096)
        x = torch.flatten(x, start_dim=1)

        # Generate board embedding
        # (B, 4096) -> (B, embedding_dim)
        board_embedding = self.board_projection(x)

        # Encode candidate moves
        from_embedding = self.square_embedding(from_squares)
        to_embedding = self.square_embedding(to_squares)
        promotion_embedding = self.promotion_embedding(promotions)

        # Expand board embedding across candidate moves
        board_embedding = board_embedding.unsqueeze(1).expand(
            -1,
            from_squares.size(1),
            -1,
        )

        # Combine board and move representations
        combined = torch.cat(
            [
                board_embedding,
                from_embedding,
                to_embedding,
                promotion_embedding,
            ],
            dim=-1,
        )

        # Score every candidate move
        logits = self.move_scorer(combined).squeeze(-1)

        # Mask padded candidates
        logits = logits.masked_fill(
            ~candidate_mask,
            float("-inf"),
        )

        return logits
