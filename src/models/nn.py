import numpy as np
import torch
import torch.nn as nn


class SimpleNN(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_sizes: list[int],
        output_size: int,
        epochs: int = 100,
        learning_rate: float = 0.001,
        loss: nn.Module = nn.MSELoss(),
        device: str = 'cpu',
        batch_size: int = 32,
        output_probabilities: bool = False,
    ):
        super().__init__()
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.loss = loss
        self.device = device
        self.batch_size = batch_size
        self.output_probabilities = output_probabilities

        layers = []
        in_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(in_size, hidden_size))
            layers.append(nn.GELU())
            in_size = hidden_size

        layers.append(nn.Linear(in_size, output_size))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def predict(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            x_tensor = torch.tensor(x, dtype=torch.float32, device=next(self.parameters()).device)
            output = self.forward(x_tensor)
            if self.output_probabilities:
                output = torch.softmax(output, dim=1)
        return output.cpu().numpy()

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.train()
        self.to(self.device)
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        X_tensor = torch.tensor(X, dtype=torch.float32)
        if self.output_probabilities:
            y_tensor = torch.tensor(y, dtype=torch.long).squeeze()
        else:
            y_tensor = torch.tensor(y, dtype=torch.float32)

        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        data_loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        for _ in range(self.epochs):
            for batch_X, batch_y in data_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                output = self.forward(batch_X)
                loss = self.loss(output, batch_y)
                loss.backward()
                optimizer.step()
        return self