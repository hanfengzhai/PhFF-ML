import torch


class L2H1Loss(torch.nn.Module):
    def __init__(self, alpha=1.0, beta=0.1, dt=1e-8):
        """
        Combined L2 and H1 loss
        Args:
            alpha: weight for L2 loss
            beta: weight for H1 loss (gradient penalty)
        """
        super(L2H1Loss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.dt = dt
        self.mse = torch.nn.MSELoss()
    
    def forward(self, pred, target):
        # L2 loss
        l2_loss = self.mse(pred, target)
        
        # H1 loss (gradient penalty)
        # Compute gradients in spatial dimensions
        grad_pred_x = pred[..., 1:, :, :] - pred[..., :-1, :, :]
        grad_pred_y = pred[..., :, 1:, :] - pred[..., :, :-1, :]
        grad_pred_z = pred[..., :, :, 1:] - pred[..., :, :, :-1]
        
        grad_target_x = target[..., 1:, :, :] - target[..., :-1, :, :]
        grad_target_y = target[..., :, 1:, :] - target[..., :, :-1, :]
        grad_target_z = target[..., :, :, 1:] - target[..., :, :, :-1]
        
        h1_loss = (self.mse(grad_pred_x, grad_target_x) + 
                   self.mse(grad_pred_y, grad_target_y) + 
                   self.mse(grad_pred_z, grad_target_z)) / 3.0
        
        return (self.alpha * l2_loss + self.beta * h1_loss) / self.dt