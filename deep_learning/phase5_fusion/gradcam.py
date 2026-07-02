import torch
import torch.nn.functional as F
import numpy as np
import cv2


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor, class_idx=None, smooth=True):
        input_tensor.requires_grad = True

        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()

        self.model.zero_grad()
        loss = output[0, class_idx]
        loss.backward()

        if self.gradients is None or self.activations is None:
            raise ValueError("Grad-CAM failed: gradients not captured")

        gradients = self.gradients[0]
        activations = self.activations[0]

        weights = torch.mean(gradients, dim=(1, 2))

        cam = torch.zeros(activations.shape[1:], dtype=torch.float32).to(input_tensor.device)

        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = F.relu(cam).detach().cpu().numpy()

        # Normalize
        cam = (cam - cam.min()) / (cam.max() + 1e-8)

        cam = cv2.resize(cam, (224, 224))

        # Smooth heatmap
        if smooth:
            cam = cv2.GaussianBlur(cam, (15, 15), 0)

        return cam