import torch
import torch.nn as nn

from transformers import CLIPImageProcessor, ConvNextConfig, ConvNextModel


class ConvNeXtCLIPVisionTower(nn.Module):
    """ConvLLaVA ConvNeXt vision tower with the same interface as CLIPVisionTower."""

    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__()

        self.is_loaded = False
        self.vision_tower_name = vision_tower
        self.select_layer = getattr(args, "mm_vision_select_layer", -1)
        self.update_resolution = getattr(args, "mm_vision_resolution", None)

        if not delay_load:
            self.load_model()
        else:
            self.cfg_only = ConvNextConfig.from_pretrained(self.vision_tower_name)

    def load_model(self):
        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = ConvNextModel.from_pretrained(self.vision_tower_name)
        self.vision_tower.requires_grad_(False)

        self.is_loaded = True
        if self.update_resolution is not None:
            self.set_crop_size(int(self.update_resolution))

    def _forward_one(self, image):
        image = image.to(device=self.device, dtype=self.dtype)
        embedding_output = self.vision_tower.embeddings(image)
        image_forward_outs = self.vision_tower.encoder(
            embedding_output,
            output_hidden_states=True,
            return_dict=True,
        )
        image_features = image_forward_outs.hidden_states[self.select_layer]
        image_features = image_features.permute(0, 2, 3, 1)
        return image_features.reshape(image_features.shape[0], -1, image_features.shape[-1]).to(image.dtype)

    def forward(self, images):
        if isinstance(images, list):
            return [self._forward_one(image.unsqueeze(0)).squeeze(0) for image in images]
        return self._forward_one(images)

    def set_crop_size(self, new_size):
        size_dict = {"height": new_size, "width": new_size}
        self.image_processor.crop_size = size_dict
        self.image_processor.size = {"shortest_edge": new_size}
        self.vision_tower.config.image_size = new_size

    @property
    def dummy_feature(self):
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device

    @property
    def config(self):
        if self.is_loaded:
            return self.vision_tower.config
        return self.cfg_only

    @property
    def hidden_size(self):
        return self.config.hidden_sizes[-1]

    @property
    def num_patches_per_side(self):
        stride = self.config.patch_size * (2 ** (self.config.num_stages - 1))
        return self.config.image_size // stride

    @property
    def num_patches(self):
        return self.num_patches_per_side ** 2

    @property
    def crop_size(self):
        return self.image_processor.crop_size
