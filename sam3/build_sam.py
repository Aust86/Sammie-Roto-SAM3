# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
# Adapter implementation for Sammie-Roto-2
import os
import torch
import numpy as np
from typing import Optional, Union, List, Tuple
from sam3.model_builder import build_sam3_video_model, build_sam3_multiplex_interactive_video_model
class SAM3VideoPredictor:
    def __init__(self, model, device="cuda"):
        self.model = model
        self.device = torch.device(device) if isinstance(device, str) else device
        self.model.to(self.device)
        self.model.eval()
    def to(self, device):
        self.device = torch.device(device) if isinstance(device, str) else device
        self.model.to(self.device)
        return self
    def eval(self):
        self.model.eval()
        return self
    def init_state(self, video_path=None, async_loading_frames=True, offload_video_to_cpu=True, **kwargs):
        inference_state = self.model.init_state(resource_path=video_path, async_loading_frames=async_loading_frames, offload_video_to_cpu=offload_video_to_cpu)
        inference_state['video_path'] = video_path
        return inference_state
    @torch.inference_mode()
    def reset_state(self, inference_state):
        if hasattr(self.model, 'reset_state'):
            self.model.reset_state(inference_state)
        elif hasattr(self.model, 'clear_all_points_in_video'):
            self.model.clear_all_points_in_video(inference_state)
    @torch.inference_mode()
    def remove_object(self, inference_state, obj_id):
        if hasattr(self.model, 'remove_object'):
            try:
                self.model.remove_object(inference_state, obj_id, is_user_action=True)
            except TypeError:
                try:
                    self.model.remove_object(inference_state, obj_id, frame_idx=None, is_user_action=True)
                except TypeError:
                    self.model.remove_object(inference_state, obj_id)
    def add_new_points_or_box(self, inference_state, frame_idx, obj_id, points=None, labels=None, clear_old_points=True, **kwargs):
        orig_w = inference_state.get('orig_width', 1)
        orig_h = inference_state.get('orig_height', 1)
        if points is not None and len(points) > 0:
            if not isinstance(points, torch.Tensor):
                pts_t = torch.tensor(points, dtype=torch.float32)
            else:
                pts_t = points.float()
            if labels is not None:
                if not isinstance(labels, torch.Tensor):
                    lbls_t = torch.tensor(labels, dtype=torch.int32)
                else:
                    lbls_t = labels.int()
            else:
                lbls_t = torch.ones(len(pts_t), dtype=torch.int32)
            rel_pts = pts_t.clone()
            if orig_w > 0 and orig_h > 0:
                rel_pts[..., 0] = rel_pts[..., 0] / float(orig_w)
                rel_pts[..., 1] = rel_pts[..., 1] / float(orig_h)
            _, outputs = self.model.add_prompt(
                inference_state=inference_state,
                frame_idx=frame_idx,
                obj_id=obj_id,
                points=rel_pts,
                point_labels=lbls_t,
                rel_coordinates=True,
            )
        else:
            outputs = {'out_obj_ids': [obj_id], 'out_binary_masks': torch.zeros((1, orig_h, orig_w), dtype=torch.bool, device=self.device)}
        out_obj_ids = outputs.get('out_obj_ids', [])
        if isinstance(out_obj_ids, torch.Tensor):
            out_obj_ids = out_obj_ids.tolist()
        elif isinstance(out_obj_ids, np.ndarray):
            out_obj_ids = out_obj_ids.tolist()
        elif not isinstance(out_obj_ids, list):
            out_obj_ids = list(out_obj_ids)
        masks = outputs.get('out_binary_masks', None)
        if masks is not None:
            if isinstance(masks, np.ndarray):
                masks = torch.from_numpy(masks)
            if masks.dim() == 2:
                masks = masks.unsqueeze(0)
            if masks.dtype == torch.bool:
                out_mask_logits = torch.where(
                    masks,
                    torch.tensor(10.0, device=masks.device, dtype=torch.float32),
                    torch.tensor(-10.0, device=masks.device, dtype=torch.float32),
                )
            else:
                out_mask_logits = masks.float()
        else:
            out_mask_logits = torch.zeros((len(out_obj_ids), orig_h, orig_w), dtype=torch.float32, device=self.device)
        return frame_idx, out_obj_ids, out_mask_logits

    def propagate_in_video(self, inference_state, start_frame_idx=None, max_frame_num_to_track=None, reverse=False, **kwargs):
        orig_w = inference_state.get('orig_width', 1)
        orig_h = inference_state.get('orig_height', 1)
        for out_frame_idx, outputs in self.model.propagate_in_video(
            inference_state=inference_state,
            start_frame_idx=start_frame_idx,
            max_frame_num_to_track=max_frame_num_to_track,
            reverse=reverse,
            **kwargs
        ):
            out_obj_ids = outputs.get('out_obj_ids', [])
            if isinstance(out_obj_ids, torch.Tensor):
                out_obj_ids = out_obj_ids.tolist()
            elif isinstance(out_obj_ids, np.ndarray):
                out_obj_ids = out_obj_ids.tolist()
            elif not isinstance(out_obj_ids, list):
                out_obj_ids = list(out_obj_ids)
            masks = outputs.get('out_binary_masks', None)
            if masks is not None:
                if isinstance(masks, np.ndarray):
                    masks = torch.from_numpy(masks)
                if masks.dim() == 2:
                    masks = masks.unsqueeze(0)
                if masks.dtype == torch.bool:
                    out_mask_logits = torch.where(
                        masks,
                        torch.tensor(10.0, device=masks.device, dtype=torch.float32),
                        torch.tensor(-10.0, device=masks.device, dtype=torch.float32),
                    )
                else:
                    out_mask_logits = masks.float()
            else:
                out_mask_logits = torch.zeros((len(out_obj_ids), orig_h, orig_w), dtype=torch.float32, device=self.device)
            yield out_frame_idx, out_obj_ids, out_mask_logits
def build_sam3_video_predictor(checkpoint_path=None, bpe_path=None, device='cuda', load_from_HF=True, version='sam3', apply_temporal_disambiguation=True, compile=False, **kwargs):
    if version == 'sam3.1':
        model = build_sam3_multiplex_interactive_video_model(checkpoint_path=checkpoint_path, bpe_path=bpe_path, load_from_HF=load_from_HF, apply_temporal_disambiguation=apply_temporal_disambiguation, device=device, compile=compile, **kwargs)
    else:
        model = build_sam3_video_model(checkpoint_path=checkpoint_path, bpe_path=bpe_path, load_from_HF=load_from_HF, apply_temporal_disambiguation=apply_temporal_disambiguation, device=device, compile=compile, **kwargs)
    return SAM3VideoPredictor(model, device=device)
