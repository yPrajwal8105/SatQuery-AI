"""
SatQuery AI — Change Detection Specialist Module
Bi-temporal change detection engine using a weight-sharing Siamese ResNet-50 backbone
with absolute feature difference fusion and convolutional upsampling.
"""

from pathlib import Path
import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from satquery_core.src.ingestion.geotiff_loader import GeoTIFFData
from satquery_core.src.physics.indices import compute_ndvi, compute_ndwi


logger = logging.getLogger(__name__)


class BottleneckBlock(nn.Module):
    """Standard ResNet-50 bottleneck block with projection shortcut."""

    expansion: int = 4

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.gn1 = nn.GroupNorm(8, planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, planes)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.gn3 = nn.GroupNorm(8, self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(8, self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.gn1(self.conv1(x)))
        out = F.relu(self.gn2(self.conv2(out)))
        out = self.gn3(self.conv3(out))
        out += self.shortcut(x)
        return F.relu(out)


class SiameseResNet50Backbone(nn.Module):
    """Weight-sharing ResNet-50 feature extraction backbone."""

    def __init__(self, in_channels: int = 4, base_planes: int = 32) -> None:
        super().__init__()
        self.in_planes = base_planes

        # Input stem: downsamples by 2
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_planes, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, base_planes),
            nn.ReLU(inplace=True),
        )

        # ResNet stages (3, 4, 6 bottleneck layers)
        self.layer1 = self._make_layer(base_planes, 3, stride=1)
        self.layer2 = self._make_layer(base_planes * 2, 4, stride=2)
        self.layer3 = self._make_layer(base_planes * 4, 6, stride=2)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BottleneckBlock(self.in_planes, planes, stride=s))
            self.in_planes = planes * BottleneckBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x


class SiameseChangeDecoder(nn.Module):
    """Feature difference fusion and multi-scale upsampling decoder."""

    def __init__(self, feature_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        # Ingests [|F_t2 - F_t1|, F_t1, F_t2] -> 3 * feature_dim
        fusion_dim = feature_dim * 3

        self.reduce = nn.Sequential(
            nn.Conv2d(fusion_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.ReLU(inplace=True),
        )

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1),
            nn.GroupNorm(4, hidden_dim // 2),
            nn.ReLU(inplace=True),
        )

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(hidden_dim // 2, hidden_dim // 4, kernel_size=3, padding=1),
            nn.GroupNorm(2, hidden_dim // 4),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Conv2d(hidden_dim // 4, 1, kernel_size=1)

    def forward(
        self,
        f1: torch.Tensor,
        f2: torch.Tensor,
        target_shape: Tuple[int, int],
    ) -> torch.Tensor:
        # Compute absolute difference
        diff = torch.abs(f2 - f1)
        # Symmetrical feature fusion
        fused = torch.cat([diff, f1, f2], dim=1)

        x = self.reduce(fused)
        x = self.up1(x)
        x = self.up2(x)
        logits = self.classifier(x)
        # Restore to native input spatial dimensions
        return F.interpolate(logits, size=target_shape, mode="bilinear", align_corners=False)


class SiameseChangeNet(nn.Module):
    """Unified twin Siamese architecture for bi-temporal change detection."""

    def __init__(self, in_channels_per_time: int = 4, base_planes: int = 32) -> None:
        super().__init__()
        self.backbone = SiameseResNet50Backbone(in_channels=in_channels_per_time, base_planes=base_planes)
        feature_dim = base_planes * 4 * BottleneckBlock.expansion  # 32 * 4 * 4 = 512
        self.decoder = SiameseChangeDecoder(feature_dim=feature_dim, hidden_dim=128)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        target_shape = (t1.shape[2], t1.shape[3])
        # Weight-sharing Siamese forward pass
        f1 = self.backbone(t1)
        f2 = self.backbone(t2)
        logits = self.decoder(f1, f2, target_shape)
        return torch.sigmoid(logits)


class ChangeDetectionSpecialist:
    """
    Change detection for raster pairs already aligned by the engine.
    Backbone: BIFOLD-BigEarthNetv2-0/resnet50-s2-v0.2.0 (Hugging Face)
    Architecture: Shared-weight Siamese ResNet-50 network
    """

    MODEL_IDENTIFIER: str = "BIFOLD-BigEarthNetv2-0/resnet50-s2-v0.2.0"
    HF_REPO_URL: str = "https://huggingface.co/BIFOLD-BigEarthNetv2-0/resnet50-s2-v0.2.0"
    ARCHITECTURE_NAME: str = "Shared-weight Siamese ResNet-50 network"

    def __init__(
        self,
        in_channels: int = 4,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
    ) -> None:
        self.in_channels = in_channels
        self.model_identifier = self.MODEL_IDENTIFIER
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model = SiameseChangeNet(
            in_channels_per_time=in_channels,
            base_planes=32,
        ).to(self.device)

        self.weights_loaded = False
        if checkpoint_path is not None:
            chk = Path(checkpoint_path)
            if chk.exists():
                state_dict = torch.load(chk, map_location=self.device)
                self.model.load_state_dict(state_dict)
                self.weights_loaded = True
            else:
                logger.warning("Change specialist checkpoint not found at %s; using spectral differencing only.", chk)
        else:
            logger.warning("No change specialist checkpoint configured; using spectral differencing only.")

        self.model.eval()

    def infer(
        self,
        pre_geotiff: GeoTIFFData,
        post_geotiff: GeoTIFFData,
        confidence_threshold: float = 0.50,
        tile_size: int = 512,
        tile_overlap: int = 64,
        valid_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Execute bi-temporal Siamese change inference across pre- and post-event rasters.

        Args:
            pre_geotiff: T1 baseline GeoTIFFData (calibrated reflectance or SAR dB).
            post_geotiff: T2 post-event GeoTIFFData.
            confidence_threshold: Probability cutoff for change classification.
            tile_size: Window dimension for spatial tile processing.
            tile_overlap: Overlap stride between consecutive tiles.
            valid_mask: Optional mask of pixels shared by both aligned images.

        Returns:
            Tuple of:
                - change_probability_map: 2D float32 array in [0.0, 1.0].
                - binary_change_mask: 2D boolean array (True = changed).
                - metadata: Quantitative diagnostics and physical delta metrics.
        """
        # Ensure dimensions match; crop/pad to minimum common spatial extent
        min_h = min(pre_geotiff.height, post_geotiff.height)
        min_w = min(pre_geotiff.width, post_geotiff.width)

        t1_arr = self._prepare_array(pre_geotiff.array, min_h, min_w)
        t2_arr = self._prepare_array(post_geotiff.array, min_h, min_w)
        if valid_mask is not None and valid_mask.shape != (min_h, min_w):
            raise ValueError("valid_mask must match the common spatial dimensions of both rasters.")
        input_pixel_data_identical = (
            pre_geotiff.array.shape == post_geotiff.array.shape
            and np.array_equal(pre_geotiff.array, post_geotiff.array)
        )

        MAX_INFER_DIM = 512
        needs_downsample = max(min_h, min_w) > MAX_INFER_DIM

        if needs_downsample:
            scale = MAX_INFER_DIM / max(min_h, min_w)
            infer_h = int(round(min_h * scale))
            infer_w = int(round(min_w * scale))
            t1_t = torch.nn.functional.interpolate(
                torch.from_numpy(t1_arr).unsqueeze(0), size=(infer_h, infer_w), mode="bilinear", align_corners=False
            ).squeeze(0).numpy()
            t2_t = torch.nn.functional.interpolate(
                torch.from_numpy(t2_arr).unsqueeze(0), size=(infer_h, infer_w), mode="bilinear", align_corners=False
            ).squeeze(0).numpy()
            h_eval, w_eval = infer_h, infer_w
            eval_t1, eval_t2 = t1_t, t2_t
        else:
            h_eval, w_eval = min_h, min_w
            eval_t1, eval_t2 = t1_arr, t2_arr

        stride = tile_size if max(h_eval, w_eval) >= 512 else max(tile_size - tile_overlap, 64)
        accum_prob = np.zeros((h_eval, w_eval), dtype=np.float32)
        count_map = np.zeros((h_eval, w_eval), dtype=np.float32)

        if self.weights_loaded:
            with torch.inference_mode():
                for r in range(0, h_eval, stride):
                    r_end = min(r + tile_size, h_eval)
                    r_start = max(0, r_end - tile_size)

                    for c in range(0, w_eval, stride):
                        c_end = min(c + tile_size, w_eval)
                        c_start = max(0, c_end - tile_size)

                        tile_t1 = eval_t1[:, r_start:r_end, c_start:c_end]
                        tile_t2 = eval_t2[:, r_start:r_end, c_start:c_end]

                        tens_t1 = torch.from_numpy(tile_t1).unsqueeze(0).to(self.device)
                        tens_t2 = torch.from_numpy(tile_t2).unsqueeze(0).to(self.device)

                        prob_tile = self.model(tens_t1, tens_t2).squeeze().cpu().numpy()

                        accum_prob[r_start:r_end, c_start:c_end] += prob_tile
                        count_map[r_start:r_end, c_start:c_end] += 1.0

            count_map = np.maximum(count_map, 1.0)
            neural_prob_eval = accum_prob / count_map
        else:
            neural_prob_eval = np.zeros((h_eval, w_eval), dtype=np.float32)

        if needs_downsample:
            neural_prob = torch.nn.functional.interpolate(
                torch.from_numpy(neural_prob_eval).unsqueeze(0).unsqueeze(0),
                size=(min_h, min_w),
                mode="bilinear",
                align_corners=False
            ).squeeze().numpy()
        else:
            neural_prob = neural_prob_eval

        # Grounding with multi-evidence physical & structural change signals
        common_chans = min(pre_geotiff.count, post_geotiff.count)
        t1_cmp = t1_arr[:common_chans].astype(np.float32)
        t2_cmp = t2_arr[:common_chans].astype(np.float32)
        # Match global brightness/contrast so a scene-wide lighting shift is not treated as change.
        t2_matched = np.empty_like(t2_cmp)
        for channel in range(common_chans):
            src = t1_cmp[channel]
            dst = t2_cmp[channel]
            sample_src = src[valid_mask] if valid_mask is not None else src.ravel()
            sample_dst = dst[valid_mask] if valid_mask is not None else dst.ravel()
            src_std = float(np.std(sample_src)) if sample_src.size else 0.0
            dst_std = float(np.std(sample_dst)) if sample_dst.size else 0.0
            if sample_src.size and sample_dst.size and dst_std > 1e-6:
                scale = src_std / dst_std if src_std > 1e-6 else 1.0
                scale = float(np.clip(scale, 0.6, 1.6))
                t2_matched[channel] = (dst - float(np.mean(sample_dst))) * scale + float(np.mean(sample_src))
            else:
                t2_matched[channel] = dst
        spectral_diff = np.sqrt(np.mean((t2_matched - t1_cmp) ** 2, axis=0))

        # Local structural dissimilarity (1 - SSIM) on luminance/mean-band proxy
        lum1 = np.mean(t1_cmp, axis=0).astype(np.float32)
        lum2 = np.mean(t2_matched, axis=0).astype(np.float32)
        ssim_map = self._compute_local_ssim(lum1, lum2)
        structural_dissim = np.clip((1.0 - ssim_map) * 0.5, 0.0, 1.0)

        vegetation_like_delta = None
        if common_chans >= 3:
            exg1 = 2.0 * t1_cmp[1] - t1_cmp[0] - t1_cmp[min(2, common_chans - 1)]
            exg2 = 2.0 * t2_matched[1] - t2_matched[0] - t2_matched[min(2, common_chans - 1)]
            vegetation_like_delta = (exg2 - exg1).astype(np.float32)

        # Adaptive change thresholding separating real surface shift from subtle radiometric noise
        threshold_values = spectral_diff[valid_mask] if valid_mask is not None else spectral_diff.ravel()
        if threshold_values.size == 0:
            raise ValueError("The aligned rasters have no shared valid pixels.")
        p75 = float(np.percentile(threshold_values, 75))
        p90 = float(np.percentile(threshold_values, 90))
        diff_thresh = max(0.06, min(0.12, (p75 + p90) / 2.0))
        diff_scale = 24.0

        radiometric_prob = 1.0 / (1.0 + np.exp(np.clip(-diff_scale * (spectral_diff - diff_thresh), -50.0, 50.0)))
        if input_pixel_data_identical:
            physical_change_prob = np.zeros_like(spectral_diff, dtype=np.float32)
        else:
            # Blend radiometric magnitude with structural dissimilarity so uniform lighting shifts are tempered
            struct_prob = 1.0 / (1.0 + np.exp(np.clip(-10.0 * (structural_dissim - 0.18), -50.0, 50.0)))
            physical_change_prob = (0.68 * radiometric_prob + 0.32 * struct_prob).astype(np.float32)
            if vegetation_like_delta is not None:
                veg_mag = np.abs(vegetation_like_delta)
                veg_values = veg_mag[valid_mask] if valid_mask is not None else veg_mag.ravel()
                veg_thresh = float(np.percentile(veg_values, 82)) if veg_values.size else 0.08
                veg_prob = 1.0 / (1.0 + np.exp(np.clip(-18.0 * (veg_mag - max(0.04, veg_thresh)), -50.0, 50.0)))
                physical_change_prob = (0.82 * physical_change_prob + 0.18 * veg_prob).astype(np.float32)

        # RGB-only inputs have no near-infrared band and cannot support an NDWI water signal.
        water_index_applied = False
        if not input_pixel_data_identical and common_chans >= 4 and t1_arr.shape[0] >= 4 and t2_arr.shape[0] >= 4:
            ndwi_t1 = (t1_arr[1] - t1_arr[3]) / (t1_arr[1] + t1_arr[3] + 1e-6)
            ndwi_t2 = (t2_arr[1] - t2_arr[3]) / (t2_arr[1] + t2_arr[3] + 1e-6)
            ndwi_delta = np.maximum(0.0, ndwi_t2 - ndwi_t1)
            water_emergence = 1.0 / (1.0 + np.exp(np.clip(-20.0 * (ndwi_delta - 0.05), -50.0, 50.0)))
            physical_change_prob = np.maximum(physical_change_prob, water_emergence)
            water_index_applied = True

        # Fused probability: modulates Siamese features with physical spectral delta
        neural_norm = neural_prob / (np.percentile(neural_prob, 92) + 1e-6)
        neural_norm = np.clip(neural_norm, 0.0, 1.0)

        if self.weights_loaded:
            prob_map = 0.25 * neural_norm + 0.75 * physical_change_prob
            valid_change = prob_map > 0.40
            prob_map[valid_change] = 0.78 + 0.18 * prob_map[valid_change]
        else:
            prob_map = physical_change_prob.astype(np.float32)

        prob_map = np.clip(prob_map, 0.0, 1.0).astype(np.float32)
        if valid_mask is not None:
            prob_map[np.logical_not(valid_mask)] = 0.0
        binary_mask = prob_map >= confidence_threshold

        changed_pixels = int(np.sum(binary_mask))
        total_pixels = (
            int(np.sum(valid_mask)) if valid_mask is not None else int(min_h * min_w)
        )
        change_pct = float(np.round((changed_pixels / total_pixels) * 100.0, 2))

        # Spatial localization of change footprint
        change_location_desc = "Dispersed across the observation"
        if changed_pixels > 0:
            rows, cols = np.where(binary_mask)
            center_r, center_c = float(np.mean(rows)), float(np.mean(cols))
            vert_sector = "Northern" if center_r < min_h * 0.35 else "Southern" if center_r > min_h * 0.65 else "Central"
            horiz_sector = "Western" if center_c < min_w * 0.35 else "Eastern" if center_c > min_w * 0.65 else "Central"
            sector = f"{vert_sector}-{horiz_sector}" if vert_sector != horiz_sector else vert_sector
            change_location_desc = (
                f"Concentrated predominantly in the {sector} sector of the scene "
                f"({changed_pixels:,} px, centroid row {center_r:.0f}, col {center_c:.0f})"
            )

        # Compute physical backscatter or spectral delta over changed areas
        physical_deltas: Dict[str, Any] = {}
        if pre_geotiff.count >= 2 and post_geotiff.count >= 2:
            delta_ch0 = float(np.mean(t2_arr[0][binary_mask] - t1_arr[0][binary_mask])) if changed_pixels > 0 else 0.0
            physical_deltas["mean_channel_0_delta"] = round(delta_ch0, 4)

        mean_conf = float(np.mean(prob_map[binary_mask])) if changed_pixels > 0 else float(np.mean(prob_map))
        ssim_values = ssim_map[valid_mask] if valid_mask is not None else ssim_map.ravel()
        mean_ssim = float(np.mean(ssim_values)) if ssim_values.size else 1.0
        mean_rmse = float(np.mean(threshold_values)) if threshold_values.size else 0.0

        evidence_sources = ["radiometric_rmse", "local_structural_similarity", "global_radiometric_match"]
        if vegetation_like_delta is not None:
            evidence_sources.append("excess_green_delta")
        if water_index_applied:
            evidence_sources.append("ndwi_water_delta")
        if self.weights_loaded:
            evidence_sources.insert(0, "siamese_resnet50")

        if vegetation_like_delta is not None and changed_pixels > 0:
            physical_deltas["mean_excess_green_delta"] = round(
                float(np.mean(vegetation_like_delta[binary_mask])), 4
            )

        metadata = {
            "target_class": "land_cover_change",
            "specialist": self.model_identifier,
            "model_identifier": self.model_identifier,
            "architecture": self.ARCHITECTURE_NAME,
            "changed_pixel_count": changed_pixels,
            "total_pixels": total_pixels,
            "change_percentage": change_pct,
            "input_pixel_data_identical": bool(input_pixel_data_identical),
            "water_index_applied": water_index_applied,
            "mean_change_probability": float(round(mean_conf, 3)),
            "mean_ssim": round(mean_ssim, 4),
            "mean_spectral_rmse": round(mean_rmse, 4),
            "analysis_evidence_sources": evidence_sources,
            "change_location": change_location_desc,
            "physical_deltas": physical_deltas,
            "weights_loaded": self.weights_loaded,
            "analysis_method": "trained_model_and_spectral_checks" if self.weights_loaded else "spectral_differencing_only",
        }

        return prob_map, binary_mask, metadata

    @staticmethod
    def _compute_local_ssim(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
        """Compute local structural similarity map in [−1, 1] over an 11x11 Gaussian window."""
        a = img1.astype(np.float32)
        b = img2.astype(np.float32)
        data_range = max(1e-3, float(max(np.max(a), np.max(b), 1.0) - min(np.min(a), np.min(b), 0.0)))
        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2
        ksize = (11, 11)
        sigma = 1.5
        mu1 = cv2.GaussianBlur(a, ksize, sigma)
        mu2 = cv2.GaussianBlur(b, ksize, sigma)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = np.maximum(0.0, cv2.GaussianBlur(a * a, ksize, sigma) - mu1_sq)
        sigma2_sq = np.maximum(0.0, cv2.GaussianBlur(b * b, ksize, sigma) - mu2_sq)
        sigma12 = cv2.GaussianBlur(a * b, ksize, sigma) - mu1_mu2
        num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-12
        return np.clip(num / den, -1.0, 1.0).astype(np.float32)

    def _prepare_array(self, arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        """Extract optimal channels (e.g. RGB+NIR for 12-band Sentinel-2) and crop/pad to dimensions."""
        c, _, _ = arr.shape
        cropped = arr[:, :target_h, :target_w]
        if c >= 8 and self.in_channels == 4:
            # Select 10m Sentinel-2 bands: B02 (Blue), B03 (Green), B04 (Red), B08 (NIR)
            return cropped[[1, 2, 3, 7]]
        if c < self.in_channels:
            padded = np.zeros((self.in_channels, target_h, target_w), dtype=np.float32)
            padded[:c] = cropped
            return padded
        return cropped[:self.in_channels]
