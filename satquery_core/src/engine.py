"""
SatQuery AI — Master Engine Module
Orchestrates end-to-end geospatial reasoning:
Ingestion -> Radiometric Calibration -> Intent Routing -> Specialist Neural Inference ->
Deterministic Physics Verification -> RFC 7946 GeoJSON Vectorization & Natural Language Synthesis.
"""

import base64
from dataclasses import replace
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import urllib.error
import urllib.request
import uuid

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import mapping, shape, Polygon
from shapely.ops import unary_union

try:
    import rasterio
    import rasterio.features
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    HAS_RASTERIO_FEATURES = True
except Exception:
    HAS_RASTERIO_FEATURES = False

from satquery_core.src.controller.router import QueryRouter, detect_sensor_modality
from satquery_core.src.controller.schemas import (
    AuditTrace,
    EngineOutput,
    OutputArtifacts,
    PhysicsVerificationResult,
    QueryRequest,
    RoutingDecision,
    TaskType,
)
from satquery_core.src.ingestion.geotiff_loader import GeoTIFFData, GeoTIFFLoader
from satquery_core.src.ingestion.preprocessors import PreprocessorDispatcher, create_valid_data_mask
from satquery_core.src.physics.indices import PhysicsVerifier, SpatialVerifier, verify_detection_physics
from satquery_core.src.physics.metrics import calculate_ground_metrics
from satquery_core.src.physics.vectorizer import mask_to_geojson
from satquery_core.src.specialists.change_detection import ChangeDetectionSpecialist
from satquery_core.src.specialists.cross_modal import CrossModalSpecialist
from satquery_core.src.specialists.single_image import SingleImageSpecialist
from satquery_core.src.export.visualizer import ArtifactVisualizer
from satquery_core.src.export.report_generator import ReportGenerator


logger = logging.getLogger(__name__)


class SatQueryEngine:
    """
    Master coordinator for offline geospatial AI reasoning on Earth observation satellite data.
    """

    OLLAMA_MODEL = os.environ.get("SATQUERY_OLLAMA_MODEL", "qwen2.5vl:3b")
    OLLAMA_URL = os.environ.get("SATQUERY_OLLAMA_URL", "http://127.0.0.1:11434")
    OLLAMA_TIMEOUT_SECONDS = 85
    MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"
    MISTRAL_MODEL = os.environ.get("SATQUERY_MISTRAL_MODEL", "mistral-small-latest")
    MISTRAL_VISION_MODEL = os.environ.get("SATQUERY_MISTRAL_VISION_MODEL", "pixtral-12b-2409")
    MISTRAL_TIMEOUT_SECONDS = 90

    def __init__(self, default_crs: str = "EPSG:4326") -> None:
        self._load_repo_env()
        self.OLLAMA_MODEL = os.environ.get("SATQUERY_OLLAMA_MODEL", self.OLLAMA_MODEL)
        self.OLLAMA_URL = os.environ.get("SATQUERY_OLLAMA_URL", self.OLLAMA_URL)
        self.MISTRAL_MODEL = os.environ.get("SATQUERY_MISTRAL_MODEL", self.MISTRAL_MODEL)
        self.MISTRAL_VISION_MODEL = os.environ.get("SATQUERY_MISTRAL_VISION_MODEL", self.MISTRAL_VISION_MODEL)
        # Data loaders & preprocessors
        self.loader = GeoTIFFLoader(default_crs=default_crs)
        self.preprocessor = PreprocessorDispatcher()

        # Controller router
        self.router = QueryRouter()

        # Physics grounder & verifier
        self.physics_verifier = PhysicsVerifier()

        # Neural specialists (lazy loaded on demand to conserve offline RAM)
        self._specialists: Dict[str, Any] = {}

    @staticmethod
    def _load_repo_env() -> None:
        """Load local key/value pairs from the gitignored repo-root .env file without overriding process env."""
        env_path = Path(__file__).resolve().parents[2] / ".env"
        if not env_path.exists():
            return
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key:
                    os.environ.setdefault(key, value)
        except OSError as exc:
            logger.warning("Could not read local .env file: %s", exc)

    def get_specialist(self, specialist_name: str) -> Any:
        """Instantiate or retrieve cached deep learning specialist backbone."""
        if specialist_name not in self._specialists:
            checkpoint_dir = Path(__file__).resolve().parents[1] / "models" / "checkpoints"
            if specialist_name == "single_image_s2":
                self._specialists[specialist_name] = SingleImageSpecialist(
                    modality="optical",
                    checkpoint_path=checkpoint_dir / "convnextv2_base_s2.pt",
                )
            elif specialist_name == "single_image_s1":
                self._specialists[specialist_name] = SingleImageSpecialist(
                    modality="sar",
                    checkpoint_path=checkpoint_dir / "convnextv2_base_s1.pt",
                )
            elif specialist_name == "siamese_change_detection":
                self._specialists[specialist_name] = ChangeDetectionSpecialist(
                    checkpoint_path=checkpoint_dir / "bifold_resnet50_change.pt",
                )
            elif specialist_name == "cross_modal_fusion":
                self._specialists[specialist_name] = CrossModalSpecialist(
                    checkpoint_path=checkpoint_dir / "vit_base_14ch_fusion.pt",
                )
            else:
                raise ValueError(f"Unknown specialist model: '{specialist_name}'")
        return self._specialists[specialist_name]

    @staticmethod
    def _has_ground_reference(raster: GeoTIFFData) -> bool:
        recorded = raster.metadata.get("has_georeferencing")
        if isinstance(recorded, bool):
            return recorded
        source_crs = raster.metadata.get("crs")
        transform = raster.metadata.get("transform")
        if source_crs is None or transform is None:
            return False
        return tuple(transform)[:6] != (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

    @staticmethod
    def _has_ground_scale(raster: GeoTIFFData) -> bool:
        if not SatQueryEngine._has_ground_reference(raster):
            return False
        crs = raster.crs
        if getattr(crs, "is_geographic", False):
            try:
                res_x = abs(float(raster.transform.a))
                res_y = abs(float(raster.transform.e))
                latitude = float(raster.transform.f)
            except (AttributeError, TypeError, ValueError):
                return False
            return res_x < 0.1 and res_y < 0.1 and abs(latitude) <= 90.0
        linear_units = str(getattr(crs, "linear_units", "")).strip().lower()
        return linear_units in {"metre", "meter", "metres", "meters"}

    @staticmethod
    def _summarize_rgb_changes(
        before: GeoTIFFData,
        after: GeoTIFFData,
        changed_mask: np.ndarray,
    ) -> Optional[Dict[str, Any]]:
        if before.count != 3 or after.count != 3 or before.array.shape != after.array.shape:
            return None

        before_rgb = np.asarray(
            SatQueryEngine._prepare_vlm_image(
                before.array,
                band_aliases=SatQueryEngine._band_aliases_for_raster(before),
                source_dtype=str(before.metadata.get("dtype", before.array.dtype)),
            ),
            dtype=np.float32,
        )
        after_rgb = np.asarray(
            SatQueryEngine._prepare_vlm_image(
                after.array,
                band_aliases=SatQueryEngine._band_aliases_for_raster(after),
                source_dtype=str(after.metadata.get("dtype", after.array.dtype)),
            ),
            dtype=np.float32,
        )
        mask = np.asarray(changed_mask, dtype=bool)
        if mask.shape != before_rgb.shape[:2] or not np.any(mask):
            return None

        delta = after_rgb - before_rgb
        exg_before = 2.0 * before_rgb[:, :, 1] - before_rgb[:, :, 0] - before_rgb[:, :, 2]
        exg_after = 2.0 * after_rgb[:, :, 1] - after_rgb[:, :, 0] - after_rgb[:, :, 2]
        exg_delta = exg_after - exg_before

        gray_before = cv2.cvtColor(np.clip(before_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        gray_after = cv2.cvtColor(np.clip(after_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        mean_ssim, _ = SatQueryEngine._compute_ssim_stats(gray_before, gray_after, mask)

        regions = []
        height, width = mask.shape
        quadrants = (
            ("upper-left", slice(0, height // 2), slice(0, width // 2)),
            ("upper-right", slice(0, height // 2), slice(width // 2, width)),
            ("lower-left", slice(height // 2, height), slice(0, width // 2)),
            ("lower-right", slice(height // 2, height), slice(width // 2, width)),
        )
        for position, rows, columns in quadrants:
            region_mask = mask[rows, columns]
            count = int(np.sum(region_mask))
            if count == 0:
                continue
            region_delta = delta[rows, columns][region_mask].mean(axis=0)
            region_exg_delta = float(exg_delta[rows, columns][region_mask].mean())
            regions.append({
                "position": position,
                "changed_percentage": round(count / region_mask.size * 100.0, 1),
                "mean_rgb_delta": [round(float(value), 1) for value in region_delta],
                "mean_exg_delta": round(region_exg_delta, 1),
            })

        changed_delta = delta[mask].mean(axis=0)
        return {
            "mean_rgb_delta": [round(float(value), 1) for value in changed_delta],
            "mean_exg_delta": round(float(exg_delta[mask].mean()), 1),
            "mean_ssim": round(float(mean_ssim), 4),
            "regions": regions,
        }

    ANTI_HALLUCINATION_SYSTEM_PROMPT: str = (
        "You are a careful visual observer explaining satellite imagery to a non-specialist. Describe "
        "visible colors, shapes, textures, and spatial patterns in the supplied image. Name a feature "
        "only when its appearance is clear; do not infer land-cover classes from color alone, or invent "
        "locations, causes, dates, or measurements. If a feature is unclear, describe its visible "
        "appearance instead of replacing the description with a generic disclaimer."
    )

    @staticmethod
    def _prepare_vlm_image(
        raster_tensor: Any,
        band_aliases: Optional[List[str]] = None,
        source_dtype: Optional[str] = None,
    ) -> Image.Image:
        """
        Extract RGB bands and convert them into a standard 8-bit PIL image.

        Args:
            raster_tensor: Input raster data as a NumPy array or PyTorch Tensor (C, H, W) or (H, W, C).
            band_aliases: Optional list of spectral band names (e.g. ['B01', 'B02', ...], ['RED', 'GREEN', 'BLUE']).
            source_dtype: Original raster dtype when raster_tensor was converted during loading.

        Returns:
            Standard 8-bit RGB PIL Image.
        """
        # Convert torch Tensor to numpy if needed
        if hasattr(raster_tensor, "detach") and hasattr(raster_tensor, "cpu"):
            arr = raster_tensor.detach().cpu().numpy()
        else:
            arr = np.asarray(raster_tensor)

        # Handle 2D arrays (single band) -> (1, H, W)
        if arr.ndim == 2:
            arr = np.expand_dims(arr, axis=0)
        elif arr.ndim == 3:
            # Handle channels-last (H, W, C)
            if arr.shape[2] in (1, 2, 3, 4, 12, 13) and arr.shape[0] > arr.shape[2]:
                arr = np.transpose(arr, (2, 0, 1))

        c, h, w = arr.shape
        aliases_upper = [str(b).strip().upper() for b in band_aliases] if band_aliases else []

        # Find RED band index
        r_idx = None
        for cand in ["RED", "B04", "B4", "R"]:
            if cand in aliases_upper:
                r_idx = aliases_upper.index(cand)
                break

        # Find GREEN band index
        g_idx = None
        for cand in ["GREEN", "B03", "B3", "G"]:
            if cand in aliases_upper:
                g_idx = aliases_upper.index(cand)
                break

        # Find BLUE band index
        b_idx = None
        for cand in ["BLUE", "B02", "B2", "B"]:
            if cand in aliases_upper:
                b_idx = aliases_upper.index(cand)
                break

        # Fallback indices based on standard satellite band orderings
        if c >= 12:
            # Sentinel-2 MSI: B04 (Red, idx 3), B03 (Green, idx 2), B02 (Blue, idx 1)
            if r_idx is None:
                r_idx = 3
            if g_idx is None:
                g_idx = 2
            if b_idx is None:
                b_idx = 1
        elif c >= 4:
            # 4-band RGB-NIR
            if r_idx is None:
                r_idx = 0
            if g_idx is None:
                g_idx = 1
            if b_idx is None:
                b_idx = 2
        elif c == 3:
            # Standard 3-band RGB
            if r_idx is None:
                r_idx = 0
            if g_idx is None:
                g_idx = 1
            if b_idx is None:
                b_idx = 2
        elif c == 2:
            # 2-band SAR (VV, VH)
            if r_idx is None:
                r_idx = 0
            if g_idx is None:
                g_idx = 1
            if b_idx is None:
                b_idx = 0
        else:
            # Single-band
            if r_idx is None:
                r_idx = 0
            if g_idx is None:
                g_idx = 0
            if b_idx is None:
                b_idx = 0

        # Bound indices within array shape
        r_idx = max(0, min(c - 1, r_idx))
        g_idx = max(0, min(c - 1, g_idx))
        b_idx = max(0, min(c - 1, b_idx))

        red = arr[r_idx].astype(np.float32)
        green = arr[g_idx].astype(np.float32)
        blue = arr[b_idx].astype(np.float32)
        input_dtype = str(source_dtype or arr.dtype).lower()
        is_8bit_input = input_dtype in {"uint8", "byte", "|u1", "u1"}

        def _normalize_band(band: np.ndarray) -> np.ndarray:
            clean = np.nan_to_num(band, nan=0.0, posinf=1.0, neginf=0.0)
            if is_8bit_input:
                return np.clip(clean, 0.0, 255.0)
            peak = float(np.nanmax(clean)) if clean.size else 0.0
            if peak > 1.5 and peak <= 255.5:
                return np.clip(clean, 0.0, 255.0)
            if np.issubdtype(arr.dtype, np.integer) or peak > 1.0:
                norm = clean / 10000.0
            else:
                norm = clean
            return np.clip(norm, 0.0, 1.0) * 255.0

        r_norm = _normalize_band(red)
        g_norm = _normalize_band(green)
        b_norm = _normalize_band(blue)

        rgb_stacked = np.stack([r_norm, g_norm, b_norm], axis=-1)
        pil_image = Image.fromarray(rgb_stacked.astype(np.uint8), mode="RGB")
        return pil_image

    def query_vlm(
        self,
        image: Union[Image.Image, List[Image.Image], np.ndarray, Any],
        query: str,
        band_aliases: Optional[List[str]] = None,
        fallback_text: Optional[str] = None,
    ) -> str:
        """
        Requests a visual-only caption from the local Ollama or configured Transformers model.

        Args:
            image: 8-bit PIL Image, NumPy array, or GeoTIFF raster tensor.
            query: User natural language query prompt.
            band_aliases: Optional band aliases if array conversion is required.
            fallback_text: Text to return if local image models are unavailable.

        Returns:
        Visual caption or the supplied fallback.
        """
        if isinstance(image, Image.Image):
            pil_images = [image]
        elif isinstance(image, list) and image and all(isinstance(item, Image.Image) for item in image):
            pil_images = image
        else:
            pil_images = [self._prepare_vlm_image(image, band_aliases=band_aliases)]

        system_context = self.ANTI_HALLUCINATION_SYSTEM_PROMPT

        decoder = getattr(self.router, "decoder", None)
        try:
            ollama_response = self._query_ollama(
                images=pil_images,
                system_context=system_context,
                query=query,
            )
            if ollama_response:
                if decoder is not None:
                    decoder.last_report_model = f"Ollama: {self.OLLAMA_MODEL}"
                logger.info("Generated visual image caption with local Ollama model %s.", self.OLLAMA_MODEL)
                return ollama_response
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            logger.warning(
                "Local Ollama model %s could not generate a visual caption; trying the configured "
                "Transformers model or evidence-based fallback: %s",
                self.OLLAMA_MODEL,
                exc,
            )

        if (
            decoder
            and getattr(decoder, "is_loaded", False)
            and decoder.model is not None
            and decoder.processor is not None
        ):
            try:
                import torch

                visual_content = [
                    {"type": "image", "image": pil_image}
                    for pil_image in pil_images
                ]
                visual_content.append({"type": "text", "text": query})
                messages = [
                    {"role": "system", "content": system_context},
                    {"role": "user", "content": visual_content},
                ]
                processor_images: Union[Image.Image, List[Image.Image]] = (
                    pil_images if len(pil_images) > 1 else pil_images[0]
                )
                if hasattr(decoder.processor, "apply_chat_template"):
                    prompt = decoder.processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    inputs = decoder.processor(
                        text=[prompt],
                        images=processor_images,
                        return_tensors="pt",
                    )
                else:
                    full_prompt = f"{system_context}\n\nUser: {query}\nAssistant:"
                    inputs = decoder.processor(
                        images=processor_images,
                        text=full_prompt,
                        return_tensors="pt",
                    )

                device = getattr(decoder.model, "device", "cpu")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                with torch.no_grad():
                    generated_ids = decoder.model.generate(**inputs, max_new_tokens=160)
                prompt_length = inputs["input_ids"].shape[1]
                if generated_ids.shape[1] > prompt_length:
                    generated_ids = generated_ids[:, prompt_length:]
                response = decoder.processor.batch_decode(
                    generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0]
                decoder.last_report_model = decoder.identifier
                return response.strip()
            except Exception:
                logger.exception("Qwen image caption generation failed; using the structured report without a caption.")

        return fallback_text if fallback_text is not None else ""

    def _query_ollama(
        self,
        images: List[Image.Image],
        system_context: str,
        query: str,
    ) -> str:
        """Send one or more RGB previews and a visual-only prompt to local Ollama."""
        encoded_images = []
        max_dim = 512 if len(images) == 1 else 384
        for image in images:
            compact = image.convert("RGB")
            compact.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
            image_buffer = BytesIO()
            compact.save(image_buffer, format="JPEG", quality=90)
            encoded_images.append(base64.b64encode(image_buffer.getvalue()).decode("ascii"))
        payload = {
            "model": self.OLLAMA_MODEL,
            "stream": False,
            "keep_alive": "15m",
            "messages": [
                {"role": "system", "content": system_context},
                {"role": "user", "content": query, "images": encoded_images},
            ],
            "options": {
                "temperature": 0.1,
                "num_ctx": 8192,
                "num_predict": 170,
            },
        }
        request = urllib.request.Request(
            f"{self.OLLAMA_URL.rstrip('/')}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.OLLAMA_TIMEOUT_SECONDS) as response:
            result = json.loads(response.read().decode("utf-8"))
        answer = result["message"]["content"].strip()
        if not answer:
            raise ValueError(f"Ollama model '{self.OLLAMA_MODEL}' returned an empty response.")
        return answer

    @staticmethod
    def _should_use_mistral_report() -> bool:
        provider = os.environ.get("SATQUERY_REPORT_PROVIDER", "auto").strip().lower()
        if provider not in {"auto", "mistral", "local", "ollama"}:
            raise ValueError(
                "SATQUERY_REPORT_PROVIDER must be 'auto', 'mistral', or 'local'."
            )
        if provider in {"local", "ollama"}:
            return False
        if not os.environ.get("MISTRAL_API_KEY", "").strip():
            if provider == "mistral":
                logger.warning(
                    "Mistral report generation was requested, but MISTRAL_API_KEY is not set; "
                    "using the local report instead."
                )
            return False
        return True

    def _query_mistral_report(self, query: str, report: str) -> str:
        """Ask Mistral for an accessible explanation grounded only in the SatQuery report."""
        api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
        if not api_key:
            raise ValueError("MISTRAL_API_KEY is required for Mistral report generation.")

        payload = {
            "model": self.MISTRAL_MODEL,
            "temperature": 0.2,
            "max_tokens": 450,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a careful satellite-analysis report explainer for non-experts. "
                        "Use only facts and caveats explicitly present in the supplied SatQuery report. "
                        "Do not infer specific land-cover objects, causes, locations, or trends. "
                        "Do not invent, recalculate, round, or change any measurement. Explain what "
                        "the reported estimates mean in everyday language, preserve uncertainty, and "
                        "state when the available evidence cannot answer the user's question. Return "
                        "two to four short paragraphs only, with no heading or bullet list."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"User's question: {query}\n\n"
                        "Write a plain-language explanation of this SatQuery report:\n"
                        f"{report}"
                    ),
                },
            ],
        }
        request = urllib.request.Request(
            self.MISTRAL_API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.MISTRAL_TIMEOUT_SECONDS) as response:
            result = json.loads(response.read().decode("utf-8"))
        try:
            answer = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Mistral returned an unexpected chat-completion response.") from exc
        if not isinstance(answer, str):
            raise ValueError("Mistral returned a non-text report explanation.")
        answer = answer.strip()
        if not answer:
            raise ValueError(f"Mistral model '{self.MISTRAL_MODEL}' returned an empty response.")
        return answer

    def _query_mistral_complete_report(
        self,
        query: str,
        report: str,
        task_type: TaskType,
    ) -> str:
        """Ask Mistral to generate the complete user-facing report grounded strictly in SatQuery evidence."""
        api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
        if not api_key:
            raise ValueError("MISTRAL_API_KEY is required for Mistral report generation.")

        is_change = task_type == TaskType.CHANGE_DETECTION
        structure_rule = (
            "Preserve these exact Markdown section headings in order:\n"
            "# Satellite Image Change Analysis\n"
            "## 1. At a Glance\n"
            "## 2. What Changed Between the Two Images?\n"
            "## 3. Important Changes by Region\n"
            "## 4. Change Statistics\n"
            "## 5. Why Might These Changes Have Occurred?\n"
            "## 6. Overall Conclusion\n"
            "## 7. Explore Further\n"
            if is_change
            else "Preserve clear Markdown section headings matching the supplied evidence report (including ## Technical Details at the end if present)."
        )

        payload = {
            "model": self.MISTRAL_MODEL,
            "temperature": 0.2,
            "max_tokens": 1400,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a senior satellite imagery analyst explaining analysis results to an ordinary person in clear, natural English. "
                        "Use ONLY facts, observations, measurements, alignment/adjacency findings, and caveats present in the supplied SatQuery evidence report. "
                        "Never invent geographic coordinates, capture dates, confidence scores, or unverified land-cover causes. "
                        "Do not alter or recalculate any numbers. Distinguish observed visual differences from confirmed ground changes clearly without repeating the same disclaimer in every section.\n\n"
                        + structure_rule
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"User question: {query}\n\n"
                        "Rewrite and synthesize the complete final SatQuery AI report from this verified evidence:\n\n"
                        f"{report}"
                    ),
                },
            ],
        }
        request = urllib.request.Request(
            self.MISTRAL_API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.MISTRAL_TIMEOUT_SECONDS) as response:
            result = json.loads(response.read().decode("utf-8"))
        try:
            answer = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Mistral returned an unexpected chat-completion response.") from exc
        if not isinstance(answer, str):
            raise ValueError("Mistral returned a non-text report response.")
        answer = answer.strip()
        if not answer:
            raise ValueError(f"Mistral model '{self.MISTRAL_MODEL}' returned an empty response.")
        return answer

    def query_mistral_chat(self, message: str, context: str = "") -> str:
        """Answer Earth-observation copilot chat queries via Mistral AI."""
        api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
        if not api_key:
            raise ValueError("MISTRAL_API_KEY is required for Mistral chat.")
        payload = {
            "model": self.MISTRAL_MODEL,
            "temperature": 0.25,
            "max_tokens": 700,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are SatQuery AI's Earth observation assistant. Answer in clear, helpful English grounded in remote sensing science. "
                        "Do not fabricate satellite coordinates, dates, or confidence percentages. If image analysis context is provided, base your answer strictly on that evidence."
                    ),
                },
                {
                    "role": "user",
                    "content": f"{context}\n\nUser question: {message}".strip(),
                },
            ],
        }
        request = urllib.request.Request(
            self.MISTRAL_API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.MISTRAL_TIMEOUT_SECONDS) as response:
            result = json.loads(response.read().decode("utf-8"))
        answer = result["choices"][0]["message"]["content"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Mistral returned an empty chat response.")
        return answer.strip()

    def _query_mistral_vision(
        self,
        images: List[Image.Image],
        system_context: str,
        prompt: str,
    ) -> str:
        """Send multiple PIL images and structured prompt to Mistral's vision-language model."""
        api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
        if not api_key:
            raise ValueError("MISTRAL_API_KEY is required for Mistral vision analysis.")
        user_content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img in images:
            resized = img.copy()
            resized.thumbnail((512, 512), Image.Resampling.BILINEAR)
            buf = BytesIO()
            resized.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"},
            })
        payload = {
            "model": self.MISTRAL_VISION_MODEL,
            "temperature": 0.15,
            "max_tokens": 350,
            "messages": [
                {"role": "system", "content": system_context},
                {"role": "user", "content": user_content},
            ],
        }
        request = urllib.request.Request(
            self.MISTRAL_API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.MISTRAL_TIMEOUT_SECONDS) as response:
            result = json.loads(response.read().decode("utf-8"))
        answer = result["choices"][0]["message"]["content"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Mistral Vision returned an empty response.")
        return answer.strip()

    def query_ollama_chat(self, message: str, context: str = "") -> str:
        """Answer Earth-observation chat queries via local Ollama Qwen model."""
        payload = {
            "model": self.OLLAMA_MODEL,
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are SatQuery AI's Earth observation assistant. Answer in clear, helpful English grounded in remote sensing science. "
                        "Do not fabricate satellite coordinates, dates, or confidence percentages."
                    ),
                },
                {
                    "role": "user",
                    "content": f"{context}\n\nUser question: {message}".strip(),
                },
            ],
            "options": {
                "temperature": 0.2,
                "num_ctx": 4096,
                "num_predict": 320,
            },
            "keep_alive": "15m",
        }
        request = urllib.request.Request(
            f"{self.OLLAMA_URL.rstrip('/')}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.OLLAMA_TIMEOUT_SECONDS) as response:
            result = json.loads(response.read().decode("utf-8"))
        answer = str(result.get("message", {}).get("content", "")).strip()
        if not answer:
            raise ValueError(f"Ollama model '{self.OLLAMA_MODEL}' returned an empty chat response.")
        return answer

    @staticmethod
    def _encode_pil_data_url(image: Image.Image, max_size: int = 128) -> str:
        thumb = image.copy()
        thumb.thumbnail((max_size, max_size), Image.Resampling.BILINEAR)
        buf = BytesIO()
        thumb.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    def _run_multimodal_change_vlm(
        self,
        *,
        primary_raw: GeoTIFFData,
        secondary_raw: GeoTIFFData,
        secondary_aligned: Optional[GeoTIFFData],
        prob_map: Optional[np.ndarray],
        comparison_available: bool,
        tile_adjacency: Dict[str, Any],
        pair_radiometry: Dict[str, Any],
        comparison_regions: List[Dict[str, Any]],
        acquisition_dates: List[Optional[str]],
    ) -> Dict[str, Any]:
        """
        Pass actual multi-image visual inputs (Image 1, Image 2, aligned/mosaic/heatmap, and central crop pair)
        plus numerical summaries to the best available multimodal VLM (Mistral Vision -> Qwen3-VL -> Ollama Qwen-VL).
        """
        result_meta: Dict[str, Any] = {
            "used": False,
            "provider": None,
            "model": None,
            "images_passed": 0,
            "visual_summary": "",
        }
        provider_mode = os.environ.get("SATQUERY_REPORT_PROVIDER", "auto").strip().lower()
        fallback_vlm = os.environ.get("SATQUERY_FALLBACK_VLM_PROVIDER", "qwen").strip().lower()
        if provider_mode == "local" and fallback_vlm not in {"qwen", "ollama"}:
            return result_meta

        def to_pil(raster: GeoTIFFData) -> Image.Image:
            img = self._prepare_vlm_image(
                raster_tensor=raster.array,
                band_aliases=self._band_aliases_for_raster(raster),
                source_dtype=str(raster.metadata.get("dtype", raster.array.dtype)),
            )
            source_dtype = str(raster.metadata.get("dtype", raster.array.dtype)).lower()
            if raster.count == 3 and source_dtype in {"uint16", "uint32", "int32", "float32", "float64"} and float(np.nanmax(raster.array)) > 10000.0:
                img = Image.fromarray(ArtifactVisualizer.extract_rgb_background(raster), mode="RGB")
            img.thumbnail((512, 512), Image.Resampling.BILINEAR)
            return img

        img1 = to_pil(primary_raw)
        img2 = to_pil(secondary_aligned if (comparison_available and secondary_aligned is not None) else secondary_raw)
        images_to_send: List[Image.Image] = [img1, img2]

        # Include stitched mosaic if adjacent, or difference visualization if aligned
        if not comparison_available and isinstance(tile_adjacency, dict) and tile_adjacency.get("adjacent"):
            rel = str(tile_adjacency.get("relationship") or "horizontal_left_to_right")
            a_np, b_np = np.asarray(img1), np.asarray(img2)
            if a_np.shape == b_np.shape:
                if rel == "horizontal_right_to_left":
                    mosaic_np = np.concatenate([b_np, a_np], axis=1)
                elif rel == "vertical_top_to_bottom":
                    mosaic_np = np.concatenate([a_np, b_np], axis=0)
                elif rel == "vertical_bottom_to_top":
                    mosaic_np = np.concatenate([b_np, a_np], axis=0)
                else:
                    mosaic_np = np.concatenate([a_np, b_np], axis=1)
                mosaic_img = Image.fromarray(mosaic_np, mode="RGB")
                mosaic_img.thumbnail((512, 512), Image.Resampling.BILINEAR)
                images_to_send.append(mosaic_img)
        elif comparison_available and prob_map is not None and prob_map.size > 0:
            diff_u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
            heat_rgb = cv2.cvtColor(cv2.applyColorMap(diff_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
            heat_img = Image.fromarray(heat_rgb, mode="RGB")
            heat_img.thumbnail((512, 512), Image.Resampling.BILINEAR)
            images_to_send.append(heat_img)

        # Include central cropped region pair side-by-side for zoomed-in inspection
        w1, h1 = img1.size
        w2, h2 = img2.size
        c1 = img1.crop((w1 // 4, h1 // 4, (3 * w1) // 4, (3 * h1) // 4)).resize((192, 192), Image.Resampling.BILINEAR)
        c2 = img2.crop((w2 // 4, h2 // 4, (3 * w2) // 4, (3 * h2) // 4)).resize((192, 192), Image.Resampling.BILINEAR)
        crop_pair = Image.new("RGB", (384, 192))
        crop_pair.paste(c1, (0, 0))
        crop_pair.paste(c2, (192, 0))
        images_to_send.append(crop_pair)

        region_lines = "; ".join(
            f"{r['position']}: {r['visible_difference']}"
            for r in comparison_regions[:5]
            if isinstance(r, dict)
        )
        prompt = (
            "You are inspecting a multi-image remote sensing bundle:\n"
            "- Image 1: Reference image.\n"
            "- Image 2: Comparison image.\n"
            + (
                "- Image 3: Difference intensity map (bright/warm = larger shift).\n"
                if comparison_available
                else (
                    "- Image 3: Side-by-side stitched mosaic along the shared tile boundary.\n"
                    if isinstance(tile_adjacency, dict) and tile_adjacency.get("adjacent")
                    else ""
                )
            )
            + "- Final image: Side-by-side zoomed central crop (left=Image 1, right=Image 2).\n\n"
            f"Measured context: aligned={comparison_available}, "
            f"adjacent_tiles={bool(tile_adjacency.get('adjacent'))}, "
            f"dates={acquisition_dates}, "
            f"brightness_delta={pair_radiometry.get('brightness_delta')}, "
            f"region_summary=[{region_lines}].\n\n"
            "Write 2 to 3 crisp, plain-English sentences describing the visible agricultural fields, vegetation/green patches, "
            "dark wooded-looking regions, roads/field boundaries, and how the visual layout differs between Image 1 and Image 2. "
            "Do not invent dates, coordinates, or land-cover causes."
        )
        system_ctx = (
            "You are a senior remote sensing analyst. Describe only what is directly visible across the supplied satellite images and crops. "
            "Do not invent dates, geographic coordinates, or numerical confidence scores."
        )

        # 1) Try Mistral Vision when enabled
        if self._should_use_mistral_report():
            try:
                ans = self._query_mistral_vision(images=images_to_send, system_context=system_ctx, prompt=prompt)
                result_meta.update({
                    "used": True,
                    "provider": "mistral",
                    "model": self.MISTRAL_VISION_MODEL,
                    "images_passed": len(images_to_send),
                    "visual_summary": ans,
                })
                return result_meta
            except Exception as exc:
                logger.warning("Mistral Vision unavailable; falling back to Qwen-VL: %s", exc)

        # 2) Fallback to Qwen3-VL (Transformers if cached) or local Ollama Qwen-VL
        if fallback_vlm in {"qwen", "ollama", "auto"} and provider_mode != "local":
            decoder = getattr(self.router, "decoder", None)
            if (
                decoder
                and getattr(decoder, "is_loaded", False)
                and decoder.model is not None
                and decoder.processor is not None
            ):
                try:
                    ans = self.query_vlm(image=images_to_send, query=prompt, fallback_text="")
                    if ans:
                        result_meta.update({
                            "used": True,
                            "provider": "qwen3-vl",
                            "model": getattr(decoder, "BASE_MODEL", "Qwen/Qwen3-VL-8B-Instruct"),
                            "images_passed": len(images_to_send),
                            "visual_summary": ans,
                        })
                        return result_meta
                except Exception as exc:
                    logger.warning("Local Qwen3-VL Transformers call failed; trying Ollama Qwen-VL: %s", exc)

            try:
                ans = self._query_ollama(images=images_to_send, system_context=system_ctx, query=prompt)
                if ans:
                    result_meta.update({
                        "used": True,
                        "provider": "ollama-qwen-vl",
                        "model": self.OLLAMA_MODEL,
                        "images_passed": len(images_to_send),
                        "visual_summary": ans,
                    })
                    return result_meta
            except Exception as exc:
                logger.warning("Ollama Qwen-VL multimodal inspection unavailable: %s", exc)

        return result_meta

    @staticmethod
    def _insert_plain_language_explanation(report: str, explanation: str) -> str:
        heading = "# Satellite Image Explanation"
        if heading not in report:
            return report
        return report.replace(
            heading,
            f"{heading}\n\n## Plain-language explanation\n\n{explanation}",
            1,
        )

    _query_vlm = query_vlm

    @staticmethod
    def _build_visual_caption_prompt() -> str:
        """Ask for specific visual observations without unsupported land-cover claims."""
        return (
            "Describe this satellite image for someone who has not seen it. In three or four short "
            "sentences, say what stands out: the overall visual pattern, dominant colors and textures, "
            "the shapes or boundaries you can see, and where the main patterns appear in the frame. "
            "Be specific to this image; avoid generic filler. Name a feature only when it is visually "
            "clear. Do not infer land-cover types from color alone or guess what caused a pattern. "
            "If the image looks like a grid, mosaic, false-color rendering, or synthetic pattern, describe "
            "that appearance directly. If details are unclear, say what is still visible rather than "
            "giving only a disclaimer. Do not include numbers, measurements, percentages, coordinates, "
            "dates, confidence, or technical acronyms. Return only the visual description."
        )

    @staticmethod
    def _build_visual_comparison_prompt() -> str:
        """Ask the image model to compare a pair without assuming dates or shared geography."""
        return (
            "Treat these as Image 1 and Image 2; do not assume they show the same place or that either "
            "image is earlier. First describe visible colors and patterns in each image separately. Only "
            "describe a difference as a change in the same scene if clear shared landmarks support that "
            "comparison. Do not infer dates, causes, crop or land-cover classes, or give numbers, "
            "measurements, percentages, coordinates, confidence, or physics claims. Use at most four "
            "short sentences."
        )

    @staticmethod
    def _build_multimodal_scene_prompt(
        task_type: TaskType,
        sensor_info: str = "",
    ) -> str:
        """Ask the vision model for concrete, cautious observations of the supplied imagery."""
        if task_type == TaskType.CROSS_MODAL_FUSION:
            return (
                "Describe each supplied image separately, using concrete visible colors, shapes, textures, "
                "and spatial patterns. If a pattern appears in both, say so without assuming the images "
                "show the same place. Treat optical color and radar brightness as visual appearance, not "
                "proof of a land-cover type. Be specific to these images and avoid generic filler. Do not "
                "guess causes, dates, or measurements. Use three or four short sentences, no digits or "
                "technical acronyms, and return only the description."
            )
        sensor_hint = ""
        if task_type == TaskType.SINGLE_IMAGE_SAR or "SAR" in str(sensor_info).upper():
            sensor_hint = (
                "This is a radar image. Describe its visible brightness and texture patterns without "
                "assuming they prove a particular surface type. "
            )
        return sensor_hint + SatQueryEngine._build_visual_caption_prompt()

    @staticmethod
    def _band_aliases_for_raster(raster: GeoTIFFData) -> List[str]:
        fn_lower = str(raster.file_path or "").lower()
        band_aliases = [f"Band_{i+1}" for i in range(raster.count)]
        if raster.count == 1 and any(k in fn_lower for k in ["ndvi", "ndwi", "evi"]):
            band_aliases = ["NDVI"] if "ndvi" in fn_lower else ["NDWI"] if "ndwi" in fn_lower else ["EVI"]
        elif raster.count in (12, 13):
            band_aliases = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
        elif raster.count <= 2:
            band_aliases = ["VV", "VH"] if raster.count == 2 else ["VV"]
        elif raster.count == 3:
            band_aliases = ["RED", "GREEN", "BLUE"]
        elif raster.count == 4:
            band_aliases = ["RED", "GREEN", "BLUE", "NIR"]
        return band_aliases

    @staticmethod
    def _insert_visual_description(
        report: str,
        caption: str,
        heading: str = "What the image visually looks like",
    ) -> str:
        """Add a short, clearly separated visual caption without changing measured report values."""
        section_boundary = "\n\n## What Can We See?\n"
        caption = " ".join(caption.split()).strip(" -*#")
        if (
            not caption
            or len(caption) > 500
            or re.search(r"\d|%|\b(?:hectares?|square kilometers?|confidence|NDVI|physics|verified)\b", caption, re.I)
        ):
            logger.warning("Omitting visual caption because it contains unsupported analytical details.")
            return report
        if section_boundary not in report:
            logger.warning("Could not place visual caption because the scene-description boundary is missing.")
            return report
        caption_block = f"\n\n### {heading}\n{caption}"
        return report.replace(section_boundary, caption_block + section_boundary, 1)

    @staticmethod
    def _are_rasters_change_comparable(first: GeoTIFFData, second: GeoTIFFData) -> bool:
        """Only compare rasters that share a real reference and compatible bands."""
        if not (
            SatQueryEngine._has_ground_reference(first)
            and SatQueryEngine._has_ground_reference(second)
            and first.count == second.count
            and first.array.shape[1:] == second.array.shape[1:]
            and first.crs == second.crs
        ):
            return False

        first_names = tuple(name.strip().upper() for name in first.band_names)
        second_names = tuple(name.strip().upper() for name in second.band_names)
        if first_names and second_names and first_names != second_names:
            return False

        return np.allclose(
            tuple(first.transform)[:6],
            tuple(second.transform)[:6],
            rtol=0.0,
            atol=1e-9,
        )

    @staticmethod
    def _raster_valid_mask(raster: GeoTIFFData) -> np.ndarray:
        valid = np.all(np.isfinite(raster.array), axis=0)
        if raster.nodata is not None:
            valid &= ~np.all(np.isclose(raster.array, raster.nodata), axis=0)
        return valid

    @staticmethod
    def _reproject_raster_to_grid(
        reference: GeoTIFFData,
        source: GeoTIFFData,
    ) -> Tuple[Optional[GeoTIFFData], Optional[np.ndarray], Dict[str, Any]]:
        """Warp a georeferenced source onto the reference grid without changing either input."""
        details: Dict[str, Any] = {
            "method": "geospatial_reprojection",
            "status": "failed",
            "overlap_fraction": 0.0,
        }
        if not (
            HAS_RASTERIO_FEATURES
            and SatQueryEngine._has_ground_reference(reference)
            and SatQueryEngine._has_ground_reference(source)
            and reference.count == source.count
        ):
            details["reason"] = "Both images need real georeferencing and matching band counts."
            return None, None, details

        source_names = tuple(name.strip().upper() for name in source.band_names)
        reference_names = tuple(name.strip().upper() for name in reference.band_names)
        if source_names and reference_names and source_names != reference_names:
            details["reason"] = "The images do not contain the same named bands in the same order."
            return None, None, details

        aligned = np.zeros(
            (source.count, reference.height, reference.width),
            dtype=source.array.dtype,
        )
        try:
            for band_index in range(source.count):
                reproject(
                    source=source.array[band_index],
                    destination=aligned[band_index],
                    src_transform=source.transform,
                    src_crs=source.crs,
                    src_nodata=source.nodata,
                    dst_transform=reference.transform,
                    dst_crs=reference.crs,
                    dst_nodata=0,
                    resampling=Resampling.bilinear,
                )

            source_valid = SatQueryEngine._raster_valid_mask(source).astype(np.uint8)
            overlap = np.zeros((reference.height, reference.width), dtype=np.uint8)
            reproject(
                source=source_valid,
                destination=overlap,
                src_transform=source.transform,
                src_crs=source.crs,
                src_nodata=0,
                dst_transform=reference.transform,
                dst_crs=reference.crs,
                dst_nodata=0,
                resampling=Resampling.nearest,
            )
        except (ValueError, TypeError, rasterio.errors.RasterioError) as exc:
            details["reason"] = f"Geospatial reprojection failed: {exc}"
            return None, None, details

        valid_overlap = overlap.astype(bool) & SatQueryEngine._raster_valid_mask(reference)
        reference_valid_count = int(np.sum(SatQueryEngine._raster_valid_mask(reference)))
        overlap_fraction = float(np.sum(valid_overlap) / max(1, reference_valid_count))
        details["overlap_fraction"] = round(overlap_fraction, 4)
        if overlap_fraction < 0.5:
            details["reason"] = "The images overlap on less than half of the reference image."
            return None, None, details

        details["status"] = "aligned"
        details["reason"] = "Both source rasters have georeferencing and were placed on the same map grid."
        aligned_source = replace(
            source,
            array=aligned,
            width=reference.width,
            height=reference.height,
            transform=reference.transform,
            bounds=reference.bounds,
            metadata={**source.metadata, "aligned_to_reference_grid": True},
        )
        return aligned_source, valid_overlap, details

    @staticmethod
    def _compute_ssim_stats(
        gray1: np.ndarray,
        gray2: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
    ) -> Tuple[float, np.ndarray]:
        """Compute structural similarity (SSIM) map and mean over valid pixels."""
        a = gray1.astype(np.float32)
        b = gray2.astype(np.float32)
        if min(a.shape[0], a.shape[1]) < 3:
            diff = np.abs(a - b) / 255.0
            ssim_map = np.clip(1.0 - diff, 0.0, 1.0).astype(np.float32)
            vals = ssim_map[valid_mask] if valid_mask is not None and np.any(valid_mask) else ssim_map.ravel()
            return float(np.mean(vals)) if vals.size else 1.0, ssim_map
        k_dim = min(11, a.shape[0] | 1, a.shape[1] | 1)
        if k_dim % 2 == 0:
            k_dim = max(3, k_dim - 1)
        ksize = (k_dim, k_dim)
        sigma = 1.5
        c1 = (0.01 * 255.0) ** 2
        c2 = (0.03 * 255.0) ** 2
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
        ssim_map = np.clip(num / den, -1.0, 1.0).astype(np.float32)
        vals = ssim_map[valid_mask] if valid_mask is not None and np.any(valid_mask) else ssim_map.ravel()
        return float(np.mean(vals)) if vals.size else 0.0, ssim_map

    @staticmethod
    def _check_tile_adjacency(first: GeoTIFFData, second: GeoTIFFData) -> Dict[str, Any]:
        """Detect whether two unreferenced rasters are continuous side-by-side or vertical mosaic neighbors."""
        result: Dict[str, Any] = {
            "adjacent": False,
            "relationship": None,
            "border_pair": None,
            "correlation": None,
            "mean_abs_diff": None,
        }
        if first.count != second.count or first.count == 0:
            return result

        def norm_u8(arr: np.ndarray, raster: GeoTIFFData) -> np.ndarray:
            dtype_str = str(raster.metadata.get("dtype", arr.dtype)).lower()
            if dtype_str in {"uint8", "byte", "|u1", "u1"}:
                return np.clip(arr.astype(np.float32), 0.0, 255.0)
            low, high = np.nanpercentile(arr, (1, 99))
            if not np.isfinite(low) or not np.isfinite(high) or high <= low:
                return np.zeros_like(arr, dtype=np.float32)
            return np.clip((arr.astype(np.float32) - low) * (255.0 / (high - low)), 0.0, 255.0)

        a = norm_u8(first.array, first)
        b = norm_u8(second.array, second)
        candidates = []
        if first.height == second.height and first.height >= 32:
            candidates.extend([
                ("horizontal_left_to_right", "image1_right_to_image2_left", a[:, :, -1], b[:, :, 0]),
                ("horizontal_right_to_left", "image1_left_to_image2_right", a[:, :, 0], b[:, :, -1]),
            ])
        if first.width == second.width and first.width >= 32:
            candidates.extend([
                ("vertical_top_to_bottom", "image1_bottom_to_image2_top", a[:, -1, :], b[:, 0, :]),
                ("vertical_bottom_to_top", "image1_top_to_image2_bottom", a[:, 0, :], b[:, -1, :]),
            ])

        best_score = -1.0
        best_item = None
        for rel, pair_name, edge_a, edge_b in candidates:
            va = edge_a.ravel()
            vb = edge_b.ravel()
            if va.std() < 2.0 or vb.std() < 2.0:
                continue
            corr = float(np.corrcoef(va, vb)[0, 1])
            mae = float(np.mean(np.abs(va - vb)))
            if np.isfinite(corr) and corr > best_score:
                best_score = corr
                best_item = (rel, pair_name, corr, mae)

        if best_item is not None and best_item[2] >= 0.85 and best_item[3] <= 12.0:
            result.update({
                "adjacent": True,
                "relationship": best_item[0],
                "border_pair": best_item[1],
                "correlation": round(best_item[2], 4),
                "mean_abs_diff": round(best_item[3], 2),
            })
        return result

    @staticmethod
    def _analyze_pair_radiometry_and_structure(
        first: GeoTIFFData,
        second: GeoTIFFData,
        valid_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Compare brightness, color balance, structural similarity, and field-grid layout across two images."""
        def to_u8_rgb(raster: GeoTIFFData) -> Optional[np.ndarray]:
            if raster.count < 3:
                return None
            return np.asarray(
                SatQueryEngine._prepare_vlm_image(
                    raster_tensor=raster.array,
                    band_aliases=SatQueryEngine._band_aliases_for_raster(raster),
                    source_dtype=str(raster.metadata.get("dtype", raster.array.dtype)),
                ),
                dtype=np.float32,
            )

        rgb1 = to_u8_rgb(first)
        rgb2 = to_u8_rgb(second)
        if rgb1 is None or rgb2 is None:
            return {"comparable_bands": first.count == second.count}

        g1 = cv2.cvtColor(np.clip(rgb1, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        g2 = cv2.cvtColor(np.clip(rgb2, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)

        def dominant_orientation(gray: np.ndarray) -> Optional[float]:
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.hypot(gx, gy)
            thresh = np.percentile(mag, 85)
            strong = mag >= thresh
            if not np.any(strong):
                return None
            angles = np.degrees(np.arctan2(gy[strong], gx[strong])).astype(np.float64) % 90.0
            bin_idx = np.clip((angles // 5.0).astype(np.int64), 0, 17)
            hist = np.bincount(bin_idx, weights=mag[strong].astype(np.float64), minlength=18)
            peak = int(np.argmax(hist))
            return round(float(peak * 5.0 + 2.5), 1)

        ori1 = dominant_orientation(g1)
        ori2 = dominant_orientation(g2)

        same_shape = g1.shape == g2.shape
        gray_corr = None
        grad_corr = None
        mean_ssim = None
        if same_shape:
            mask_flat = valid_mask.ravel() if valid_mask is not None and valid_mask.shape == g1.shape else None
            a_vals = g1.ravel()[mask_flat] if mask_flat is not None else g1.ravel()
            b_vals = g2.ravel()[mask_flat] if mask_flat is not None else g2.ravel()
            if a_vals.size > 10 and a_vals.std() > 1e-3 and b_vals.std() > 1e-3:
                gray_corr = round(float(np.corrcoef(a_vals, b_vals)[0, 1]), 4)
            gx1, gy1 = cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3)
            gx2, gy2 = cv2.Sobel(g2, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g2, cv2.CV_32F, 0, 1, ksize=3)
            gm1, gm2 = np.hypot(gx1, gy1).ravel(), np.hypot(gx2, gy2).ravel()
            if mask_flat is not None:
                gm1, gm2 = gm1[mask_flat], gm2[mask_flat]
            if gm1.size > 10 and gm1.std() > 1e-3 and gm2.std() > 1e-3:
                grad_corr = round(float(np.corrcoef(gm1, gm2)[0, 1]), 4)
            ssim_val, _ = SatQueryEngine._compute_ssim_stats(g1, g2, valid_mask if valid_mask is not None and valid_mask.shape == g1.shape else None)
            mean_ssim = round(float(ssim_val), 4)

        b1_mean, b2_mean = float(g1.mean()), float(g2.mean())
        b1_std, b2_std = float(g1.std()), float(g2.std())
        exg1 = float((2.0 * rgb1[:, :, 1] - rgb1[:, :, 0] - rgb1[:, :, 2]).mean())
        exg2 = float((2.0 * rgb2[:, :, 1] - rgb2[:, :, 0] - rgb2[:, :, 2]).mean())
        rgb1_mean = [round(float(rgb1[:, :, c].mean()), 1) for c in range(3)]
        rgb2_mean = [round(float(rgb2[:, :, c].mean()), 1) for c in range(3)]

        brightness_delta = round(b2_mean - b1_mean, 2)
        contrast_delta = round(b2_std - b1_std, 2)
        exg_delta = round(exg2 - exg1, 2)
        radiometric_comparable = abs(brightness_delta) <= 15.0 and abs(contrast_delta) <= 12.0

        return {
            "comparable_bands": first.count == second.count,
            "gray_correlation": gray_corr,
            "gradient_correlation": grad_corr,
            "mean_ssim": mean_ssim,
            "image1_brightness_mean": round(b1_mean, 1),
            "image2_brightness_mean": round(b2_mean, 1),
            "brightness_delta": brightness_delta,
            "contrast_delta": contrast_delta,
            "image1_rgb_mean": rgb1_mean,
            "image2_rgb_mean": rgb2_mean,
            "image1_green_excess": round(exg1, 2),
            "image2_green_excess": round(exg2, 2),
            "green_excess_delta": exg_delta,
            "radiometric_comparable": radiometric_comparable,
            "image1_dominant_edge_deg": ori1,
            "image2_dominant_edge_deg": ori2,
        }

    @staticmethod
    def _register_unreferenced_rgb_pair(
        reference: GeoTIFFData,
        source: GeoTIFFData,
    ) -> Tuple[Optional[GeoTIFFData], Optional[np.ndarray], Dict[str, Any]]:
        """Conservatively align unreferenced RGB images using multi-pass distributed affine feature matching."""
        details: Dict[str, Any] = {
            "method": "feature_based_affine",
            "status": "failed",
            "tentative_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
            "reference_feature_coverage": 0.0,
            "source_feature_coverage": 0.0,
            "median_reprojection_error_pixels": None,
            "overlap_fraction": 0.0,
            "methods_tried": [],
        }
        if reference.count != 3 or source.count != 3:
            details["reason"] = "Automatic image matching is limited to three-band RGB inputs."
            return None, None, details

        def to_uint8(rgb: np.ndarray) -> np.ndarray:
            image = np.moveaxis(rgb, 0, -1)
            if image.dtype == np.uint8:
                return image
            low, high = np.nanpercentile(image, (1, 99))
            if not np.isfinite(low) or not np.isfinite(high) or high <= low:
                return np.zeros(image.shape, dtype=np.uint8)
            return np.clip((image.astype(np.float32) - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)

        reference_rgb = to_uint8(reference.array)
        source_rgb = to_uint8(source.array)
        reference_gray = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2GRAY)
        source_gray = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2GRAY)

        if reference_gray.shape == source_gray.shape:
            g1f = reference_gray.astype(np.float32)
            g2f = source_gray.astype(np.float32)
            if g1f.std() > 1e-3 and g2f.std() > 1e-3:
                details["direct_gray_correlation"] = round(float(np.corrcoef(g1f.ravel(), g2f.ravel())[0, 1]), 4)
            gx1, gy1 = cv2.Sobel(g1f, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g1f, cv2.CV_32F, 0, 1, ksize=3)
            gx2, gy2 = cv2.Sobel(g2f, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g2f, cv2.CV_32F, 0, 1, ksize=3)
            gm1, gm2 = np.hypot(gx1, gy1).ravel(), np.hypot(gx2, gy2).ravel()
            if gm1.std() > 1e-3 and gm2.std() > 1e-3:
                details["direct_gradient_correlation"] = round(float(np.corrcoef(gm1, gm2)[0, 1]), 4)
            ssim_mean, _ = SatQueryEngine._compute_ssim_stats(g1f, g2f)
            details["direct_mean_ssim"] = round(float(ssim_mean), 4)

        def hull_coverage(points: np.ndarray, width: int, height: int) -> float:
            if len(points) < 3:
                return 0.0
            hull = cv2.convexHull(points.astype(np.float32))
            return float(cv2.contourArea(hull) / max(1, width * height))

        def try_feature_pass(
            ref_img: np.ndarray,
            src_img: np.ndarray,
            detector_name: str,
            use_root_sift: bool = False,
        ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
            pass_info: Dict[str, Any] = {
                "detector": detector_name,
                "tentative_matches": 0,
                "inliers": 0,
                "inlier_ratio": 0.0,
                "reference_feature_coverage": 0.0,
                "source_feature_coverage": 0.0,
                "median_reprojection_error_pixels": None,
                "overlap_fraction": 0.0,
            }
            if detector_name.startswith("SIFT") and hasattr(cv2, "SIFT_create"):
                detector = cv2.SIFT_create(nfeatures=3000)
                norm_type = cv2.NORM_L2
                ratio_threshold = 0.72
            else:
                detector = cv2.ORB_create(nfeatures=3000)
                norm_type = cv2.NORM_HAMMING
                ratio_threshold = 0.78

            ref_kp, ref_desc = detector.detectAndCompute(ref_img, None)
            src_kp, src_desc = detector.detectAndCompute(src_img, None)
            if ref_desc is None or src_desc is None:
                pass_info["reason"] = "The images did not contain enough repeatable visual features to match."
                return None, None, pass_info

            if use_root_sift and detector_name.startswith("SIFT"):
                ref_desc = np.sqrt(ref_desc / (ref_desc.sum(axis=1, keepdims=True) + 1e-7))
                src_desc = np.sqrt(src_desc / (src_desc.sum(axis=1, keepdims=True) + 1e-7))

            matcher = cv2.BFMatcher(norm_type)
            paired_matches = matcher.knnMatch(src_desc, ref_desc, k=2)
            good_matches = [
                first_match
                for pair in paired_matches
                if len(pair) == 2
                for first_match, second_match in [pair]
                if first_match.distance < ratio_threshold * second_match.distance
            ]
            pass_info["tentative_matches"] = len(good_matches)
            if len(good_matches) < 4:
                pass_info["reason"] = "The images did not produce enough matching visual features."
                return None, None, pass_info

            src_pts = np.float32([src_kp[m.queryIdx].pt for m in good_matches])
            ref_pts = np.float32([ref_kp[m.trainIdx].pt for m in good_matches])
            affine, inlier_mask = cv2.estimateAffinePartial2D(
                src_pts,
                ref_pts,
                method=cv2.RANSAC,
                ransacReprojThreshold=3.0,
                maxIters=5000,
                confidence=0.99,
                refineIters=10,
            )
            if affine is None or inlier_mask is None:
                pass_info["reason"] = "Feature matching could not produce a stable image alignment."
                return None, None, pass_info

            inliers = inlier_mask.ravel().astype(bool)
            inlier_count = int(np.sum(inliers))
            inlier_ratio = float(inlier_count / max(1, len(good_matches)))
            ref_cov = hull_coverage(ref_pts[inliers], reference.width, reference.height)
            src_cov = hull_coverage(src_pts[inliers], source.width, source.height)
            projected = cv2.transform(src_pts[inliers].reshape(-1, 1, 2), affine).reshape(-1, 2)
            residuals = np.linalg.norm(projected - ref_pts[inliers], axis=1)
            median_err = float(np.median(residuals)) if residuals.size else float("inf")
            scale = float(np.hypot(affine[0, 0], affine[1, 0]))
            rot_deg = float(np.degrees(np.arctan2(affine[1, 0], affine[0, 0])))

            overlap_src = SatQueryEngine._raster_valid_mask(source).astype(np.uint8) * 255
            overlap_warped = cv2.warpAffine(
                overlap_src,
                affine,
                (reference.width, reference.height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            valid_overlap = (overlap_warped > 0) & SatQueryEngine._raster_valid_mask(reference)
            overlap_fraction = float(np.mean(valid_overlap))

            pass_info.update({
                "inliers": inlier_count,
                "inlier_ratio": round(inlier_ratio, 4),
                "reference_feature_coverage": round(ref_cov, 4),
                "source_feature_coverage": round(src_cov, 4),
                "median_reprojection_error_pixels": round(median_err, 3),
                "overlap_fraction": round(overlap_fraction, 4),
                "estimated_scale": round(scale, 4),
                "estimated_rotation_degrees": round(rot_deg, 2),
            })

            failure_reasons = []
            if len(good_matches) < 20:
                failure_reasons.append("fewer than 20 tentative matches")
            if inlier_count < 12:
                failure_reasons.append("fewer than 12 geometrically consistent matches")
            if inlier_ratio < 0.35:
                failure_reasons.append("less than 35% of tentative matches agree on one alignment")
            if ref_cov < 0.25 or src_cov < 0.25:
                failure_reasons.append("matching features cover less than a quarter of both images")
            if median_err > 2.5:
                failure_reasons.append("median alignment error exceeds 2.5 pixels")
            if not 0.8 <= scale <= 1.25:
                failure_reasons.append("estimated scale is outside the acceptable range")
            if overlap_fraction < 0.5:
                failure_reasons.append("less than half of the reference image overlaps")
            if failure_reasons:
                pass_info["reason"] = "Automatic alignment was rejected: " + "; ".join(failure_reasons) + "."
                return None, None, pass_info

            return affine, valid_overlap, pass_info

        primary_detector = "SIFT" if hasattr(cv2, "SIFT_create") else "ORB"
        details["methods_tried"].append(primary_detector)
        affine, valid_overlap, pass_info = try_feature_pass(reference_gray, source_gray, primary_detector)
        best_pass = pass_info

        if affine is None and hasattr(cv2, "SIFT_create") and min(reference_gray.shape[:2]) >= 64:
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            ref_clahe = clahe.apply(reference_gray)
            src_clahe = clahe.apply(source_gray)
            details["methods_tried"].append("CLAHE_RootSIFT")
            affine, valid_overlap, clahe_info = try_feature_pass(ref_clahe, src_clahe, "SIFT (CLAHE)", use_root_sift=True)
            if affine is not None:
                best_pass = clahe_info

        details.update(best_pass)
        if affine is None or valid_overlap is None:
            return None, None, details

        source_array = np.moveaxis(source.array, 0, -1)
        aligned_array = cv2.warpAffine(
            source_array,
            affine,
            (reference.width, reference.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if aligned_array.ndim == 2:
            aligned_array = aligned_array[:, :, np.newaxis]
        aligned_source = replace(
            source,
            array=np.moveaxis(aligned_array, -1, 0),
            width=reference.width,
            height=reference.height,
            transform=reference.transform,
            bounds=reference.bounds,
            metadata={**source.metadata, "registered_to_reference_image": True},
        )
        details["status"] = "aligned_image_space"
        details["reason"] = (
            "The images were aligned using distributed visual features; this does not verify their "
            "geographic location or capture dates."
        )
        details["affine_transform"] = affine.round(6).tolist()
        return aligned_source, valid_overlap, details

    @staticmethod
    def _summarize_rgb_scene(raster: GeoTIFFData) -> Optional[Dict[str, Any]]:
        """Describe visible RGB color patterns, dark/bright green tones, tan fields, and grid layout without assigning confirmed land-cover classes."""
        if raster.count != 3:
            return None
        source_dtype = str(raster.metadata.get("dtype", raster.array.dtype)).lower()
        if source_dtype in {"uint16", "uint32", "int32", "float32", "float64"} and float(np.nanmax(raster.array)) > 10000.0:
            rgb_u8 = ArtifactVisualizer.extract_rgb_background(raster)
        else:
            rgb_u8 = np.asarray(
                SatQueryEngine._prepare_vlm_image(
                    raster_tensor=raster.array,
                    band_aliases=SatQueryEngine._band_aliases_for_raster(raster),
                    source_dtype=source_dtype,
                ),
                dtype=np.uint8,
            )
        hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)
        hue, saturation, value = cv2.split(hsv)
        r = rgb_u8[:, :, 0].astype(np.float32)
        g = rgb_u8[:, :, 1].astype(np.float32)
        b = rgb_u8[:, :, 2].astype(np.float32)
        exg = 2.0 * g - r - b

        # Separate dark wooded-looking green, brighter cultivated-looking green, tan/brown fields, and pale tones
        dark_green_tone = (value <= 60) & (saturation >= 35) & ((exg >= 4.0) | ((hue >= 24) & (hue <= 95)))
        bright_green_tone = (
            np.logical_not(dark_green_tone.copy())
            & (value > 60)
            & (saturation >= 35)
            & (hue >= 19)
            & (hue <= 95)
            & (exg >= 10.0)
        )
        green_tone = np.logical_or(dark_green_tone.copy(), bright_green_tone.copy())
        tan_tone = np.logical_not(green_tone.copy()) & (value > 55) & (saturation >= 25) & (hue >= 4) & (hue <= 26)
        pale_tone = np.logical_not(green_tone.copy()) & np.logical_not(tan_tone.copy()) & (saturation < 25) & (value >= 115)

        kernel = np.ones((5, 5), dtype=np.uint8)
        dark_green_mask = cv2.morphologyEx(
            dark_green_tone.astype(np.uint8), cv2.MORPH_CLOSE, kernel
        )
        component_count, _, component_stats, centroids = cv2.connectedComponentsWithStats(
            dark_green_mask, connectivity=8
        )
        min_component_area = max(64, int(raster.width * raster.height * 0.005))

        def position_for(x: float, y: float) -> str:
            vertical = "upper" if y < raster.height / 3 else "lower" if y >= raster.height * 2 / 3 else "center"
            horizontal = "left" if x < raster.width / 3 else "right" if x >= raster.width * 2 / 3 else "center"
            if vertical == horizontal == "center":
                return "center"
            if vertical == "center":
                return f"center-{horizontal}"
            if horizontal == "center":
                return f"{vertical}-center"
            return f"{vertical}-{horizontal}"

        def patch_record(stats_row: np.ndarray, centroid: np.ndarray, kind: str) -> Dict[str, Any]:
            area = int(stats_row[cv2.CC_STAT_AREA])
            cmin = int(stats_row[cv2.CC_STAT_LEFT])
            rmin = int(stats_row[cv2.CC_STAT_TOP])
            bw = int(stats_row[cv2.CC_STAT_WIDTH])
            bh = int(stats_row[cv2.CC_STAT_HEIGHT])
            return {
                "kind": kind,
                "position": position_for(float(centroid[0]), float(centroid[1])),
                "area_percentage": round(area / max(1, raster.width * raster.height) * 100, 2),
                "pixel_box": [cmin, rmin, cmin + bw - 1, rmin + bh - 1],
                "x": round((cmin / max(1, raster.width)) * 100.0, 1),
                "y": round((rmin / max(1, raster.height)) * 100.0, 1),
                "width": round((bw / max(1, raster.width)) * 100.0, 1),
                "height": round((bh / max(1, raster.height)) * 100.0, 1),
            }

        patches = []
        for component_id in range(1, component_count):
            area = int(component_stats[component_id, cv2.CC_STAT_AREA])
            if area < min_component_area:
                continue
            patches.append(patch_record(component_stats[component_id], centroids[component_id], "dark_green"))
        patches.sort(key=lambda item: item["area_percentage"], reverse=True)

        # Bright-green patch positions
        bright_green_mask = cv2.morphologyEx(
            bright_green_tone.astype(np.uint8), cv2.MORPH_CLOSE, kernel
        )
        bg_count, _, bg_stats, bg_centroids = cv2.connectedComponentsWithStats(
            bright_green_mask, connectivity=8
        )
        bright_patches = []
        for cid in range(1, bg_count):
            area = int(bg_stats[cid, cv2.CC_STAT_AREA])
            if area < min_component_area:
                continue
            bright_patches.append(patch_record(bg_stats[cid], bg_centroids[cid], "bright_green"))
        bright_patches.sort(key=lambda item: item["area_percentage"], reverse=True)

        total_pixels = max(1, raster.width * raster.height)
        total_dark_green_pct = float(np.sum(dark_green_tone)) / total_pixels * 100.0
        total_bright_green_pct = float(np.sum(bright_green_tone)) / total_pixels * 100.0
        total_green_pct = float(np.sum(green_tone)) / total_pixels * 100.0
        total_tan_pct = float(np.sum(tan_tone)) / total_pixels * 100.0
        total_pale_pct = float(np.sum(pale_tone)) / total_pixels * 100.0

        # Check dominant boundary orientation (diagonal field grid vs orthogonal)
        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        strong = mag >= np.percentile(mag, 85)
        grid_pattern = "mixed"
        if np.any(strong):
            angles = np.degrees(np.arctan2(gy[strong], gx[strong])).astype(np.float64) % 90.0
            bin_idx = np.clip((angles // 10.0).astype(np.int64), 0, 8)
            hist = np.bincount(bin_idx, weights=mag[strong].astype(np.float64), minlength=9)
            peak_bin = int(np.argmax(hist))
            peak_deg = peak_bin * 10.0 + 5.0
            if 20.0 <= peak_deg <= 70.0:
                grid_pattern = "diagonal_rectangular_plots"
            else:
                grid_pattern = "orthogonal_rectangular_plots"

        def describe_region_tones(dg: float, bg: float, tb: float, pl: float) -> str:
            parts = []
            if tb >= 58.0:
                parts.append("mostly tan and brown field-like plots")
            elif tb >= 35.0:
                parts.append("broad tan and brown field areas")
            if dg >= 38.0:
                parts.append("extensive dark-green wooded-looking patches")
            elif dg >= 18.0:
                parts.append("notable dark-green tree-like patches")
            elif dg >= 6.0:
                parts.append("smaller dark-green patches")
            if bg >= 25.0:
                parts.append("prominent brighter green cultivated-looking plots")
            elif bg >= 10.0:
                parts.append("several brighter green patches")
            elif bg >= 3.0:
                parts.append("a few small brighter green plots")
            if pl >= 10.0:
                parts.append("pale exposed or bright surfaces")
            if not parts:
                return "a balanced mix of tan, dark-green, and muted tones"
            if len(parts) == 1:
                return parts[0]
            if len(parts) == 2:
                return f"{parts[0]} and {parts[1]}"
            return ", ".join(parts[:-1]) + f", and {parts[-1]}"

        regions = []
        h_mid, w_mid = raster.height // 2, raster.width // 2
        region_defs = (
            ("upper-left", slice(0, h_mid), slice(0, w_mid)),
            ("upper-right", slice(0, h_mid), slice(w_mid, raster.width)),
            ("lower-left", slice(h_mid, raster.height), slice(0, w_mid)),
            ("lower-right", slice(h_mid, raster.height), slice(w_mid, raster.width)),
            ("center", slice(raster.height // 4, (3 * raster.height) // 4), slice(raster.width // 4, (3 * raster.width) // 4)),
        )
        for name, y_slice, x_slice in region_defs:
            region_pixels = max(1, (y_slice.stop - y_slice.start) * (x_slice.stop - x_slice.start))
            dg_pct = round(float(np.sum(dark_green_tone[y_slice, x_slice])) / region_pixels * 100.0, 1)
            bg_pct = round(float(np.sum(bright_green_tone[y_slice, x_slice])) / region_pixels * 100.0, 1)
            gr_pct = round(float(np.sum(green_tone[y_slice, x_slice])) / region_pixels * 100.0, 1)
            tb_pct = round(float(np.sum(tan_tone[y_slice, x_slice])) / region_pixels * 100.0, 1)
            pl_pct = round(float(np.sum(pale_tone[y_slice, x_slice])) / region_pixels * 100.0, 1)
            regions.append(
                {
                    "position": name,
                    "green_tone_percentage": gr_pct,
                    "dark_green_tone_percentage": dg_pct,
                    "bright_green_tone_percentage": bg_pct,
                    "tan_brown_tone_percentage": tb_pct,
                    "pale_tone_percentage": pl_pct,
                    "mean_exg": round(float(np.mean(exg[y_slice, x_slice])), 1),
                    "mean_brightness": round(float(np.mean(value[y_slice, x_slice])), 1),
                    "visual_description": describe_region_tones(dg_pct, bg_pct, tb_pct, pl_pct),
                }
            )

        visible_tones = []
        if total_tan_pct >= 20.0:
            visible_tones.append("tan and brown rectangular plot-like fields")
        elif total_tan_pct >= 8.0:
            visible_tones.append("tan/brown areas")
        if total_dark_green_pct >= 12.0:
            visible_tones.append("large dark-green wooded-looking patches")
        if total_bright_green_pct >= 10.0:
            visible_tones.append("brighter green cultivated-looking plots")
        elif total_green_pct >= 8.0 and total_dark_green_pct < 12.0:
            visible_tones.append("green-toned patches")
        if not visible_tones:
            visible_tones.append("a mix of visible tones")

        prominent_positions = list(dict.fromkeys(
            patch["position"] for patch in patches
        ))[:3]
        patch_description = (
            f" Prominent dark-green patches sit near {', '.join(prominent_positions)}."
            if prominent_positions
            else ""
        )
        bright_positions = list(dict.fromkeys(
            patch["position"] for patch in bright_patches
        ))[:2]
        bright_description = (
            f" Brighter green plots appear near {', '.join(bright_positions)}."
            if bright_positions
            else ""
        )

        return {
            "description": (
                f"{', '.join(visible_tones)}."
                + patch_description
                + bright_description
            ),
            "grid_pattern": grid_pattern,
            "totals": {
                "dark_green_percentage": round(total_dark_green_pct, 1),
                "bright_green_percentage": round(total_bright_green_pct, 1),
                "green_percentage": round(total_green_pct, 1),
                "tan_brown_percentage": round(total_tan_pct, 1),
                "pale_percentage": round(total_pale_pct, 1),
                "mean_brightness": round(float(np.mean(value)), 1),
                "mean_exg": round(float(np.mean(exg)), 1),
            },
            "largest_dark_green_patches": patches[:5],
            "largest_bright_green_patches": bright_patches[:5],
            "regions": regions,
        }

    @staticmethod
    def _build_comparison_regions_and_reliability(
        *,
        comparison_available: bool,
        comparison_alignment: Dict[str, Any],
        tile_adjacency: Dict[str, Any],
        pair_radiometry: Dict[str, Any],
        summaries: List[Optional[Dict[str, Any]]],
        rgb_change_summary: Optional[Dict[str, Any]],
        has_ground_reference_pair: bool,
        has_ground_scale_pair: bool,
        weights_loaded: bool,
        images_are_rgb: bool,
        acquisition_dates: List[Optional[str]],
        changed_pixel_count: int,
        total_pixels: int,
        primary_raster: Optional[GeoTIFFData] = None,
        secondary_raster: Optional[GeoTIFFData] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Synthesize structured region-by-region visual comparisons and reliability metadata."""
        first_summary = summaries[0] if len(summaries) > 0 and isinstance(summaries[0], dict) else None
        second_summary = summaries[1] if len(summaries) > 1 and isinstance(summaries[1], dict) else None
        is_adjacent = bool(tile_adjacency.get("adjacent"))
        method = str(comparison_alignment.get("method", "not_attempted"))

        def render_u8_rgb(raster: Optional[GeoTIFFData]) -> Optional[Image.Image]:
            if raster is None or raster.count < 3:
                return None
            src_dtype = str(raster.metadata.get("dtype", raster.array.dtype)).lower()
            if src_dtype in {"uint16", "uint32", "int32", "float32", "float64"} and float(np.nanmax(raster.array)) > 10000.0:
                return Image.fromarray(ArtifactVisualizer.extract_rgb_background(raster), mode="RGB")
            return SatQueryEngine._prepare_vlm_image(
                raster_tensor=raster.array,
                band_aliases=SatQueryEngine._band_aliases_for_raster(raster),
                source_dtype=src_dtype,
            )

        pil1 = render_u8_rgb(primary_raster)
        pil2 = render_u8_rgb(secondary_raster)

        def crop_data_url(img: Optional[Image.Image], pos_key: str) -> Optional[str]:
            if img is None:
                return None
            w, h = img.size
            boxes = {
                "upper-left": (0, 0, w // 2, h // 2),
                "upper-right": (w // 2, 0, w, h // 2),
                "center": (w // 4, h // 4, (3 * w) // 4, (3 * h) // 4),
                "lower-left": (0, h // 2, w // 2, h),
                "lower-right": (w // 2, h // 2, w, h),
            }
            box = boxes.get(pos_key)
            if not box:
                return None
            return SatQueryEngine._encode_pil_data_url(img.crop(box), max_size=128)

        first_regions = {
            r.get("position"): r
            for r in (first_summary.get("regions", []) if first_summary else [])
            if isinstance(r, dict)
        }
        second_regions = {
            r.get("position"): r
            for r in (second_summary.get("regions", []) if second_summary else [])
            if isinstance(r, dict)
        }
        change_regions = {
            r.get("position"): r
            for r in ((rgb_change_summary or {}).get("regions", []) if isinstance(rgb_change_summary, dict) else [])
            if isinstance(r, dict)
        }

        ordered_positions = [
            ("upper-left", "Upper Left"),
            ("upper-right", "Upper Right"),
            ("center", "Central"),
            ("lower-left", "Lower Left"),
            ("lower-right", "Lower Right"),
        ]
        comparison_regions: List[Dict[str, Any]] = []
        for pos_key, pos_label in ordered_positions:
            r1 = first_regions.get(pos_key)
            r2 = second_regions.get(pos_key)
            if not r1 or not r2:
                continue

            obs1 = str(r1.get("visual_description") or "mixed field and wooded tones")
            obs2 = str(r2.get("visual_description") or "mixed field and wooded tones")

            dg1 = float(r1.get("dark_green_tone_percentage", 0.0))
            dg2 = float(r2.get("dark_green_tone_percentage", 0.0))
            bg1 = float(r1.get("bright_green_tone_percentage", 0.0))
            bg2 = float(r2.get("bright_green_tone_percentage", 0.0))
            tb1 = float(r1.get("tan_brown_tone_percentage", 0.0))
            tb2 = float(r2.get("tan_brown_tone_percentage", 0.0))

            diff_notes = []
            if bg2 - bg1 >= 8.0:
                diff_notes.append(f"brighter green cultivated-looking plots are much more visible in Image 2 (~{bg2:.0f}% vs ~{bg1:.0f}% in Image 1)")
            elif bg1 - bg2 >= 8.0:
                diff_notes.append(f"brighter green plots are more visible in Image 1 (~{bg1:.0f}% vs ~{bg2:.0f}% in Image 2)")
            if dg2 - dg1 >= 9.0:
                diff_notes.append(f"dark-green wooded-looking cover occupies more of this quadrant in Image 2 (~{dg2:.0f}% vs ~{dg1:.0f}%)")
            elif dg1 - dg2 >= 9.0:
                diff_notes.append(f"dark-green wooded-looking cover occupies more of this area in Image 1 (~{dg1:.0f}% vs ~{dg2:.0f}%)")
            if tb2 - tb1 >= 12.0:
                diff_notes.append(f"tan and brown fields take up a larger share in Image 2 (~{tb2:.0f}% vs ~{tb1:.0f}%)")
            elif tb1 - tb2 >= 12.0:
                diff_notes.append(f"tan and brown fields take up a larger share in Image 1 (~{tb1:.0f}% vs ~{tb2:.0f}%)")

            if not diff_notes:
                chg_r = change_regions.get(pos_key)
                if comparison_available and chg_r and float(chg_r.get("changed_percentage", 0.0)) >= 10.0:
                    deltas = chg_r.get("mean_rgb_delta", [0.0, 0.0, 0.0])
                    bright_d = sum(deltas) / 3.0 if len(deltas) == 3 else 0.0
                    if bright_d >= 5.0:
                        diff_notes.append("the aligned comparison shows noticeably brighter tones in Image 2")
                    elif bright_d <= -5.0:
                        diff_notes.append("the aligned comparison shows darker tones in Image 2")
                    else:
                        diff_notes.append("the aligned comparison shows localized color shifts")
                else:
                    diff_notes.append("both frames have roughly similar proportions of dark-green and tan/brown tones")

            if comparison_available:
                if has_ground_reference_pair:
                    rel_note = "Spatially aligned via map grid; verify whether seasonal crop growth or lighting explains the color shift."
                else:
                    rel_note = "Aligned in image space via visual landmarks; geographic coordinates remain unverified."
            elif is_adjacent:
                rel_note = "Screen-position comparison only: Image 1 and Image 2 sit side by side, so this compares two neighboring parcels rather than the same ground spot."
            else:
                rel_note = "Cannot be interpreted as ground change because spatial correspondence between the two images was not confirmed."

            if comparison_available:
                possible_interp = (
                    "Differences in green vs brown plot appearance may indicate crop growth differences, harvesting, fallow soil, or lighting variation."
                )
            elif is_adjacent:
                possible_interp = (
                    "Reflects different farming parcels in neighboring tiles rather than temporal change at one spot."
                )
            else:
                possible_interp = (
                    "Reflects visual tone differences between unaligned frames rather than verified change at one spot."
                )

            comparison_regions.append({
                "id": pos_key,
                "position": pos_label,
                "image1_observation": f"Shows {obs1} (about {dg1:.0f}% dark green, {bg1:.0f}% bright green, {tb1:.0f}% tan/brown).",
                "image2_observation": f"Shows {obs2} (about {dg2:.0f}% dark green, {bg2:.0f}% bright green, {tb2:.0f}% tan/brown).",
                "visible_difference": "; ".join(diff_notes).capitalize() + ".",
                "possible_interpretation": possible_interp,
                "interpretable_as_ground_change": bool(comparison_available),
                "reliability_note": rel_note,
                "image1_crop": crop_data_url(pil1, pos_key),
                "image2_crop": crop_data_url(pil2, pos_key),
                "image1_tones": {
                    "dark_green": dg1,
                    "bright_green": bg1,
                    "tan_brown": tb1,
                },
                "image2_tones": {
                    "dark_green": dg2,
                    "bright_green": bg2,
                    "tan_brown": tb2,
                },
            })

        dates_known = (
            isinstance(acquisition_dates, list)
            and len(acquisition_dates) >= 2
            and bool(acquisition_dates[0])
            and bool(acquisition_dates[1])
        )
        adjacency_summary = None
        if is_adjacent:
            rel_desc = {
                "horizontal_left_to_right": "Image 1 sits immediately to the left (west) of Image 2",
                "horizontal_right_to_left": "Image 2 sits immediately to the left of Image 1",
                "vertical_top_to_bottom": "Image 1 sits immediately above Image 2",
                "vertical_bottom_to_top": "Image 2 sits immediately above Image 1",
            }.get(str(tile_adjacency.get("relationship")), "The two tiles share a continuous outer edge")
            corr_val = tile_adjacency.get("correlation")
            mae_val = tile_adjacency.get("mean_abs_diff")
            adjacency_summary = (
                f"{rel_desc} (border correlation r = {corr_val:.3f}, average edge difference {mae_val:.1f}/255)."
                if corr_val is not None and mae_val is not None
                else rel_desc + "."
            )

        bright_delta = pair_radiometry.get("brightness_delta")
        exg_delta = pair_radiometry.get("green_excess_delta")
        if bright_delta is not None:
            if abs(bright_delta) <= 8.0:
                rad_summary = f"Overall brightness is closely matched (Image 2 is {bright_delta:+.1f} intensity levels vs Image 1)."
            elif bright_delta > 8.0:
                rad_summary = f"Image 2 is noticeably brighter overall ({bright_delta:+.1f} intensity levels) than Image 1."
            else:
                rad_summary = f"Image 2 is noticeably darker overall ({bright_delta:+.1f} intensity levels) than Image 1."
            if exg_delta is not None and abs(exg_delta) >= 3.0:
                rad_summary += (
                    " Image 2 has stronger green color balance overall."
                    if exg_delta > 0
                    else " Image 1 has stronger green color balance overall."
                )
        else:
            rad_summary = "Radiometric comparison summary is unavailable for this band configuration."

        if not comparison_available:
            level = "not_comparable"
            label = (
                "Adjacent Non-Overlapping Tiles (Not Same Ground Area)"
                if is_adjacent
                else "Not Comparable (Spatial Alignment Unconfirmed)"
            )
        elif has_ground_reference_pair and weights_loaded:
            level = "model_assisted"
            label = "Georeferenced & Model-Assisted"
        elif has_ground_reference_pair:
            level = "preliminary_georeferenced"
            label = "Preliminary (Georeferenced Grid, No Trained Model)"
        else:
            level = "preliminary_image_space"
            label = "Preliminary (Aligned in Image Space Only)"

        checks = [
            {
                "name": "Spatial Reference & Alignment",
                "status": "passed" if comparison_available else "warning",
                "detail": (
                    "Both images share a verified map grid."
                    if comparison_available and method in ("shared_georeferenced_grid", "geospatial_reprojection")
                    else "Aligned visually via distributed landmarks (no CRS/geotransform)."
                    if comparison_available
                    else adjacency_summary
                    if is_adjacent
                    else str(comparison_alignment.get("reason") or "Images lack CRS/geotransform and did not match across their interiors.")
                ),
            },
            {
                "name": "Radiometric & Lighting Conditions",
                "status": "passed" if pair_radiometry.get("radiometric_comparable", True) else "warning",
                "detail": rad_summary,
            },
            {
                "name": "Land-Cover Classification Evidence",
                "status": "passed" if (weights_loaded and not images_are_rgb) else "preliminary",
                "detail": (
                    "Trained change-detection weights and multi-spectral bands active."
                    if weights_loaded and not images_are_rgb
                    else "Visible RGB channels only and no trained segmentation weights loaded; color patterns cannot confirm exact land-cover classes."
                ),
            },
            {
                "name": "Acquisition Timestamps",
                "status": "passed" if dates_known else "warning",
                "detail": (
                    f"Recorded timestamps: {acquisition_dates[0]} and {acquisition_dates[1]}."
                    if dates_known
                    else "No capture dates are stored in the file headers; time order is unverified."
                ),
            },
        ]

        reliability = {
            "level": level,
            "label": label,
            "spatial_aligned": bool(comparison_available),
            "adjacent_tiles": is_adjacent,
            "adjacency_summary": adjacency_summary,
            "classification_reliable": bool(weights_loaded and not images_are_rgb),
            "ground_scale_available": bool(has_ground_scale_pair and comparison_available),
            "capture_dates_known": dates_known,
            "radiometric_summary": rad_summary,
            "checks": checks,
        }
        return comparison_regions, reliability

    @staticmethod
    def _landmark_boxes_from_summaries(
        summaries: List[Optional[Dict[str, Any]]],
        max_boxes: int = 8,
    ) -> List[Dict[str, Any]]:
        """Turn the largest dark-green and bright-green patches into overlay boxes."""
        boxes: List[Dict[str, Any]] = []
        colors = {"dark_green": "#166534", "bright_green": "#16a34a"}
        labels = {
            "dark_green": "Dark wooded-looking patch",
            "bright_green": "Brighter green plots",
        }
        for image_index, summary in enumerate(summaries[:2], start=1):
            if not isinstance(summary, dict):
                continue
            source = "imageA" if image_index == 1 else "imageB"
            collected = list(summary.get("largest_dark_green_patches") or []) + list(
                summary.get("largest_bright_green_patches") or []
            )
            collected = [p for p in collected if isinstance(p, dict) and p.get("pixel_box")]
            collected.sort(key=lambda item: float(item.get("area_percentage") or 0.0), reverse=True)
            for patch in collected[:4]:
                kind = str(patch.get("kind") or "dark_green")
                position = str(patch.get("position") or "center").replace("-", " ")
                boxes.append({
                    "id": f"lm-{source}-{len(boxes)+1}",
                    "label": f"Image {image_index}: {labels.get(kind, 'Visible patch')} ({position})",
                    "sector": str(patch.get("position") or "center"),
                    "pixel_box": patch.get("pixel_box"),
                    "x": float(patch.get("x", 0.0)),
                    "y": float(patch.get("y", 0.0)),
                    "width": float(patch.get("width", 0.0)),
                    "height": float(patch.get("height", 0.0)),
                    "color": colors.get(kind, "#2563eb"),
                    "confidence": 0,
                    "source": source,
                    "kind": kind,
                })
        return boxes[:max_boxes]

    def execute_query(
        self,
        request: QueryRequest,
        save_artifacts: bool = True,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> EngineOutput:
        """
        Execute an end-to-end analytical query across input GeoTIFF rasters.

        Args:
            request: Validated QueryRequest instance.
            save_artifacts: If True, renders and saves mask, heatmap, overlay images, GeoJSON, and reports.
            output_dir: Base directory for storing outputs (defaults to data/outputs).

        Returns:
            EngineOutput containing natural language summary, GeoJSON features,
            quantitative statistics, diagnostic audit trace, and saved output artifact paths.
        """
        start_time = time.perf_counter()
        preprocessing_applied: List[str] = []
        input_shapes: Dict[str, List[int]] = {}

        # ----------------------------------------------------------------------
        # Step 1: Ingestion
        # ----------------------------------------------------------------------
        primary_raw = self.loader.load(
            request.primary_raster.path,
            bands=request.primary_raster.band_selection,
        )
        input_shapes["primary_raw"] = list(primary_raw.array.shape)
        has_ground_reference = self._has_ground_reference(primary_raw)
        has_ground_scale = self._has_ground_scale(primary_raw)

        secondary_raw: Optional[GeoTIFFData] = None
        if request.secondary_raster is not None:
            secondary_raw = self.loader.load(
                request.secondary_raster.path,
                bands=request.secondary_raster.band_selection,
            )
            input_shapes["secondary_raw"] = list(secondary_raw.array.shape)

        # ----------------------------------------------------------------------
        # Step 2: Radiometric Calibration & Sensor Modality Analysis
        # ----------------------------------------------------------------------
        primary_mod = request.primary_raster.modality.value if request.primary_raster.modality else None
        primary_calibrated = self.preprocessor.preprocess(primary_raw, modality=primary_mod)
        preprocessing_applied.append(f"primary_{primary_calibrated.metadata.get('processing', 'calibrated')}")

        # Module 3: Valid Data Mask & Image Quality Assessment
        valid_data_mask = create_valid_data_mask(
            primary_calibrated.array,
            nodata_val=primary_raw.nodata,
        )
        total_px = valid_data_mask.size
        valid_px = int(np.sum(valid_data_mask))
        valid_pct = (valid_px / max(1, total_px)) * 100.0
        has_empty_borders = valid_pct < 99.5
        if valid_pct >= 99.9:
            easy_quality = "100% clean image data with no empty black borders."
        elif valid_pct >= 90.0:
            easy_quality = f"{valid_pct:.1f}% usable picture (empty outer borders safely ignored)."
        else:
            easy_quality = f"Partial picture coverage ({valid_pct:.1f}% usable data, rest is missing or empty border)."

        valid_stats = {
            "valid_percentage": round(valid_pct, 2),
            "valid_pixels": valid_px,
            "total_pixels": total_px,
            "has_empty_borders": has_empty_borders,
            "easy_quality_summary": easy_quality,
        }

        # Module 2: Sensor Modality & Camera Type Classification
        band_aliases = self._band_aliases_for_raster(primary_raw)

        sensor_info = detect_sensor_modality(
            channels=primary_raw.count,
            band_aliases=band_aliases,
            dtype=str(primary_raw.array.dtype),
            filename=str(primary_raw.file_path or request.primary_raster.path or ""),
        )

        # ----------------------------------------------------------------------
        # Step 3: Intent Routing
        # ----------------------------------------------------------------------
        routing = self.router.route(request)
        change_comparison_limitation: Optional[str] = None
        comparison_alignment: Dict[str, Any] = {"status": "not_requested"}
        comparison_valid_mask: Optional[np.ndarray] = None
        secondary_analysis_raw = secondary_raw
        secondary_calibrated: Optional[GeoTIFFData] = None

        if routing.task_type == TaskType.CHANGE_DETECTION:
            if secondary_raw is None:
                change_comparison_limitation = (
                    "A change comparison needs two images. Only one image was supplied, so no change "
                    "estimate was produced. Add a second image from another date covering the same area."
                )
                comparison_alignment = {
                    "status": "unavailable",
                    "method": "not_attempted",
                    "reason": change_comparison_limitation,
                }
            elif self._are_rasters_change_comparable(primary_raw, secondary_raw):
                comparison_valid_mask = (
                    self._raster_valid_mask(primary_raw)
                    & self._raster_valid_mask(secondary_raw)
                )
                valid_fraction = float(np.mean(comparison_valid_mask))
                comparison_alignment = {
                    "status": "aligned",
                    "method": "shared_georeferenced_grid",
                    "overlap_fraction": round(valid_fraction, 4),
                    "reason": "Both images have matching map references, grids, and band order.",
                }
                if valid_fraction < 0.5:
                    comparison_valid_mask = None
                    change_comparison_limitation = (
                        "Less than half of the two georeferenced images contains shared valid pixels, "
                        "so a reliable comparison cannot be produced."
                    )
                    comparison_alignment.update(
                        status="unavailable",
                        reason=change_comparison_limitation,
                    )
            elif (
                self._has_ground_reference(primary_raw)
                and self._has_ground_reference(secondary_raw)
            ):
                secondary_analysis_raw, comparison_valid_mask, comparison_alignment = (
                    self._reproject_raster_to_grid(primary_raw, secondary_raw)
                )
                if secondary_analysis_raw is None or comparison_valid_mask is None:
                    change_comparison_limitation = (
                        "The images contain map references but could not be placed on a common grid. "
                        + str(comparison_alignment.get("reason", "Their overlap could not be established."))
                    )
            elif (
                not self._has_ground_reference(primary_raw)
                and not self._has_ground_reference(secondary_raw)
            ):
                secondary_analysis_raw, comparison_valid_mask, comparison_alignment = (
                    self._register_unreferenced_rgb_pair(primary_raw, secondary_raw)
                )
                if secondary_analysis_raw is None or comparison_valid_mask is None:
                    tile_adjacency = self._check_tile_adjacency(primary_raw, secondary_raw)
                    comparison_alignment["tile_adjacency"] = tile_adjacency
                    if tile_adjacency.get("adjacent"):
                        rel_text = {
                            "horizontal_left_to_right": "Image 1 (left) and Image 2 (right) share a continuous border",
                            "horizontal_right_to_left": "Image 2 (left) and Image 1 (right) share a continuous border",
                            "vertical_top_to_bottom": "Image 1 (top) and Image 2 (bottom) share a continuous border",
                            "vertical_bottom_to_top": "Image 2 (top) and Image 1 (bottom) share a continuous border",
                        }.get(str(tile_adjacency.get("relationship")), "the two tiles share a continuous outer edge")
                        change_comparison_limitation = (
                            f"The TIFFs lack a CRS and geotransform, and edge matching indicates that {rel_text} "
                            f"(border correlation r = {tile_adjacency.get('correlation', 0):.2f}). "
                            "Because they are adjacent neighboring tiles rather than overlapping views of the same location, "
                            "no pixel-by-pixel change analysis was run."
                        )
                    else:
                        change_comparison_limitation = (
                            "The TIFFs do not contain a CRS or geotransform, and visual feature matching "
                            "could not establish a reliable shared image area. No pixel-by-pixel change "
                            "analysis was run. "
                            + str(comparison_alignment.get("reason", "The images could not be aligned."))
                        )
            else:
                change_comparison_limitation = (
                    "Only one image has a map reference. The pair cannot be reliably aligned using "
                    "geographic metadata, so no pixel-by-pixel change analysis was run."
                )
                comparison_alignment = {
                    "status": "unavailable",
                    "method": "not_attempted",
                    "reason": change_comparison_limitation,
                }

        if secondary_analysis_raw is not None:
            sec_mod = request.secondary_raster.modality.value if request.secondary_raster.modality else None
            secondary_calibrated = self.preprocessor.preprocess(
                secondary_analysis_raw,
                modality=sec_mod,
            )
            preprocessing_applied.append(
                f"secondary_{secondary_calibrated.metadata.get('processing', 'calibrated')}"
            )

        # ----------------------------------------------------------------------
        # Step 4: Neural Specialist Inference
        # ----------------------------------------------------------------------
        prob_map: np.ndarray
        binary_mask: np.ndarray
        spec_meta: Dict[str, Any]

        target_entity = self._extract_target_entity(request.query_text, primary_calibrated)

        if routing.task_type == TaskType.CHANGE_DETECTION and change_comparison_limitation:
            prob_map = np.zeros(primary_calibrated.array.shape[1:], dtype=np.float32)
            binary_mask = np.zeros(primary_calibrated.array.shape[1:], dtype=bool)
            spec_meta = {
                "target_class": "land_cover_change",
                "specialist": routing.target_specialist,
                "weights_loaded": False,
                "changed_pixel_count": 0,
                "total_pixels": 0,
                "change_percentage": 0.0,
                "analysis_method": "comparison_not_run",
            }
        else:
            specialist = self.get_specialist(routing.target_specialist)

        if routing.task_type == TaskType.SINGLE_IMAGE_OPTICAL or routing.task_type == TaskType.SINGLE_IMAGE_SAR:
            prob_map, binary_mask, spec_meta = specialist.infer(
                geotiff=primary_calibrated,
                target_class_name=target_entity,
                confidence_threshold=request.confidence_threshold,
            )
        elif routing.task_type == TaskType.CHANGE_DETECTION:
            if not change_comparison_limitation:
                if secondary_calibrated is None:
                    raise RuntimeError("Change detection cannot run without a second raster.")

                prob_map, binary_mask, spec_meta = specialist.infer(
                    pre_geotiff=primary_calibrated,
                    post_geotiff=secondary_calibrated,
                    confidence_threshold=request.confidence_threshold,
                    valid_mask=comparison_valid_mask,
                )

                # Check if this is a Categorical CDVQA query
                cdvqa_result = self._evaluate_cdvqa_query(
                    query_text=request.query_text,
                    pre_geotiff=primary_calibrated,
                    post_geotiff=secondary_calibrated,
                    change_mask=binary_mask,
                )
                if cdvqa_result:
                    spec_meta.update(cdvqa_result)

        elif routing.task_type == TaskType.CROSS_MODAL_FUSION:
            opt_raster = primary_calibrated
            sar_raster = secondary_calibrated
            if primary_calibrated.count <= 2 and secondary_calibrated is not None and secondary_calibrated.count > 2:
                opt_raster = secondary_calibrated
                sar_raster = primary_calibrated
            prob_map, binary_mask, spec_meta = specialist.infer(
                optical_geotiff=opt_raster,
                sar_geotiff=sar_raster,
                target_class_name=target_entity,
                confidence_threshold=request.confidence_threshold,
            )
        else:
            raise ValueError(f"Unsupported task type: {routing.task_type}")

        if change_comparison_limitation:
            spec_meta["change_comparison_requested"] = True
            spec_meta["comparison_available"] = False
            spec_meta["comparison_limitation"] = change_comparison_limitation
            spec_meta["changed_pixel_count"] = 0
            spec_meta["total_pixels"] = 0
            spec_meta["change_percentage"] = 0.0
        elif routing.task_type == TaskType.CHANGE_DETECTION:
            spec_meta["change_comparison_requested"] = True
            spec_meta["comparison_available"] = True
        spec_meta["georeferencing_available"] = has_ground_reference
        if routing.task_type == TaskType.CHANGE_DETECTION:
            spec_meta["comparison_alignment"] = comparison_alignment
            spec_meta["comparison_ground_scale_available"] = bool(
                spec_meta.get("comparison_available") is True
                and self._has_ground_scale(primary_raw)
                and secondary_raw is not None
                and self._has_ground_scale(secondary_raw)
            )
            spec_meta["comparison_location_verified"] = bool(
                self._has_ground_reference(primary_raw)
                and secondary_raw is not None
                and self._has_ground_reference(secondary_raw)
            )
            if sensor_info == "STANDARD_RGB":
                spec_meta["image_appearance_summaries"] = [
                    self._summarize_rgb_scene(primary_raw),
                    self._summarize_rgb_scene(secondary_raw) if secondary_raw is not None else None,
                ]
            spec_meta["image_pair_metadata"] = [
                {
                    "width": raster.width,
                    "height": raster.height,
                    "band_count": raster.count,
                    "has_georeferencing": self._has_ground_reference(raster),
                    "acquisition_datetime": raster.metadata.get("acquisition_datetime"),
                }
                for raster in (primary_raw, secondary_raw)
                if raster is not None
            ]
            spec_meta["images_are_rgb"] = sensor_info == "STANDARD_RGB"
        if routing.task_type == TaskType.CHANGE_DETECTION and secondary_raw is not None:
            ts1 = (request.primary_raster.timestamp or "").strip() or primary_raw.metadata.get("acquisition_datetime")
            ts2 = (
                (request.secondary_raster.timestamp or "").strip() if request.secondary_raster else ""
            ) or secondary_raw.metadata.get("acquisition_datetime")
            spec_meta["acquisition_dates"] = [ts1, ts2]
            tile_adjacency = comparison_alignment.get("tile_adjacency")
            if not isinstance(tile_adjacency, dict):
                tile_adjacency = (
                    self._check_tile_adjacency(primary_raw, secondary_raw)
                    if spec_meta.get("comparison_available") is not True
                    else {"adjacent": False}
                )
            spec_meta["tile_adjacency"] = tile_adjacency

            pair_radiometry = self._analyze_pair_radiometry_and_structure(
                primary_raw,
                secondary_analysis_raw if secondary_analysis_raw is not None else secondary_raw,
                comparison_valid_mask,
            )
            spec_meta["pair_radiometry_structure"] = pair_radiometry

            if (
                sensor_info == "STANDARD_RGB"
                and spec_meta.get("comparison_available") is True
                and secondary_analysis_raw is not None
            ):
                rgb_change_summary = self._summarize_rgb_changes(
                    primary_raw,
                    secondary_analysis_raw,
                    binary_mask,
                )
                if rgb_change_summary is not None:
                    spec_meta["rgb_change_summary"] = rgb_change_summary

            if sensor_info == "STANDARD_RGB":
                comparison_regions, reliability_assessment = self._build_comparison_regions_and_reliability(
                    comparison_available=bool(spec_meta.get("comparison_available") is True),
                    comparison_alignment=comparison_alignment,
                    tile_adjacency=tile_adjacency,
                    pair_radiometry=pair_radiometry,
                    summaries=spec_meta.get("image_appearance_summaries", []),
                    rgb_change_summary=spec_meta.get("rgb_change_summary"),
                    has_ground_reference_pair=bool(spec_meta.get("comparison_location_verified")),
                    has_ground_scale_pair=bool(spec_meta.get("comparison_ground_scale_available")),
                    weights_loaded=bool(spec_meta.get("weights_loaded")),
                    images_are_rgb=True,
                    acquisition_dates=spec_meta["acquisition_dates"],
                    changed_pixel_count=int(spec_meta.get("changed_pixel_count", 0) or 0),
                    total_pixels=int(spec_meta.get("total_pixels", 0) or 0),
                    primary_raster=primary_raw,
                    secondary_raster=secondary_analysis_raw if (spec_meta.get("comparison_available") and secondary_analysis_raw is not None) else secondary_raw,
                )
                spec_meta["comparison_regions"] = comparison_regions
                spec_meta["reliability_assessment"] = reliability_assessment

                # Build structured Change Insights cards only for categories with supporting evidence
                summaries = spec_meta.get("image_appearance_summaries", [])
                t1 = (summaries[0] or {}).get("totals", {}) if len(summaries) > 0 and isinstance(summaries[0], dict) else {}
                t2 = (summaries[1] or {}).get("totals", {}) if len(summaries) > 1 and isinstance(summaries[1], dict) else {}
                bg1 = float(t1.get("bright_green_percentage", 0.0) or 0.0)
                bg2 = float(t2.get("bright_green_percentage", 0.0) or 0.0)
                dg1 = float(t1.get("dark_green_percentage", 0.0) or 0.0)
                dg2 = float(t2.get("dark_green_percentage", 0.0) or 0.0)
                tb1 = float(t1.get("tan_brown_percentage", 0.0) or 0.0)
                tb2 = float(t2.get("tan_brown_percentage", 0.0) or 0.0)
                insights: List[Dict[str, str]] = []
                if max(bg1, bg2) >= 5.0:
                    insights.append({
                        "category": "vegetation",
                        "title": "Vegetation Patterns",
                        "status": f"~{bg1:.0f}% → ~{bg2:.0f}% bright green",
                        "summary": (
                            f"Image 2 displays noticeably more bright-green cultivated-looking patches (~{bg2:.0f}% vs ~{bg1:.0f}% in Image 1)."
                            if bg2 - bg1 >= 4.0
                            else f"Image 1 displays more bright-green patches (~{bg1:.0f}% vs ~{bg2:.0f}% in Image 2)."
                            if bg1 - bg2 >= 4.0
                            else f"Bright-green vegetation-like tones cover ~{bg1:.0f}% in Image 1 and ~{bg2:.0f}% in Image 2."
                        ),
                    })
                if max(tb1, tb2, bg1, bg2) >= 12.0:
                    insights.append({
                        "category": "agriculture",
                        "title": "Agricultural Fields",
                        "status": "Rectangular field grid",
                        "summary": "Both scenes show rectangular plot divisions and straight rural boundaries alternating between green, tan, and brown tones.",
                    })
                if max(dg1, dg2) >= 8.0:
                    insights.append({
                        "category": "wooded",
                        "title": "Dark Wooded Regions",
                        "status": f"~{dg1:.0f}% vs ~{dg2:.0f}% dark green",
                        "summary": "Prominent dark-green tree-like patches appear across both scenes; RGB darkness alone cannot distinguish dense canopy from shadows.",
                    })
                if max(tb1, tb2) >= 12.0:
                    insights.append({
                        "category": "soil",
                        "title": "Exposed & Tan/Brown Plots",
                        "status": f"~{tb1:.0f}% vs ~{tb2:.0f}% tan/brown",
                        "summary": "Tan and brown fallow or dry-looking fields occupy a large share of both frames.",
                    })
                spec_meta["change_insights"] = insights

                # Multimodal VLM inspection passing actual images, mosaic/heatmap, and central crops
                spec_meta["vlm_visual_understanding"] = self._run_multimodal_change_vlm(
                    primary_raw=primary_raw,
                    secondary_raw=secondary_raw,
                    secondary_aligned=secondary_analysis_raw,
                    prob_map=prob_map if spec_meta.get("comparison_available") else None,
                    comparison_available=bool(spec_meta.get("comparison_available") is True),
                    tile_adjacency=tile_adjacency,
                    pair_radiometry=pair_radiometry,
                    comparison_regions=comparison_regions,
                    acquisition_dates=spec_meta["acquisition_dates"],
                )

        # ----------------------------------------------------------------------
        # Step 5: Deterministic Physics Verification
        # ----------------------------------------------------------------------
        physics_results: List[PhysicsVerificationResult] = []
        overall_verdict = "UNVERIFIED"

        if request.enable_physics_verification and np.sum(binary_mask) > 0:
            physics_results = self._run_physics_checks(
                routing=routing,
                binary_mask=binary_mask,
                primary=primary_calibrated,
                secondary=secondary_calibrated,
                target_class=spec_meta.get("target_class"),
            )

            if physics_results:
                failed_checks = [res for res in physics_results if not res.passed]
                if not failed_checks:
                    overall_verdict = "VERIFIED"
                else:
                    overall_verdict = "PARTIAL" if len(failed_checks) < len(physics_results) else "REJECTED"

        # ----------------------------------------------------------------------
        # Step 6: Real-World Ground Metrics & GeoJSON Vectorization
        # ----------------------------------------------------------------------
        # Module 1: Real-World Ground Metrics Calculation
        if has_ground_scale:
            ground_metrics = calculate_ground_metrics(
                pixel_count=int(np.sum(binary_mask)),
                transform=primary_calibrated.transform,
            )
            ground_metrics["georeferencing_available"] = True
        else:
            ground_metrics = {
                "pixel_count": int(np.sum(binary_mask)),
                "georeferencing_available": has_ground_reference,
            }

        # Module 4: GeoJSON Vector Boundary Extraction
        can_write_geojson = has_ground_reference and not (
            routing.task_type == TaskType.CHANGE_DETECTION
            and spec_meta.get("comparison_available") is not True
        )
        if can_write_geojson:
            geojson_fc, area_hectares = self._vectorize_mask(binary_mask, primary_calibrated)
        else:
            geojson_fc = {"type": "FeatureCollection", "features": []}
            area_hectares = 0.0
        if not has_ground_scale:
            area_hectares = 0.0
        elif ground_metrics.get("area_hectares", 0.0) > 0:
            area_hectares = float(ground_metrics["area_hectares"])

        # ----------------------------------------------------------------------
        # Step 7: Natural Language & Quantitative Synthesis
        # ----------------------------------------------------------------------
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        target_lbl = spec_meta.get("target_class") or target_entity or "detection"
        weights_loaded = spec_meta.get("weights_loaded", False)
        boxes = []
        if np.sum(binary_mask) > 0:
            mean_prob = float(np.mean(prob_map[binary_mask]))
            boxes = ArtifactVisualizer.extract_bounding_boxes(
                binary_mask=binary_mask,
                label_text=target_lbl,
                confidence=mean_prob if weights_loaded else 0.0,
                prob_map=prob_map,
                max_boxes=6,
                show_confidence=weights_loaded,
                pixel_area_hectares=(
                    ground_metrics["pixel_area_sqm"] / 10000.0
                    if has_ground_scale and "pixel_area_sqm" in ground_metrics
                    else 0.0
                ),
            )
            if not weights_loaded:
                for box in boxes:
                    box.pop("confidence", None)
        elif routing.task_type == TaskType.CHANGE_DETECTION:
            boxes = self._landmark_boxes_from_summaries(
                spec_meta.get("image_appearance_summaries") or []
            )

        # Module 5: Physical Science Verification Gatekeeper
        tensor_dict: Dict[str, np.ndarray] = {}
        if primary_calibrated.count >= 8:
            tensor_dict["GREEN"] = primary_calibrated.get_band(3)
            tensor_dict["RED"] = primary_calibrated.get_band(4)
            tensor_dict["NIR"] = primary_calibrated.get_band(8)
            if primary_calibrated.count >= 11:
                tensor_dict["SWIR1"] = primary_calibrated.get_band(11)
        elif primary_calibrated.count >= 4:
            tensor_dict["GREEN"] = primary_calibrated.get_band(2)
            tensor_dict["RED"] = primary_calibrated.get_band(3)
            tensor_dict["NIR"] = primary_calibrated.get_band(4)
        elif primary_calibrated.count >= 3:
            tensor_dict["RED"] = primary_calibrated.get_band(1)
            tensor_dict["GREEN"] = primary_calibrated.get_band(2)
            tensor_dict["BLUE"] = primary_calibrated.get_band(3)
        if primary_calibrated.count <= 2:
            tensor_dict["VV"] = primary_calibrated.get_band(1)
            if primary_calibrated.count == 2:
                tensor_dict["VH"] = primary_calibrated.get_band(2)

        if secondary_calibrated is not None:
            if secondary_calibrated.count <= 2 and "VV" not in tensor_dict:
                tensor_dict["VV"] = secondary_calibrated.get_band(1)
            elif secondary_calibrated.count >= 8 and "GREEN" not in tensor_dict:
                tensor_dict["GREEN"] = secondary_calibrated.get_band(3)
                tensor_dict["RED"] = secondary_calibrated.get_band(4)
                tensor_dict["NIR"] = secondary_calibrated.get_band(8)

        eval_bbox = [0, 0, max(0, primary_calibrated.width - 1), max(0, primary_calibrated.height - 1)]
        if boxes:
            eval_bbox = boxes[0]["pixel_box"]

        # 3. Physics Rejection Gatekeeper
        physics_gatekeeper = verify_detection_physics(
            tensor_dict=tensor_dict,
            bbox=eval_bbox,
            target=target_lbl,
        )
        verification_available = physics_gatekeeper.get("verification_available", True) is not False
        has_candidate = bool(boxes or np.sum(binary_mask) > 0)
        is_verified = (
            bool(physics_gatekeeper.get("is_verified"))
            if has_candidate and verification_available
            else not has_candidate
        )
        if boxes and verification_available and not is_verified:
            overall_verdict = "REJECTED"

        comparison_total_pixels = (
            int(spec_meta.get("total_pixels", 0) or 0)
            if routing.task_type == TaskType.CHANGE_DETECTION
            else int(binary_mask.size)
        )
        statistics = {
            "detected_pixel_count": int(np.sum(binary_mask)),
            "total_pixels": comparison_total_pixels,
            "area_hectares": float(round(area_hectares, 3)),
            "ground_metrics": ground_metrics,
            "sensor_info": sensor_info,
            "valid_data_stats": valid_stats,
            "physics_gatekeeper": physics_gatekeeper,
            "mean_probability": float(round(float(np.mean(prob_map[binary_mask])) if np.sum(binary_mask) > 0 else 0.0, 3)),
            "coverage_percentage": float(
                round(
                    (np.sum(binary_mask) / comparison_total_pixels) * 100.0,
                    2,
                )
            ) if comparison_total_pixels else 0.0,
            "bounding_boxes": boxes,
            "specialist_metadata": spec_meta,
            "is_physics_verified": is_verified,
            "physics_verification_available": verification_available,
        }

        specialist_model_id = (
            spec_meta.get("model_identifier")
            or spec_meta.get("specialist")
            or routing.target_specialist
        )
        controller_decoder = getattr(self.router, "decoder", None)
        audit_trace = AuditTrace(
            task_type=routing.task_type,
            controller_model=self.router.controller_model,
            specialist_model=specialist_model_id,
            input_shapes=input_shapes,
            preprocessing_applied=preprocessing_applied,
            physics_checks=physics_results,
            execution_time_ms=float(round(elapsed_ms, 2)),
            verdict=overall_verdict,
        )

        # 1. VLM Image Normalizer (Safety Mechanism 1)
        # Converts 16-bit raster data to 8-bit PIL Image for Mistral Vision / Qwen-VL processor
        raw_dtype_str = str(primary_raw.metadata.get("dtype", primary_raw.array.dtype))
        if (
            primary_raw.count == 3
            and raw_dtype_str.lower() in {"uint16", "uint32", "int32", "float32", "float64"}
            and float(np.nanmax(primary_raw.array)) > 10000.0
        ):
            vlm_pil_image = Image.fromarray(ArtifactVisualizer.extract_rgb_background(primary_raw), mode="RGB")
        else:
            vlm_pil_image = self._prepare_vlm_image(
                raster_tensor=primary_raw.array,
                band_aliases=band_aliases,
                source_dtype=raw_dtype_str,
            )

        base_vlm_answer = self._synthesize_summary(
            request=request,
            routing=routing,
            statistics=statistics,
            audit=audit_trace,
        )
        visual_images = [vlm_pil_image]
        if routing.task_type == TaskType.CROSS_MODAL_FUSION and secondary_raw is not None:
            sec_aliases = self._band_aliases_for_raster(secondary_raw)
            sec_dtype = str(secondary_raw.metadata.get("dtype", secondary_raw.array.dtype))
            visual_images.append(
                self._prepare_vlm_image(
                    raster_tensor=secondary_raw.array,
                    band_aliases=sec_aliases,
                    source_dtype=sec_dtype,
                )
            )
        report_prompt = self._build_multimodal_scene_prompt(
            task_type=routing.task_type,
            sensor_info=sensor_info,
        )
        visual_heading = "What the image visually looks like"

        provider_mode = os.environ.get("SATQUERY_REPORT_PROVIDER", "auto").strip().lower()

        # Vision describes the supplied image(s); measured comparison results stay deterministic.
        visual_caption = ""
        if (
            provider_mode != "mistral"
            and routing.task_type != TaskType.CHANGE_DETECTION
            and not spec_meta.get("rgb_change_summary")
        ):
            visual_caption = self.query_vlm(
                image=visual_images,
                query=report_prompt,
                band_aliases=band_aliases,
                fallback_text="",
            )
        if visual_caption.strip() == "TARGET_NOT_FOUND":
            visual_caption = ""

        # Physics checks can reject candidate detections, but cannot change measured report values.
        if boxes:
            if verification_available and not is_verified:
                summary_text = base_vlm_answer
                verified_geojson = {"type": "FeatureCollection", "features": []}
                if has_ground_reference:
                    verified_geojson["crs"] = geojson_fc.get(
                        "crs",
                        {"type": "name", "properties": {"name": str(primary_calibrated.crs)}},
                    )
            else:
                summary_text = base_vlm_answer
                verified_geojson = geojson_fc
        else:
            summary_text = base_vlm_answer
            verified_geojson = geojson_fc

        if visual_caption:
            summary_text = self._insert_visual_description(
                summary_text,
                visual_caption,
                heading=visual_heading,
            )

        mistral_complete_used = False
        if self._should_use_mistral_report():
            try:
                if (
                    provider_mode == "mistral"
                    and routing.task_type != TaskType.CHANGE_DETECTION
                    and not spec_meta.get("rgb_change_summary")
                ):
                    mistral_visual = self._query_mistral_vision(
                        images=visual_images,
                        system_context=(
                            "You are a helpful Earth observation analyst explaining what is visibly present in satellite imagery "
                            "to an ordinary person in simple, everyday English."
                        ),
                        prompt=report_prompt,
                    )
                    if mistral_visual:
                        summary_text = self._insert_visual_description(
                            summary_text,
                            mistral_visual,
                            heading=visual_heading,
                        )
                        visual_caption = mistral_visual
                if provider_mode == "mistral":
                    summary_text = self._query_mistral_complete_report(
                        query=request.query_text,
                        report=summary_text,
                        task_type=routing.task_type,
                    )
                    mistral_complete_used = True
                    statistics["mistral_status"] = {
                        "provider": "mistral",
                        "model": self.MISTRAL_VISION_MODEL if visual_caption else self.MISTRAL_MODEL,
                        "active": True,
                    }
                    if controller_decoder is not None:
                        controller_decoder.last_report_model = (
                            f"Mistral: {self.MISTRAL_VISION_MODEL} + {self.MISTRAL_MODEL}"
                            if visual_caption
                            else f"Mistral: {self.MISTRAL_MODEL}"
                        )
                elif routing.task_type != TaskType.CHANGE_DETECTION:
                    plain_language_explanation = self._query_mistral_report(
                        query=request.query_text,
                        report=summary_text,
                    )
                    summary_text = self._insert_plain_language_explanation(
                        summary_text,
                        plain_language_explanation,
                    )
                    statistics["mistral_status"] = {
                        "provider": "mistral",
                        "model": self.MISTRAL_MODEL,
                        "active": True,
                    }
                    if controller_decoder is not None:
                        controller_decoder.last_report_model = f"Mistral: {self.MISTRAL_MODEL}"
            except (
                urllib.error.HTTPError,
                urllib.error.URLError,
                TimeoutError,
                OSError,
                json.JSONDecodeError,
                KeyError,
                IndexError,
                TypeError,
                ValueError,
            ) as exc:
                logger.warning(
                    "Mistral report generation unavailable (%s); activating Qwen-VL / local fallback.",
                    type(exc).__name__,
                )
                fallback_vlm = os.environ.get("SATQUERY_FALLBACK_VLM_PROVIDER", "qwen").strip().lower()
                if (
                    not visual_caption
                    and routing.task_type != TaskType.CHANGE_DETECTION
                    and not spec_meta.get("rgb_change_summary")
                    and fallback_vlm in {"qwen", "ollama", "auto"}
                ):
                    visual_caption = self.query_vlm(
                        image=visual_images,
                        query=report_prompt,
                        band_aliases=band_aliases,
                        fallback_text="",
                    )
                    if visual_caption.strip() == "TARGET_NOT_FOUND":
                        visual_caption = ""
                    if visual_caption:
                        summary_text = self._insert_visual_description(
                            summary_text,
                            visual_caption,
                            heading=visual_heading,
                        )
                vlm_meta = spec_meta.get("vlm_visual_understanding")
                if not isinstance(vlm_meta, dict):
                    vlm_meta = {}
                fallback_model = vlm_meta.get("model") or (
                    getattr(controller_decoder, "last_report_model", None) if visual_caption else None
                )
                statistics["mistral_status"] = {
                    "provider": "mistral",
                    "model": self.MISTRAL_MODEL,
                    "active": False,
                    "fallback_provider": vlm_meta.get("provider") or ("qwen-vl" if visual_caption else "satquery"),
                    "fallback_model": fallback_model,
                }

        vlm_meta = spec_meta.get("vlm_visual_understanding")
        vlm_used = isinstance(vlm_meta, dict) and bool(vlm_meta.get("used"))
        if summary_text == base_vlm_answer and not mistral_complete_used:
            if vlm_used:
                audit_trace.controller_model = (
                    f"{vlm_meta.get('model')} (Qwen-VL multimodal inspection; grounded in SatQuery measurements)"
                )
            else:
                audit_trace.controller_model = "SatQuery evidence-based report"
        else:
            report_model = getattr(
                controller_decoder,
                "last_report_model",
                self.router.controller_model,
            )
            if str(report_model).startswith("Mistral:") and mistral_complete_used:
                audit_trace.controller_model = (
                    f"{report_model} (complete report; grounded in SatQuery measurements)"
                )
            elif str(report_model).startswith("Mistral:"):
                audit_trace.controller_model = (
                    f"{report_model} (plain-language explanation; report measurements from SatQuery)"
                )
            else:
                audit_trace.controller_model = (
                    f"{report_model} (visual caption; report measurements from SatQuery)"
                )

        # ----------------------------------------------------------------------
        # Step 8: Visual Artifact & Analytical Report Persistence
        # ----------------------------------------------------------------------
        artifacts: Optional[OutputArtifacts] = None

        if save_artifacts:
            base_out = Path(output_dir or "data/outputs").resolve()
            masks_dir = base_out / "masks"
            heatmaps_dir = base_out / "heatmaps"
            overlays_dir = base_out / "overlays"
            geojson_dir = base_out / "geojson"
            reports_dir = base_out / "reports"

            for d in [masks_dir, heatmaps_dir, overlays_dir, geojson_dir, reports_dir]:
                d.mkdir(parents=True, exist_ok=True)

            timestamp_str = int(time.time())
            file_prefix = f"pred_{audit_trace.trace_id[:8]}_{timestamp_str}"
            target_class_str = spec_meta.get("target_class", "target")

            mask_path = None
            heatmap_path = None
            overlay_path = None
            mosaic_path = None
            if not (
                routing.task_type == TaskType.CHANGE_DETECTION
                and spec_meta.get("comparison_available") is False
            ):
                mask_path = ArtifactVisualizer.save_mask(
                    binary_mask=binary_mask,
                    output_path=masks_dir / f"{file_prefix}_mask.png",
                )
                heatmap_path = ArtifactVisualizer.save_heatmap(
                    prob_map=prob_map,
                    output_path=heatmaps_dir / f"{file_prefix}_heatmap.png",
                    title=(
                        f"Model Probability: {target_class_str.title()} ({statistics['mean_probability']*100:.1f}%)"
                        if weights_loaded
                        else f"Preliminary Band-Rule Estimate: {target_class_str.title()}"
                    ),
                    colorbar_label=(
                        "Model score"
                        if weights_loaded
                        else "Band-rule estimate (not model confidence)"
                    ),
                )
                overlay_path = ArtifactVisualizer.save_overlay(
                    primary_geotiff=primary_raw,
                    binary_mask=binary_mask,
                    prob_map=prob_map,
                    output_path=overlays_dir / f"{file_prefix}_overlay.png",
                    label_text=target_class_str,
                    confidence=statistics["mean_probability"] if weights_loaded else None,
                    area_ha=statistics["area_hectares"],
                    coverage_pct=statistics["coverage_percentage"],
                )
            elif (
                routing.task_type == TaskType.CHANGE_DETECTION
                and secondary_raw is not None
                and isinstance(spec_meta.get("tile_adjacency"), dict)
                and spec_meta["tile_adjacency"].get("adjacent") is True
            ):
                adj = spec_meta["tile_adjacency"]
                mosaic_path = ArtifactVisualizer.save_adjacent_mosaic(
                    primary_geotiff=primary_raw,
                    secondary_geotiff=secondary_raw,
                    output_path=overlays_dir / f"{file_prefix}_mosaic.png",
                    relationship=str(adj.get("relationship") or "horizontal_left_to_right"),
                    correlation=adj.get("correlation"),
                )

            # 4. Save Vector RFC 7946 GeoJSON
            geojson_path = geojson_dir / f"{file_prefix}_vectors.geojson"
            with open(geojson_path, "w", encoding="utf-8") as f:
                json.dump(verified_geojson, f, indent=2)

            # 5. Build Comprehensive Report Data
            report_data = {
                "metadata": {
                    "report_id": f"SATQUERY-{audit_trace.trace_id[:8].upper()}",
                    "timestamp": audit_trace.timestamp,
                    "crs": str(primary_calibrated.crs) if has_ground_reference else None,
                    "bounds": list(primary_calibrated.bounds) if has_ground_reference else None,
                },
                "query_text": request.query_text,
                "task_type": routing.task_type.value,
                "summary_text": summary_text,
                "statistics": statistics,
                "audit_trace": audit_trace.model_dump(),
                "artifacts": {
                    "input_image_path": str(Path(request.primary_raster.path).resolve()),
                    "secondary_image_path": str(Path(request.secondary_raster.path).resolve()) if request.secondary_raster else None,
                    "mask_image_path": str(mask_path) if mask_path else None,
                    "heatmap_image_path": str(heatmap_path) if heatmap_path else None,
                    "overlay_image_path": str(overlay_path) if overlay_path else None,
                    "mosaic_image_path": str(mosaic_path) if mosaic_path else None,
                    "geojson_path": str(geojson_path),
                },
            }

            # 6. Save JSON & Markdown Reports
            rep_json_path = ReportGenerator.save_json_report(
                report_data=report_data,
                output_path=reports_dir / f"{file_prefix}_report.json",
            )
            rep_md_path = ReportGenerator.save_markdown_report(
                report_data=report_data,
                output_path=reports_dir / f"{file_prefix}_report.md",
            )

            artifacts = OutputArtifacts(
                input_image_path=report_data["artifacts"]["input_image_path"],
                secondary_image_path=report_data["artifacts"]["secondary_image_path"],
                mask_image_path=str(mask_path) if mask_path else None,
                heatmap_image_path=str(heatmap_path) if heatmap_path else None,
                overlay_image_path=str(overlay_path) if overlay_path else None,
                mosaic_image_path=str(mosaic_path) if mosaic_path else None,
                geojson_path=str(geojson_path),
                report_json_path=str(rep_json_path),
                report_markdown_path=str(rep_md_path),
            )

        return EngineOutput(
            query_text=request.query_text,
            task_type=routing.task_type,
            summary_text=summary_text,
            geojson=verified_geojson,
            statistics=statistics,
            audit_trace=audit_trace,
            artifacts=artifacts,
        )


    def _run_physics_checks(
        self,
        routing: RoutingDecision,
        binary_mask: np.ndarray,
        primary: GeoTIFFData,
        secondary: Optional[GeoTIFFData],
        target_class: Optional[str] = None,
    ) -> List[PhysicsVerificationResult]:
        """Execute physical sanity checks matched to the routed task intent and target class."""
        results: List[PhysicsVerificationResult] = []

        # Target raster for optical checks (for change detection, check post-event state in secondary)
        opt_target = secondary if (routing.task_type == TaskType.CHANGE_DETECTION and secondary is not None and secondary.count >= 8) else primary

        t_class = (target_class or "").lower()

        # Check for Optical Water (NDWI)
        if ("ndwi" in routing.required_physics_indices or "water" in t_class) and opt_target.count >= 8:
            if not t_class or any(k in t_class for k in ["water", "flood", "lake", "river"]):
                green = opt_target.get_band(3)   # Sentinel-2 B03
                nir = opt_target.get_band(8)     # Sentinel-2 B08
                res = self.physics_verifier.verify_optical_water(binary_mask, green=green, nir=nir)
                results.append(res)

        # Check for Optical Vegetation (NDVI)
        if ("ndvi" in routing.required_physics_indices or any(k in t_class for k in ["vegetation", "crop", "forest"])) and opt_target.count >= 8:
            if not t_class or any(k in t_class for k in ["vegetation", "crop", "forest", "tree", "plant"]):
                red = opt_target.get_band(4)     # Sentinel-2 B04
                nir = opt_target.get_band(8)     # Sentinel-2 B08
                res = self.physics_verifier.verify_optical_vegetation(binary_mask, nir=nir, red=red)
                results.append(res)

        # Check for SAR Urban (Double-Bounce) or SAR Water (Specular Backscatter)
        sar_target = primary if primary.count <= 2 else secondary
        if sar_target is not None and sar_target.count >= 1:
            vv_db = sar_target.get_band(1).astype(np.float32)
            if vv_db.shape != binary_mask.shape:
                vv_db = cv2.resize(
                    vv_db,
                    (binary_mask.shape[1], binary_mask.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            is_urban_target = any(k in t_class for k in ["built", "urban", "settlement", "structure", "building"])
            is_water_target = any(k in t_class for k in ["water", "flood", "lake", "river"])

            if is_urban_target or ("sar_urban_threshold_db" in routing.required_physics_indices and not is_water_target):
                res = self.physics_verifier.verify_sar_urban(binary_mask, vv_db=vv_db)
                results.append(res)
            elif is_water_target or "sar_water_threshold_db" in routing.required_physics_indices:
                res = self.physics_verifier.verify_sar_water(binary_mask, vv_db=vv_db)
                results.append(res)

        return results

    def _vectorize_mask(
        self,
        binary_mask: np.ndarray,
        geotiff: GeoTIFFData,
        min_pixel_size: int = 4,
    ) -> Tuple[Dict[str, Any], float]:
        """Convert binary detection mask into RFC 7946 GeoJSON FeatureCollection and compute area."""
        features: List[Dict[str, Any]] = []
        total_area_sq_m = 0.0

        mask_uint8 = binary_mask.astype(np.uint8)
        pixel_width = abs(geotiff.transform.a)
        pixel_height = abs(geotiff.transform.e)
        pixel_area = pixel_width * pixel_height

        shapes_list = []
        if HAS_RASTERIO_FEATURES:
            try:
                shapes_gen = rasterio.features.shapes(
                    mask_uint8,
                    mask=(mask_uint8 == 1),
                    transform=geotiff.transform,
                )
                for geom_dict, value in shapes_gen:
                    poly = shape(geom_dict)
                    shapes_list.append((poly, value))
            except Exception:
                shapes_list = []

        if not shapes_list and np.sum(binary_mask) > 0:
            try:
                v_res = mask_to_geojson(
                    binary_mask=binary_mask,
                    transform=geotiff.transform,
                    crs=str(geotiff.crs),
                    min_contour_area=float(min_pixel_size),
                )
                geom = v_res.get("geometry", {})
                if geom.get("type") == "Polygon" and geom.get("coordinates"):
                    poly = Polygon(geom["coordinates"][0])
                    shapes_list.append((poly, 1))
                elif geom.get("type") == "MultiPolygon":
                    for poly_ring in geom.get("coordinates", []):
                        if poly_ring and len(poly_ring[0]) >= 3:
                            poly = Polygon(poly_ring[0])
                            shapes_list.append((poly, 1))
            except Exception:
                pass

        if not shapes_list and np.sum(binary_mask) > 0:
            import matplotlib.pyplot as plt
            fig = plt.figure()
            try:
                cs = plt.contour(mask_uint8.astype(float), levels=[0.5])
                for path in cs.get_paths():
                    for poly_pts in path.to_polygons():
                        if len(poly_pts) >= 3:
                            spatial_pts = [geotiff.transform * (pt[0], pt[1]) for pt in poly_pts]
                            poly = Polygon(spatial_pts)
                            shapes_list.append((poly, 1))
            except Exception:
                pass
            finally:
                plt.close(fig)

        for poly, value in shapes_list:
            # Filter negligible single-pixel speckle noise
            if poly.area < (min_pixel_size * pixel_area):
                continue

            total_area_sq_m += poly.area
            features.append({
                "type": "Feature",
                "geometry": mapping(poly),
                "properties": {
                    "pixel_value": int(value),
                    "area_sq_m": float(round(poly.area, 2)),
                    "area_hectares": float(round(poly.area / 10000.0, 4)),
                },
            })


        feature_collection = {
            "type": "FeatureCollection",
            "crs": {
                "type": "name",
                "properties": {"name": str(geotiff.crs)},
            },
            "features": features,
        }

        # If CRS is in degrees (EPSG:4326), approximate 1 degree ~ 111.32 km at equator
        if geotiff.crs.is_geographic:
            # 1 deg ~ 111320 meters
            meters_per_deg_lat = 111320.0
            mid_lat = (geotiff.bounds[1] + geotiff.bounds[3]) / 2.0
            meters_per_deg_lon = 111320.0 * np.cos(np.radians(mid_lat))
            area_sq_m_metric = total_area_sq_m * meters_per_deg_lat * meters_per_deg_lon
            area_hectares = area_sq_m_metric / 10000.0
        else:
            area_hectares = total_area_sq_m / 10000.0

        return feature_collection, area_hectares

    def _extract_target_entity(self, query: str, geotiff: Optional[GeoTIFFData] = None) -> Optional[str]:
        """Extract primary target entity keyword from natural language query with scene context."""
        q = query.lower()

        # Scene description / captioning intent
        if any(w in q for w in ["describe", "caption", "major objects", "land-cover and", "land cover and", "visible in this image", "summarize the scene"]):
            return "describe_land_cover"

        # Check for target categories
        has_water = any(w in q for w in ["water", "lake", "river", "flood", "inundation"])
        has_urban = any(w in q for w in ["urban", "building", "city", "built-up", "structure", "infrastructure", "settlement"])
        has_veg = any(w in q for w in ["crop", "agriculture", "vegetation", "forest", "canopy", "tree"])

        if has_water and has_urban:
            # Compound query: disambiguate based on scene contents
            if geotiff is not None:
                if geotiff.count >= 8:
                    green = geotiff.get_band(3)
                    nir = geotiff.get_band(8)
                    ndwi = (green - nir) / (green + nir + 1e-6)
                    if float(np.mean(ndwi > 0.05)) > 0.15:
                        return "water"
                    return "urban"
                elif geotiff.count >= 3:
                    r, g, b = geotiff.get_band(1), geotiff.get_band(2), geotiff.get_band(3)
                    ndwi_v = (b - r) / (b + r + 1e-6)
                    if float(np.mean(ndwi_v > 0.20)) > 0.20:
                        return "water"
                    return "urban"
            return "urban"

        if has_urban:
            return "urban"
        if has_water:
            return "water"
        if has_veg:
            return "cropland"

        return None

    def _evaluate_cdvqa_query(
        self,
        query_text: str,
        pre_geotiff: GeoTIFFData,
        post_geotiff: GeoTIFFData,
        change_mask: np.ndarray,
    ) -> Optional[Dict[str, Any]]:
        """
        Categorical CDVQA Fine-Grained Answering Engine.
        Evaluates categorical multitemporal questions such as:
        'Has the built-up area increased, decreased, or remained unchanged?'
        """
        q = query_text.lower()
        is_categorical = any(k in q for k in [
            "increased", "decreased", "unchanged", "increase or decrease",
            "growth or reduction", "remained unchanged", "expanded or reduced",
            "has the built-up", "has the water", "has the vegetation",
            "has built-up", "did the built-up", "did water increase"
        ])
        if not is_categorical:
            return None

        # Determine target land-cover class
        target_class = "built-up"
        if any(w in q for w in ["water", "flood", "lake", "river", "inundat"]):
            target_class = "water"
        elif any(w in q for w in ["vegetation", "crop", "forest", "tree", "agriculture"]):
            target_class = "vegetation"
        elif any(w in q for w in ["built", "urban", "building", "settlement", "structure"]):
            target_class = "built-up"

        # Compute pre (T1) and post (T2) class footprints
        if target_class == "water":
            if pre_geotiff.count >= 8 and post_geotiff.count >= 8:
                ndwi1 = (pre_geotiff.get_band(3) - pre_geotiff.get_band(8)) / (pre_geotiff.get_band(3) + pre_geotiff.get_band(8) + 1e-6)
                ndwi2 = (post_geotiff.get_band(3) - post_geotiff.get_band(8)) / (post_geotiff.get_band(3) + post_geotiff.get_band(8) + 1e-6)
                m1, m2 = ndwi1 > 0.05, ndwi2 > 0.05
            elif pre_geotiff.count >= 4 and post_geotiff.count >= 4:
                ndwi1 = (pre_geotiff.get_band(2) - pre_geotiff.get_band(4)) / (pre_geotiff.get_band(2) + pre_geotiff.get_band(4) + 1e-6)
                ndwi2 = (post_geotiff.get_band(2) - post_geotiff.get_band(4)) / (post_geotiff.get_band(2) + post_geotiff.get_band(4) + 1e-6)
                m1, m2 = ndwi1 > 0.05, ndwi2 > 0.05
            elif pre_geotiff.count >= 3 and post_geotiff.count >= 3:
                r1, g1, b1 = pre_geotiff.get_band(1), pre_geotiff.get_band(2), pre_geotiff.get_band(3)
                r2, g2, b2 = post_geotiff.get_band(1), post_geotiff.get_band(2), post_geotiff.get_band(3)
                ndwi_v1 = np.maximum((g1 - r1) / (g1 + r1 + 1e-6), (b1 - r1) / (b1 + r1 + 1e-6))
                ndwi_v2 = np.maximum((g2 - r2) / (g2 + r2 + 1e-6), (b2 - r2) / (b2 + r2 + 1e-6))
                m1, m2 = ndwi_v1 > 0.05, ndwi_v2 > 0.05
            else:
                m1 = pre_geotiff.get_band(1) < 0.15
                m2 = post_geotiff.get_band(1) < 0.15
        elif target_class == "vegetation":
            if pre_geotiff.count >= 8 and post_geotiff.count >= 8:
                ndvi1 = (pre_geotiff.get_band(8) - pre_geotiff.get_band(4)) / (pre_geotiff.get_band(8) + pre_geotiff.get_band(4) + 1e-6)
                ndvi2 = (post_geotiff.get_band(8) - post_geotiff.get_band(4)) / (post_geotiff.get_band(8) + post_geotiff.get_band(4) + 1e-6)
                m1, m2 = ndvi1 > 0.35, ndvi2 > 0.35
            elif pre_geotiff.count >= 4 and post_geotiff.count >= 4:
                ndvi1 = (pre_geotiff.get_band(4) - pre_geotiff.get_band(3)) / (pre_geotiff.get_band(4) + pre_geotiff.get_band(3) + 1e-6)
                ndvi2 = (post_geotiff.get_band(4) - post_geotiff.get_band(3)) / (post_geotiff.get_band(4) + post_geotiff.get_band(3) + 1e-6)
                m1, m2 = ndvi1 > 0.35, ndvi2 > 0.35
            else:
                m1 = (pre_geotiff.get_band(2) - pre_geotiff.get_band(1)) / (pre_geotiff.get_band(2) + pre_geotiff.get_band(1) + 1e-6) > 0.15
                m2 = (post_geotiff.get_band(2) - post_geotiff.get_band(1)) / (post_geotiff.get_band(2) + post_geotiff.get_band(1) + 1e-6) > 0.15
        else:  # built-up
            if pre_geotiff.count >= 3 and post_geotiff.count >= 3:
                b1 = (pre_geotiff.get_band(1).astype(np.float32) + pre_geotiff.get_band(2).astype(np.float32) + pre_geotiff.get_band(3).astype(np.float32)) / 3.0
                b2 = (post_geotiff.get_band(1).astype(np.float32) + post_geotiff.get_band(2).astype(np.float32) + post_geotiff.get_band(3).astype(np.float32)) / 3.0
                thresh = 0.22 if np.max(b1) <= 1.0 else 55.0
                m1, m2 = b1 > thresh, b2 > thresh
            else:
                m1 = np.zeros_like(change_mask, dtype=bool)
                m2 = change_mask

        p1, p2 = int(np.sum(m1)), int(np.sum(m2))
        pixel_ha = calculate_ground_metrics(1, pre_geotiff.transform)["area_hectares"]
        t1_ha = p1 * pixel_ha
        t2_ha = p2 * pixel_ha
        delta_ha = t2_ha - t1_ha
        delta_pct = ((p2 - p1) / p1) * 100.0 if p1 > 0 else None

        if p1 == 0:
            verdict = "Increased" if p2 > 0 else "Remained Unchanged"
        elif delta_pct is not None and delta_pct > 2.0:
            verdict = "Increased"
        elif delta_pct is not None and delta_pct < -2.0:
            verdict = "Decreased"
        else:
            verdict = "Remained Unchanged"

        return {
            "is_cdvqa": True,
            "cdvqa_categorical_verdict": verdict,
            "cdvqa_target_class": target_class,
            "cdvqa_t1_pixels": p1,
            "cdvqa_t2_pixels": p2,
            "cdvqa_t1_ha": round(t1_ha, 2),
            "cdvqa_t2_ha": round(t2_ha, 2),
            "cdvqa_delta_ha": round(delta_ha, 2),
            "cdvqa_delta_pct": round(delta_pct, 1) if delta_pct is not None else None,
        }

    def _synthesize_summary(
        self,
        request: QueryRequest,
        routing: RoutingDecision,
        statistics: Dict[str, Any],
        audit: AuditTrace,
    ) -> str:
        """Formulate a comprehensive, verifiable natural language reasoning summary using the pretrained VLM decoder."""
        return self.router.decoder.synthesize_vlm_answer(
            query=request.query_text,
            task_type=routing.task_type,
            statistics=statistics,
            audit=audit,
        )

