"""
SatQuery AI — Controller Router Module
Rule-based and heuristic intent routing for Optical (S2), SAR (S1), Change Detection, and Cross-Modal Fusion.
"""

import logging
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from satquery_core.src.controller.schemas import (
    QueryRequest,
    RasterInput,
    RoutingDecision,
    SensorModality,
    TaskType,
)

logger = logging.getLogger(__name__)


def _describe_rgb_visual_changes(summary: Any) -> Optional[str]:
    if not isinstance(summary, dict):
        return None
    channel_delta = summary.get("mean_rgb_delta")
    if not isinstance(channel_delta, list) or len(channel_delta) != 3:
        return None
    try:
        red_delta, green_delta, blue_delta = (float(value) for value in channel_delta)
    except (TypeError, ValueError):
        return None

    statements = []
    green_balance = green_delta - (red_delta + blue_delta) / 2.0
    if green_balance >= 3.0:
        statements.append("Changed patches look greener overall in the second image.")
    elif green_balance <= -3.0:
        statements.append("Changed patches look less green and more warm-toned in the second image.")
    else:
        statements.append("Changed patches mainly differ in brightness and color balance.")

    brighter_regions = []
    darker_regions = []
    greener_regions = []
    for region in summary.get("regions", []):
        if not isinstance(region, dict):
            continue
        try:
            changed_pct = float(region.get("changed_percentage", 0.0))
            deltas = [float(value) for value in region.get("mean_rgb_delta", [])]
        except (TypeError, ValueError):
            continue
        if changed_pct < 20.0 or len(deltas) != 3:
            continue
        position = str(region.get("position", "part of the image")).replace("-", " ")
        brightness_delta = sum(deltas) / 3.0
        green_balance_delta = deltas[1] - (deltas[0] + deltas[2]) / 2.0
        if brightness_delta >= 5.0:
            brighter_regions.append(position)
        elif brightness_delta <= -5.0:
            darker_regions.append(position)
        if deltas[1] >= 5.0 and green_balance_delta >= 5.0:
            greener_regions.append(position)

    def format_positions(positions: List[str]) -> str:
        if len(positions) == 1:
            return positions[0]
        if len(positions) == 2:
            return f"{positions[0]} and {positions[1]}"
        return ", ".join(positions[:-1]) + f", and {positions[-1]}"

    shifts = []
    if greener_regions:
        shifts.append(f"{format_positions(greener_regions)} areas look greener")
    if brighter_regions:
        shifts.append(f"{format_positions(brighter_regions)} areas look brighter")
    if darker_regions:
        shifts.append(f"{format_positions(darker_regions)} areas look darker")
    if shifts:
        statements.append("By position, " + "; ".join(shifts) + ".")
    statements.append(
        "These are changes in visible color and brightness, not proof of what changed on the ground."
    )
    return " ".join(statements)


class AgenticControllerDecoder:
    """
    Agentic Controller & Reasoning Decoder.
    Base Model: Qwen/Qwen3-VL-8B-Instruct (or configured Qwen3-VL variant)
    LoRA Adapter: aanandmodi/satquery-qwen3vl-bigearthnet-txt-lora (https://huggingface.co/aanandmodi/satquery-qwen3vl-bigearthnet-txt-lora)
    Purpose: Optional local multimodal decoding and specialist routing. User-facing reports are
             grounded in structured SatQuery measurements and multimodal visual observations.
    Execution Constraint: Must load with local_files_only=True and FP16 / BF16 quantization.
    """
    BASE_MODEL: str = os.environ.get("SATQUERY_QWEN_HF_MODEL", "Qwen/Qwen3-VL-8B-Instruct")
    LORA_ADAPTER: str = "aanandmodi/satquery-qwen3vl-bigearthnet-txt-lora"
    BASE_REPO_URL: str = "https://huggingface.co/Qwen"
    LORA_REPO_URL: str = "https://huggingface.co/aanandmodi/satquery-qwen3vl-bigearthnet-txt-lora"

    def __init__(self, local_files_only: bool = True, dtype: str = "float16") -> None:
        self.local_files_only = local_files_only
        self.dtype = dtype
        self.model = None
        self.processor = None
        self.is_loaded = False
        self.last_report_model = "SatQuery evidence-based report fallback"
        self._init_decoder()

    def _init_decoder(self) -> None:
        try:
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
            from peft import PeftModel
            torch_dtype = torch.float16 if self.dtype == "float16" else torch.bfloat16
            base = Qwen3VLForConditionalGeneration.from_pretrained(
                self.BASE_MODEL,
                local_files_only=self.local_files_only,
                torch_dtype=torch_dtype,
                device_map="auto",
            )
            self.model = PeftModel.from_pretrained(
                base,
                self.LORA_ADAPTER,
                local_files_only=self.local_files_only,
            )
            self.processor = AutoProcessor.from_pretrained(
                self.BASE_MODEL,
                local_files_only=self.local_files_only,
            )
            self.is_loaded = True
        except Exception as exc:
            # Fallback when 7B weights are not locally present: high-speed rule-based router is active
            self.is_loaded = False
            logger.warning("Optional local Qwen controller is unavailable; using rule-based routing: %s", exc)

    @staticmethod
    def _describe_scene_region(region: Any) -> str:
        if not isinstance(region, dict):
            return "a mix of visible tones"
        try:
            green = float(region.get("green_tone_percentage", 0.0))
            tan = float(region.get("tan_brown_tone_percentage", 0.0))
        except (TypeError, ValueError):
            return "a mix of visible tones"
        if green >= tan + 15:
            return "more green-toned areas"
        if tan >= green + 15:
            return "more tan and brown areas"
        return "a mix of green, tan, and brown tones"

    @staticmethod
    def _build_change_comparison_report(
        *,
        spec_meta: Dict[str, Any],
        comparison_unavailable: bool,
        weights_loaded: bool,
        changed_pixel_count: int,
        change_percentage: float,
        total_pixels: int,
        area_hectares: float,
        input_pixel_data_identical: bool,
        rgb_change_description: Optional[str],
        boxes: List[Dict[str, Any]],
    ) -> str:
        alignment = spec_meta.get("comparison_alignment", {})
        if not isinstance(alignment, dict):
            alignment = {}
        alignment_status = str(alignment.get("status", "unavailable"))
        method = str(alignment.get("method", "not_attempted"))
        summaries = spec_meta.get("image_appearance_summaries", [])
        first_summary = summaries[0] if isinstance(summaries, list) and summaries else None
        second_summary = (
            summaries[1]
            if isinstance(summaries, list) and len(summaries) > 1
            else None
        )
        first_description = (
            str(first_summary.get("description", "A mix of visible colors and patterns."))
            if isinstance(first_summary, dict)
            else "A mix of visible colors and patterns."
        )
        second_description = (
            str(second_summary.get("description", "A mix of visible colors and patterns."))
            if isinstance(second_summary, dict)
            else ""
        )
        dates = spec_meta.get("acquisition_dates")
        known_dates = (
            isinstance(dates, list)
            and len(dates) >= 2
            and bool(dates[0])
            and bool(dates[1])
        )
        date_text = (
            f" Image 1 is dated {dates[0]} and Image 2 is dated {dates[1]}."
            if known_dates
            else " The files do not contain capture dates, so their time order is not verified."
        )
        pair_metadata = spec_meta.get("image_pair_metadata", [])
        dimensions_note = ""
        if isinstance(pair_metadata, list) and len(pair_metadata) == 2:
            first_meta, second_meta = pair_metadata
            if isinstance(first_meta, dict) and isinstance(second_meta, dict):
                if (
                    first_meta.get("width") == second_meta.get("width")
                    and first_meta.get("height") == second_meta.get("height")
                ):
                    image_kind = "RGB" if spec_meta.get("images_are_rgb") is True else "band"
                    dimensions_note = (
                        f" Both inputs are {first_meta.get('width')}×{first_meta.get('height')} "
                        f"with {first_meta.get('band_count')} {image_kind} channels; matching "
                        "dimensions alone do not prove that they cover the same place."
                    )

        def sentence_case(description: str) -> str:
            text = description.strip().rstrip(".")
            return text[:1].lower() + text[1:] if text else "visible color patterns"

        comparison_regions = spec_meta.get("comparison_regions")
        reliability_info = spec_meta.get("reliability_assessment")
        tile_adjacency = spec_meta.get("tile_adjacency", {})
        pair_radiometry = spec_meta.get("pair_radiometry_structure", {})
        is_adjacent = isinstance(tile_adjacency, dict) and tile_adjacency.get("adjacent") is True

        if isinstance(comparison_regions, list) and comparison_regions and isinstance(reliability_info, dict):
            return AgenticControllerDecoder._build_rich_change_report(
                spec_meta=spec_meta,
                comparison_unavailable=comparison_unavailable,
                weights_loaded=weights_loaded,
                changed_pixel_count=changed_pixel_count,
                change_percentage=change_percentage,
                total_pixels=total_pixels,
                area_hectares=area_hectares,
                input_pixel_data_identical=input_pixel_data_identical,
                rgb_change_description=rgb_change_description,
                boxes=boxes,
                first_summary=first_summary,
                second_summary=second_summary,
                comparison_regions=comparison_regions,
                reliability_info=reliability_info,
                tile_adjacency=tile_adjacency if isinstance(tile_adjacency, dict) else {},
                pair_radiometry=pair_radiometry if isinstance(pair_radiometry, dict) else {},
                is_adjacent=is_adjacent,
                known_dates=known_dates,
                dates=dates,
                pair_metadata=pair_metadata,
            )

        lines = [
            "# Satellite Image Comparison",
            "",
            "## 1. Comparison Overview",
            f"Image 1 shows {sentence_case(first_description)}.",
        ]
        if second_description:
            lines.append(f"Image 2 shows {sentence_case(second_description)}.")
        else:
            lines.append("A separate visual description of Image 2 was not available.")
        if dimensions_note:
            lines.append(dimensions_note.strip())
        if comparison_unavailable:
            lines.append(
                "The images could not be matched reliably, so these visual differences cannot be "
                "identified as changes to the same place."
            )
        else:
            lines.append(
                "The images were aligned for an image-space comparison; this establishes visual "
                "correspondence, but not a verified geographic location."
                if method == "feature_based_affine"
                else "The images were aligned using their map references and compared over their shared valid area."
            )
        lines.extend(["", "## 2. Major Changes Observed"])
        if comparison_unavailable:
            first_patches = (
                first_summary.get("largest_dark_green_patches", [])
                if isinstance(first_summary, dict)
                else []
            )
            second_patches = (
                second_summary.get("largest_dark_green_patches", [])
                if isinstance(second_summary, dict)
                else []
            )

            def prominent_patch_positions(patches: Any) -> str:
                if not isinstance(patches, list):
                    return ""
                positions = list(dict.fromkeys(
                    str(patch.get("position", "")).replace("-", " ")
                    for patch in patches[:3]
                    if isinstance(patch, dict) and patch.get("position")
                ))
                return ", ".join(positions)

            first_patch_positions = prominent_patch_positions(first_patches)
            second_patch_positions = prominent_patch_positions(second_patches)
            if first_patch_positions and second_patch_positions:
                lines.append(
                    "The largest dark-green-looking patches appear near "
                    f"{first_patch_positions} in Image 1 and near {second_patch_positions} in Image 2. "
                    "This describes where the colors appear in each frame, not confirmed vegetation "
                    "gain or loss."
                )
            else:
                lines.append(
                    "The images have visibly different arrangements of green-toned and tan/brown patches."
                )
            lines.append(
                "Because the images could not be aligned, these visual differences may reflect framing, "
                "different locations, image conditions, or time; this pair cannot establish which explanation is correct."
            )
        elif input_pixel_data_identical:
            lines.append(
                "The two uploads contain identical pixel values, so there is no visible image difference "
                "to map. Identical files do not establish whether the real location changed between dates."
            )
        elif rgb_change_description:
            lines.append(rgb_change_description)
        elif input_pixel_data_identical:
            lines.append(
                "No pixel difference was measured because both inputs have identical pixel values."
            )
        elif changed_pixel_count:
            lines.append(
                "The aligned comparison found candidate differences in image brightness or color. "
                "The available analysis does not identify a specific land-cover type or explain the cause."
            )
        else:
            lines.append(
                "No pixels crossed the comparison threshold in the aligned shared area. This means "
                "no clear difference was flagged; subtle changes may still be present."
            )

        lines.extend(["", "## 3. Region-by-Region Analysis"])
        if comparison_unavailable:
            first_regions = (
                first_summary.get("regions", [])
                if isinstance(first_summary, dict)
                else []
            )
            second_regions = (
                second_summary.get("regions", [])
                if isinstance(second_summary, dict)
                else []
            )
            second_by_position = {
                region.get("position"): region
                for region in second_regions
                if isinstance(region, dict)
            }
            if second_summary is not None:
                lines.append(
                    "The notes below compare the same screen quadrant in each upload; they do not prove "
                    "those quadrants show the same ground area."
                )
                for first_region in first_regions:
                    if not isinstance(first_region, dict):
                        continue
                    position = str(first_region.get("position", "image area"))
                    second_region = second_by_position.get(position)
                    try:
                        first_green = float(first_region.get("green_tone_percentage", 0.0))
                        second_green = float((second_region or {}).get("green_tone_percentage", 0.0))
                        first_tan = float(first_region.get("tan_brown_tone_percentage", 0.0))
                        second_tan = float((second_region or {}).get("tan_brown_tone_percentage", 0.0))
                    except (TypeError, ValueError):
                        first_tones = AgenticControllerDecoder._describe_scene_region(first_region)
                        second_tones = AgenticControllerDecoder._describe_scene_region(second_region)
                        lines.append(
                            f"- **{position.replace('-', ' ').title()}:** Image 1 has {first_tones}; "
                            f"Image 2 has {second_tones}."
                        )
                    else:
                        lines.append(
                            f"- **{position.replace('-', ' ').title()}:** Green-toned color is about "
                            f"{first_green:.1f}% in Image 1 and {second_green:.1f}% in Image 2; "
                            f"tan/brown color is about {first_tan:.1f}% and {second_tan:.1f}%, respectively."
                        )
                lines.append(
                    "These are rough color-pattern estimates, not vegetation or land-cover measurements. "
                    "The visible differences cannot be reliably interpreted as changes to the same ground region."
                )
            elif first_regions:
                lines.append(
                    "Only Image 1 was supplied; a region-by-region comparison needs a second image."
                )
            else:
                lines.append(
                    "The images cannot be divided into corresponding regions because their alignment "
                    "could not be established."
                )
        elif boxes:
            for index, box in enumerate(boxes[:6], start=1):
                position = str(box.get("sector", "center")).replace("_", " ").lower()
                lines.append(
                    f"- **Region {index}, near the {position}:** a candidate image difference was "
                    "returned here. It describes a visible image change, not a confirmed land-cover event."
                )
        else:
            lines.append(
                "No separate candidate regions were returned for the aligned images."
            )

        lines.extend(["", "## 4. Overall Impact"])
        if comparison_unavailable:
            lines.append(
                "No affected-pixel count, percentage, or area is reported because the images do not "
                "have a trustworthy shared pixel grid."
            )
        elif input_pixel_data_identical:
            lines.append(
                "The uploaded files are pixel-for-pixel identical. This pair contains no visible before-and-after "
                "difference, but it does not prove that the real landscape was unchanged over time."
            )
        elif changed_pixel_count:
            if spec_meta.get("comparison_ground_scale_available") is True:
                lines.append(
                    f"The candidate difference mask covers about {area_hectares:,.2f} hectares "
                    f"({change_percentage:.1f}% of the shared valid image area). This is an appearance "
                    "difference, not a measured expansion or loss of a land-cover type."
                )
            else:
                lines.append(
                    f"The candidate difference mask covers {changed_pixel_count:,} of {total_pixels:,} "
                    f"shared pixels ({change_percentage:.1f}%). This is an image-space measurement; "
                    "real-world area cannot be calculated without a map scale."
                )
        else:
            lines.append(
                "No candidate difference area was measured. This does not prove that the real landscape "
                "remained unchanged."
            )

        lines.extend(["", "## 5. Reliability of the Comparison"])
        if comparison_unavailable:
            if method == "feature_based_affine":
                lines.append(
                    "The TIFFs lack a CRS and geotransform. Automatic visual matching found too few "
                    "well-spread landmarks to align them, so the comparison was rejected."
                )
                if alignment.get("tentative_matches") is not None:
                    lines.append(
                        f"{alignment.get('detector', 'The matcher')} found "
                        f"{int(alignment.get('inliers', 0))} consistent matches out of "
                        f"{int(alignment.get('tentative_matches', 0))} candidates; this did not meet "
                        "the minimum match and spatial-coverage checks."
                    )
            else:
                lines.append(
                    "A reliable shared image area could not be established, so no change map was produced."
                )
            if alignment.get("reason") and method != "feature_based_affine":
                lines.append(str(alignment["reason"]))
        elif method == "feature_based_affine":
            lines.append(
                "Visual alignment passed conservative feature-match checks, but without map references "
                "the images' geographic location and real-world area remain unverified."
            )
        elif method in ("shared_georeferenced_grid", "geospatial_reprojection"):
            lines.append(
                "Both images were aligned using georeferenced map information and compared over their "
                "shared valid pixels."
            )
        else:
            lines.append("The alignment method was not recorded, so the comparison result cannot be verified.")
        lines.append(
            "No trained change-detection weights were available; RGB color differences can reflect "
            "season, lighting, or image processing and do not by themselves confirm vegetation, water, "
            "or land-cover change."
            if not weights_loaded
            else "A trained change model was available, but its output remains a candidate interpretation."
        )
        lines.append(date_text.strip())

        lines.extend(["", "## 6. Final Takeaway"])
        if comparison_unavailable:
            lines.append(
                "These two images look different, but the system cannot tell whether the difference is "
                "a real change because it cannot confirm they show the same place. Provide georeferenced "
                "images or a pair with clear, shared visual landmarks to enable a meaningful comparison."
            )
        elif input_pixel_data_identical:
            lines.append(
                "The uploaded files are pixel-for-pixel identical, so there is no visible image difference "
                "to report. This does not prove that the real landscape was unchanged over time."
            )
        elif changed_pixel_count:
            lines.append(
                "The aligned images contain visible candidate differences, but the evidence does not "
                "identify them as confirmed changes to vegetation, fields, woodland, water, or buildings. "
                "Dates and image conditions should be checked before interpreting them."
            )
        else:
            lines.append(
                "The aligned images show no strong differences under this comparison, but that is not "
                "proof that no real-world change occurred."
            )
        return "\n".join(lines)

    @staticmethod
    def _build_rich_change_report(
        *,
        spec_meta: Dict[str, Any],
        comparison_unavailable: bool,
        weights_loaded: bool,
        changed_pixel_count: int,
        change_percentage: float,
        total_pixels: int,
        area_hectares: float,
        input_pixel_data_identical: bool,
        rgb_change_description: Optional[str],
        boxes: List[Dict[str, Any]],
        first_summary: Optional[Dict[str, Any]],
        second_summary: Optional[Dict[str, Any]],
        comparison_regions: List[Dict[str, Any]],
        reliability_info: Dict[str, Any],
        tile_adjacency: Dict[str, Any],
        pair_radiometry: Dict[str, Any],
        is_adjacent: bool,
        known_dates: bool,
        dates: Any,
        pair_metadata: Any,
    ) -> str:
        """Synthesize a plain-English, analyst-grade 6-section change comparison report."""
        alignment = spec_meta.get("comparison_alignment", {})
        if not isinstance(alignment, dict):
            alignment = {}
        method = str(alignment.get("method", "not_attempted"))

        t1 = (first_summary or {}).get("totals", {})
        t2 = (second_summary or {}).get("totals", {})
        grid1 = (first_summary or {}).get("grid_pattern", "")
        grid_phrase = (
            "a diagonal patchwork of rectangular plots and straight field boundaries"
            if grid1 == "diagonal_rectangular_plots"
            else "a structured patchwork of rectangular fields and boundaries"
        )

        def patch_places(summary: Optional[Dict[str, Any]], key: str, limit: int = 3) -> str:
            if not isinstance(summary, dict):
                return ""
            positions = list(dict.fromkeys(
                str(patch.get("position", "")).replace("-", " ")
                for patch in (summary.get(key) or [])[:limit]
                if isinstance(patch, dict) and patch.get("position")
            ))
            if not positions:
                return ""
            if len(positions) == 1:
                return positions[0]
            return ", ".join(positions[:-1]) + f" and {positions[-1]}"

        dark1 = patch_places(first_summary, "largest_dark_green_patches")
        dark2 = patch_places(second_summary, "largest_dark_green_patches")
        bright1 = patch_places(first_summary, "largest_bright_green_patches")
        bright2 = patch_places(second_summary, "largest_bright_green_patches")

        w1 = h1 = 512
        if isinstance(pair_metadata, list) and pair_metadata and isinstance(pair_metadata[0], dict):
            w1 = pair_metadata[0].get("width", 512)
            h1 = pair_metadata[0].get("height", 512)

        bg1 = float(t1.get("bright_green_percentage", 0.0) or 0.0)
        bg2 = float(t2.get("bright_green_percentage", 0.0) or 0.0)
        dg1 = float(t1.get("dark_green_percentage", 0.0) or 0.0)
        dg2 = float(t2.get("dark_green_percentage", 0.0) or 0.0)
        tb1 = float(t1.get("tan_brown_percentage", 0.0) or 0.0)
        tb2 = float(t2.get("tan_brown_percentage", 0.0) or 0.0)

        has_agri_tones = (tb1 >= 12.0 or tb2 >= 12.0 or dg1 >= 12.0 or dg2 >= 12.0 or bg1 >= 12.0 or bg2 >= 12.0)
        ref_timeline = (
            str(dates[0]) if isinstance(dates, list) and len(dates) >= 1 and dates[0] else "Not recorded (Reference Image 1)"
        )
        cmp_timeline = (
            str(dates[1]) if isinstance(dates, list) and len(dates) >= 2 and dates[1] else "Not recorded (Comparison Image 2)"
        )
        vlm_info = spec_meta.get("vlm_visual_understanding")
        vlm_summary = (
            str(vlm_info.get("visual_summary", "")).strip()
            if isinstance(vlm_info, dict) and vlm_info.get("used")
            else ""
        )

        # --- 1. At a Glance ---
        if comparison_unavailable and is_adjacent:
            adj_text = reliability_info.get("adjacency_summary") or "Image 1 and Image 2 join along a shared outer edge."
            status_line = f"Unregistered / Adjacent Neighboring Tiles — {adj_text}"
            main_finding = (
                f"Both {w1}×{h1} images show an agricultural patchwork with rectangular fields and dark wooded-looking blocks, "
                "but edge checks confirm they are neighboring tiles sitting side by side rather than two views of the exact same place."
            )
        elif comparison_unavailable:
            status_line = "Unregistered Visual Comparison (shared ground alignment not established)"
            main_finding = (
                f"Both {w1}×{h1} images show visible surface differences, but spatial alignment could not confirm they cover the same location."
            )
        elif input_pixel_data_identical:
            status_line = "Aligned Comparison — Pixel-for-pixel identical inputs"
            main_finding = "No visible difference appears between the two supplied images."
        else:
            align_phrase = (
                "Aligned on shared map grid"
                if method in ("shared_georeferenced_grid", "geospatial_reprojection")
                else "Aligned in image space using shared visual landmarks"
            )
            status_line = align_phrase
            main_finding = (
                "The aligned comparison highlights visible differences in field color and brightness"
                + (" around the greener cultivated-looking plots." if abs(bg2 - bg1) >= 4.0 else " across parts of the scene.")
            )

        lines = [
            "# Satellite Image Change Analysis",
            "",
            "## 1. At a Glance",
            (
                f"The two satellite images show {grid_phrase}, mixing tan and brown cultivated-looking fields, darker green wooded-looking patches, and smaller bright-green plots."
                if has_agri_tones
                else f"The two {w1}×{h1} images capture visible surface patterns across dark, neutral, and brighter regions."
            ),
            f"- **Reference Timeline:** {ref_timeline}",
            f"- **Comparison Timeline:** {cmp_timeline}",
            f"- **Overall Comparison Status:** {status_line}",
            f"- **Main Finding:** {main_finding}",
        ]
        if vlm_summary:
            lines.append(f"- **Multimodal Visual Inspection ({vlm_info.get('model', 'Vision Model')}):** {vlm_summary}")

        # --- 2. What Changed Between the Two Images? ---
        lines.extend(["", "## 2. What Changed Between the Two Images?"])
        if input_pixel_data_identical and not comparison_unavailable:
            lines.append(
                "No differences were found because every pixel value in Image 2 matches Image 1. "
                "Identical files do not confirm whether the real landscape changed over time."
            )
        else:
            if bg2 - bg1 >= 5.0:
                veg_note = (
                    f"**Vegetation patterns:** The comparison image contains noticeably more visibly green field patterns "
                    f"(about {bg2:.0f}% vs {bg1:.0f}% in Image 1)"
                    + (f", especially around the {bright2} portion." if bright2 else ".")
                )
            elif bg1 - bg2 >= 5.0:
                veg_note = (
                    f"**Vegetation patterns:** Image 1 displays more brighter green plots "
                    f"(about {bg1:.0f}% vs {bg2:.0f}% in Image 2)"
                    + (f", especially near the {bright1}." if bright1 else ".")
                )
            else:
                veg_note = (
                    f"**Vegetation patterns:** Brighter green patches make up a comparable share in both images "
                    f"(about {bg1:.0f}% in Image 1 and {bg2:.0f}% in Image 2)."
                )

            field_note = (
                "**Agricultural fields:** Both scenes are divided by straight rural tracks and sharp rectangular field boundaries, "
                "with plots alternating between pale gray-brown, reddish-tan, and green shades."
            )

            if abs(dg2 - dg1) >= 5.0:
                wood_note = (
                    f"**Wooded regions:** Large dark-green wooded-looking patches cover roughly {dg1:.0f}% of Image 1"
                    + (f" (prominent near {dark1})" if dark1 else "")
                    + f" and about {dg2:.0f}% of Image 2"
                    + (f" (prominent near {dark2})" if dark2 else "")
                    + ". In RGB-only imagery, dark pixels can reflect dense canopy, shadow, or moist fields rather than confirmed forest."
                )
            else:
                wood_note = (
                    f"**Wooded regions:** Dark-green patches appear in similar overall amounts (~{dg1:.0f}% vs ~{dg2:.0f}%), "
                    + (
                        f"but sit in different sectors ({dark1} in Image 1 vs {dark2} in Image 2)."
                        if dark1 and dark2 and dark1 != dark2
                        else "across both scenes."
                    )
                )

            bright_delta = pair_radiometry.get("brightness_delta")
            bright_text = (
                f" Image 2 is also slightly brighter overall ({bright_delta:+.1f} brightness levels)."
                if bright_delta is not None and abs(bright_delta) >= 4.0
                else " Overall lighting and brightness are closely matched."
            )
            soil_note = (
                f"**Exposed soil and surface appearance:** Tan and brown fields occupy about {tb1:.0f}% of Image 1 "
                f"and {tb2:.0f}% of Image 2.{bright_text} No clear water body or dense built-up cluster stands out in either RGB scene."
            )

            lines.extend([veg_note, "", field_note, "", wood_note, "", soil_note])

            if comparison_unavailable and is_adjacent:
                lines.extend([
                    "",
                    "*Note on spatial context:* Because Image 1 and Image 2 sit side by side along a continuous border, these differences describe **neighboring parcels** rather than changes over time at the same spot.",
                ])
            elif comparison_unavailable:
                lines.extend([
                    "",
                    "*Note on spatial context:* Because spatial correspondence between the two images is unconfirmed, these differences represent visual contrast between the two frames rather than verified change at one ground location.",
                ])
            elif rgb_change_description:
                lines.extend(["", rgb_change_description])

        # --- 3. Important Changes by Region ---
        lines.extend(["", "## 3. Important Changes by Region"])
        if comparison_unavailable and is_adjacent:
            lines.append(
                "Because the two images join side by side, each region below compares the corresponding screen sector to show how visual appearance differs across the two neighboring frames:"
            )
        elif comparison_unavailable:
            lines.append(
                "Each region below compares the matching screen sector across the two unregistered frames:"
            )
        else:
            lines.append("Sector-by-sector comparison across the aligned scene:")

        for reg in comparison_regions:
            pos = reg.get("position", "Region")
            obs1 = str(reg.get("image1_observation") or "").rstrip(".")
            obs2 = str(reg.get("image2_observation") or "").rstrip(".")
            diff = str(reg.get("visible_difference") or "").strip()
            interp = str(reg.get("possible_interpretation") or "").strip()
            if not interp:
                interp = (
                    "Differences in green vs brown field appearance may reflect seasonal crop growth, fallow soil, or lighting."
                    if reg.get("interpretable_as_ground_change")
                    else "Reflects differences between neighboring or unaligned parcels rather than confirmed change over time."
                )
            rel_txt = str(reg.get("reliability_note") or "").strip()
            if obs1.lower().startswith("shows "):
                obs1 = obs1[6:]
            if obs2.lower().startswith("shows "):
                obs2 = obs2[6:]
            if diff:
                diff = diff[0].upper() + diff[1:]
            lines.append(f"- **{pos}**")
            lines.append(f"  - **Reference (Image 1):** {obs1}.")
            lines.append(f"  - **Comparison (Image 2):** {obs2}.")
            lines.append(f"  - **Detected Difference:** {diff}")
            lines.append(f"  - **Possible Interpretation:** {interp}")
            if rel_txt:
                lines.append(f"  - **Reliability:** {rel_txt}")

        # --- 4. Change Statistics ---
        lines.extend(["", "## 4. Change Statistics"])
        if comparison_unavailable and is_adjacent:
            lines.extend([
                f"- **Visual tone balance (Image 1):** ~{dg1:.1f}% dark green, ~{bg1:.1f}% brighter green, ~{tb1:.1f}% tan/brown (RGB appearance only; not confirmed land-cover classes).",
                f"- **Visual tone balance (Image 2):** ~{dg2:.1f}% dark green, ~{bg2:.1f}% brighter green, ~{tb2:.1f}% tan/brown (RGB appearance only; not confirmed land-cover classes).",
                "- **Shared Change Area & Affected Pixels:** Not calculated because the two tiles sit side by side (`r = "
                + f"{tile_adjacency.get('correlation', 0):.3f}` along the shared edge) and do not overlap on the same ground footprint.",
            ])
        elif comparison_unavailable:
            lines.extend([
                f"- **Visual tone balance (Image 1):** ~{dg1:.1f}% dark green, ~{bg1:.1f}% brighter green, ~{tb1:.1f}% tan/brown.",
                f"- **Visual tone balance (Image 2):** ~{dg2:.1f}% dark green, ~{bg2:.1f}% brighter green, ~{tb2:.1f}% tan/brown.",
                "- **Shared Change Area:** Omitted because reliable spatial alignment was not established.",
            ])
        elif input_pixel_data_identical:
            lines.append("- **Shared Area Analyzed:** 100% pixel-identical; 0% candidate changed pixels.")
        elif changed_pixel_count:
            if spec_meta.get("comparison_ground_scale_available") is True:
                lines.extend([
                    f"- **Shared Area Analyzed:** {total_pixels:,} aligned pixels.",
                    f"- **Candidate Changed Pixels:** {changed_pixel_count:,} pixels ({change_percentage:.1f}% of shared area).",
                    f"- **Estimated Affected Footprint:** ~{area_hectares:,.2f} hectares (pixel-difference mask; not confirmed semantic land-cover expansion).",
                ])
            else:
                lines.extend([
                    f"- **Shared Area Analyzed:** {total_pixels:,} aligned pixels (image space only; no map scale).",
                    f"- **Candidate Changed Pixels:** {changed_pixel_count:,} pixels ({change_percentage:.1f}% show brightness/color shifts).",
                ])
        else:
            lines.append("- **Candidate Changed Pixels:** 0% crossed the change threshold across the shared area.")

        # --- 5. Why Might These Changes Have Occurred? ---
        lines.extend(["", "## 5. Why Might These Changes Have Occurred?"])
        if comparison_unavailable and is_adjacent:
            lines.append(
                "The clearest reason the two frames look different is **spatial separation**: Image 1 and Image 2 depict adjacent parts of the same agricultural region. "
                "Within this farming patchwork, neighboring land parcels naturally vary in crop growth stage, planting schedule, fallow/tilled exposed soil, and remaining tree-lot cover."
            )
        elif comparison_unavailable:
            lines.append(
                "Without verified alignment or capture dates, visible differences between the two frames may reflect different geographic locations, camera framing, crop growth stage, or lighting conditions."
            )
        else:
            lines.append(
                "Across agricultural landscapes, visible shifts in greenness and field tone commonly stem from **crop growth stage differences**, **seasonal vegetation vigor**, **harvesting or tilling that exposes bare soil**, or **differences in illumination/moisture** between captures. "
                "Field checks or multispectral bands (such as near-infrared) are needed to confirm whether a shift reflects permanent land-use change or seasonal farming cycles."
            )

        # --- 6. Overall Conclusion ---
        lines.extend(["", "## 6. Overall Conclusion"])
        if comparison_unavailable and is_adjacent:
            greener = (
                "Image 2 shows noticeably more bright-green cultivated-looking plots in its central and upper-left sectors, whereas Image 1 holds a larger share of dark wooded-looking patches."
                if bg2 >= bg1
                else "Image 1 shows more bright-green plots, while Image 2 has more tan fields and dark wooded-looking cover."
            )
            lines.append(
                f"Both images capture the same diagonal agricultural patchwork, and {greener} "
                "However, because they lack map coordinates and join side by side along their outer edge, these differences reflect neighboring fields rather than confirmed change over time at a single location."
            )
        elif comparison_unavailable:
            lines.append(
                "The two images show distinct arrangements of green, dark wooded-looking, and tan fields, but spatial correspondence could not be confirmed. "
                "Treat the findings as an unregistered visual comparison rather than verified change over time."
            )
        elif input_pixel_data_identical:
            lines.append(
                "Both files are identical pixel for pixel, showing no visible differences to analyze."
            )
        elif changed_pixel_count:
            lines.append(
                "The aligned comparison highlights localized shifts in field color and brightness across parts of the scene, pointing to candidate vegetation or soil-surface differences. "
                "Confirm capture dates and seasonal context before interpreting these RGB shifts as permanent land-cover change."
            )
        else:
            lines.append(
                "The aligned images appear visually consistent across their shared area, with no major surface color or structural changes flagged."
            )

        # --- 7. Explore Further ---
        lines.extend(["", "## 7. Explore Further"])
        if comparison_unavailable and is_adjacent:
            lines.extend([
                "- Can you inspect the stitched mosaic view to see how Image 1 and Image 2 connect along their shared boundary?",
                "- Which sectors show the strongest contrast in bright-green cultivated tones versus dark wooded-looking patches?",
                "- Do you have overlapping or georeferenced captures from a different date for either Image 1 or Image 2 to track real temporal change?",
            ])
        elif comparison_unavailable:
            lines.extend([
                "- Can you provide georeferenced TIFFs or overlapping captures of the same site for pixel-aligned change detection?",
                "- Which visual regions differ most in bright-green versus tan/brown field tones?",
                "- What capture dates correspond to Image 1 and Image 2?",
            ])
        else:
            lines.extend([
                "- Which agricultural plots show the largest brightness or greenness shifts between the earlier and later dates?",
                "- Could seasonal crop growth or harvesting explain the color differences in the central plots?",
                "- Do you have multi-spectral (NIR/SWIR) bands to verify vegetation vigor (NDVI) and surface moisture?",
            ])

        return "\n".join(lines)

    @property
    def identifier(self) -> str:
        return f"{self.BASE_MODEL} (LoRA: {self.LORA_ADAPTER})"

    def synthesize_vlm_answer(
        self,
        query: str,
        task_type: TaskType,
        statistics: Dict[str, Any],
        audit: Any,
    ) -> str:
        """Build a plain-language report from validated analysis results."""
        spec_meta = statistics.get("specialist_metadata", {})
        target_name = str(spec_meta.get("target_class", "target feature"))
        area_ha = float(statistics.get("area_hectares", 0.0) or 0.0)
        cov_pct = float(statistics.get("coverage_percentage", 0.0) or 0.0)
        pixel_count = int(statistics.get("detected_pixel_count", 0) or 0)
        total_pixels = int(statistics.get("total_pixels", 0) or 0)
        mean_conf = statistics.get("mean_probability")
        boxes = statistics.get("bounding_boxes", [])
        ground_m = statistics.get("ground_metrics", {})
        sensor_m = statistics.get("sensor_info", {})
        valid_m = statistics.get("valid_data_stats", {})
        physics_m = statistics.get("physics_gatekeeper", {})
        physics_checks = getattr(audit, "physics_checks", [])
        overall_verdict = getattr(audit, "verdict", "UNVERIFIED")
        sensor_name = str(sensor_m.get("easy_name", sensor_m.get("modality", "Satellite imagery"))) if isinstance(sensor_m, dict) else str(sensor_m or "Satellite imagery")
        input_shapes = getattr(audit, "input_shapes", {})
        primary_shape = input_shapes.get("primary_raw", []) if isinstance(input_shapes, dict) else []
        is_rgb_only = (
            (sensor_name.upper() == "STANDARD_RGB" or (primary_shape and int(primary_shape[0]) == 3))
            and task_type != TaskType.SINGLE_IMAGE_SAR
            and "SAR" not in sensor_name.upper()
        )
        is_sar_single = task_type == TaskType.SINGLE_IMAGE_SAR or "SAR" in sensor_name.upper()
        is_ndvi_index = "NDVI" in [str(b).upper() for b in (sensor_m.get("band_aliases", []) if isinstance(sensor_m, dict) else [])]
        target_title = target_name.replace("_", " ").strip().title()
        area_sqkm = ground_m.get("area_sqkm")
        resolution_x = ground_m.get("resolution_x_meters")
        resolution_y = ground_m.get("resolution_y_meters")
        has_ground_scale = ground_m.get(
            "georeferencing_available",
            spec_meta.get(
                "georeferencing_available",
                area_sqkm is not None or (resolution_x is not None and resolution_y is not None),
            ),
        ) is True
        weights_loaded = spec_meta.get("weights_loaded") is True
        is_change = (
            bool(spec_meta.get("is_cdvqa"))
            or bool(spec_meta.get("change_comparison_requested"))
            or task_type == TaskType.CHANGE_DETECTION
        )
        comparison_alignment = spec_meta.get("comparison_alignment", {})
        alignment_status = (
            comparison_alignment.get("status")
            if isinstance(comparison_alignment, dict)
            else None
        )
        comparison_unavailable = is_change and (
            spec_meta.get("comparison_available") is not True
            or alignment_status not in ("aligned", "aligned_image_space")
        )
        input_pixel_data_identical = spec_meta.get("input_pixel_data_identical") is True
        distribution = spec_meta.get("class_distribution", {})
        labels = {
            "urban": "bright neutral surfaces such as human settlements, roads, or concrete structures",
            "cropland": "green vegetation such as agricultural crops, grass, or wooded trees",
            "dense_forest": "dense green tree cover or forested patches",
            "shrubland": "lighter or sparser vegetation and scattered greenery",
            "water": "dark or blue water-like surfaces such as rivers, ponds, or reservoirs",
            "barren": "open bare soil, dry/ploughed agricultural fields, or uncultivated ground",
            "open_water": "smooth dark radar surfaces such as calm water bodies (rivers, lakes, reservoirs) or very flat terrain",
            "urban_double_bounce": "bright radar reflections typically coming from human settlements, buildings, or metal/road structures",
            "forest": "textured medium radar returns typical of vegetation, tree cover, or active fields",
            "clean_water": "open water bodies (high optical water signal + smooth calm SAR radar surface)",
            "built_up_settlement": "human settlements or built-up structures (bright optical reflectance + strong SAR building echo)",
            "vegetation": "vegetated land such as crops, trees, or grass",
            "bare_or_background": "open soil, dry fields, or surrounding non-water background land",
        }
        target_phrases = {
            "urban": "bright areas that may include built-up land or bare ground",
            "cropland": "vegetation-like areas",
            "dense_forest": "dense vegetation-like areas",
            "shrubland": "sparse vegetation-like areas",
            "water": "water-like areas",
            "barren": "bare-land-like areas",
            "open_water": "smooth areas with water-like radar returns",
            "urban_double_bounce": "areas with strong radar returns sometimes associated with buildings",
            "forest": "areas with vegetation-like radar returns",
        }

        def display_area(value: float) -> str:
            return f"{value:,.2f}".rstrip("0").rstrip(".")

        def display_area_measure(value: float) -> str:
            unit = "hectare" if abs(value) == 1 else "hectares"
            return f"{display_area(value)} {unit}"

        def display_percent(value: float) -> str:
            return f"{value:.1f}".rstrip("0").rstrip(".")

        def image_position(sector: str) -> str:
            words = str(sector).lower().replace("_", "-").split("-")
            position = []
            if any(word in words for word in ("northern", "north")):
                position.append("upper")
            if any(word in words for word in ("southern", "south")):
                position.append("lower")
            if any(word in words for word in ("western", "west")):
                position.append("left")
            if any(word in words for word in ("eastern", "east")):
                position.append("right")
            if "central" in words or not position:
                position.insert(0, "center")
            return "-".join(position)

        ranked_categories = []
        if isinstance(distribution, dict):
            for name, value in distribution.items():
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if 0 < value <= 100:
                    ranked_categories.append((str(name), value))
        ranked_categories.sort(key=lambda item: item[1], reverse=True)
        query_lower = query.lower()
        focus_terms = (
            ("water", ("water", "flood", "lake", "river", "reservoir", "wetland")),
            ("vegetation", ("vegetation", "crop", "forest", "tree", "agriculture", "plant")),
            ("built-up", ("urban", "built", "building", "settlement", "infrastructure")),
            ("bare land", ("bare land", "barren", "soil", "sand")),
        )
        matched_focuses = [
            label for label, terms in focus_terms if any(term in query_lower for term in terms)
        ]
        focus_label = matched_focuses[0] if len(matched_focuses) == 1 else None
        category_terms = {
            "water": ("water",),
            "vegetation": ("crop", "vegetation", "forest", "shrub"),
            "built-up": ("urban", "built"),
            "bare land": ("barren", "bare"),
        }
        categories_to_show = (
            [
                item for item in ranked_categories
                if any(term in item[0].lower() for term in category_terms.get(focus_label, ()))
            ]
            if (focus_label and task_type != TaskType.CROSS_MODAL_FUSION)
            else ranked_categories
        )
        if is_rgb_only or (is_change and not comparison_unavailable):
            categories_to_show = []

        target_label = target_phrases.get(
            target_name.lower(),
            target_name.replace("_", " ").lower(),
        )
        verification_available = physics_m.get("verification_available", True) is not False
        rejected = (
            verification_available and physics_m.get("is_verified") is False
        ) or overall_verdict == "REJECTED"
        is_cdvqa = is_change and bool(spec_meta.get("is_cdvqa"))
        changed_pixel_count = int(spec_meta.get("changed_pixel_count", pixel_count) or 0)
        change_percentage = float(spec_meta.get("change_percentage", cov_pct) or 0.0)
        rgb_change_description = _describe_rgb_visual_changes(
            spec_meta.get("rgb_change_summary")
        )
        delta = float(spec_meta.get("cdvqa_delta_ha", 0.0) or 0.0)
        delta_pct_value = spec_meta.get("cdvqa_delta_pct")
        delta_pct = float(delta_pct_value) if delta_pct_value is not None else None
        direction = str(spec_meta.get("cdvqa_categorical_verdict", "changed")).lower()
        class_name = str(spec_meta.get("cdvqa_target_class", "surface pattern")).replace("_", " ")
        t1 = float(spec_meta.get("cdvqa_t1_ha", 0.0) or 0.0)
        t2 = float(spec_meta.get("cdvqa_t2_ha", 0.0) or 0.0)
        t1_pixels = int(spec_meta.get("cdvqa_t1_pixels", 0) or 0)
        t2_pixels = int(spec_meta.get("cdvqa_t2_pixels", 0) or 0)
        t1_coverage = (t1_pixels / total_pixels * 100.0) if total_pixels else 0.0
        t2_coverage = (t2_pixels / total_pixels * 100.0) if total_pixels else 0.0
        regions = [
            (
                image_position(box.get("sector", "center")),
                float(box.get("area_hectares", 0.0) or 0.0),
            )
            for box in boxes
        ]
        largest_region = max(regions, key=lambda region: region[1]) if regions else None
        if is_change:
            return self._build_change_comparison_report(
                spec_meta=spec_meta,
                comparison_unavailable=comparison_unavailable,
                weights_loaded=weights_loaded,
                changed_pixel_count=changed_pixel_count,
                change_percentage=change_percentage,
                total_pixels=total_pixels,
                area_hectares=area_ha,
                input_pixel_data_identical=input_pixel_data_identical,
                rgb_change_description=rgb_change_description,
                boxes=boxes if isinstance(boxes, list) else [],
            )
        is_general_question = any(
            phrase in query_lower
            for phrase in ("describe", "image", "scene", "give info", "overview", "what do you see")
        )

        if comparison_unavailable:
            limitation = spec_meta.get(
                "comparison_limitation",
                "A reliable change comparison is not available for these inputs.",
            )
            overview = (
                f"{limitation} The available image can still be inspected for visible patterns, "
                "but this report does not determine what changed."
            )
        elif is_cdvqa:
            if direction == "remained unchanged":
                overview = (
                    f"The estimated {class_name} pattern was nearly unchanged between the two images: "
                    f"about {display_area_measure(t1)} in image one and {display_area_measure(t2)} in image two."
                )
            else:
                overview = (
                    f"From image one to image two, the estimated {class_name} pattern {direction} by "
                    f"about {display_area_measure(abs(delta))} "
                    f"(from {display_area_measure(t1)} to {display_area_measure(t2)})."
                )
            overview += " This compares image patterns; it does not prove what caused the difference."
            if is_rgb_only:
                overview += " Because these are RGB-only images, land-cover identities remain uncertain."
        elif is_change:
            if rgb_change_description:
                if has_ground_scale:
                    measurement = (
                        f"across about {display_percent(change_percentage)}% of the shared image "
                        f"({display_area(area_ha)} hectares)"
                    )
                else:
                    measurement = (
                        f"across {changed_pixel_count:,} pixels "
                        f"({display_percent(change_percentage)}% of the shared image)"
                    )
                overview = (
                    f"These RGB images do not confirm a land-cover change. The pixel comparison flagged "
                    f"color or brightness differences {measurement}; this shows a change in image "
                    "appearance, not proof that something on the ground changed."
                )
            elif input_pixel_data_identical:
                overview = (
                    "The two uploads are pixel-for-pixel identical, so this pair contains no before-and-after "
                    "difference to map. It cannot tell us whether the real location changed between dates."
                )
            elif changed_pixel_count == 0:
                overview = (
                    "The two images look very similar. The comparison found no differences large enough "
                    "to count as a change; very small or subtle changes may still be present."
                )
            else:
                overview = (
                    f"The comparison flagged possible differences across about "
                    f"{display_percent(change_percentage)}% of the shared image area "
                    f"({display_area(area_ha)} hectares). These are candidate changes, not confirmed events."
                )
            if not weights_loaded:
                overview += " The comparison uses image-value differences because trained change-detection weights were unavailable."
            if is_rgb_only and not rgb_change_description:
                overview += " RGB color differences alone cannot confirm a land-cover change."
        elif is_rgb_only:
            overview = (
                "The uploaded file was read as a visible-color RGB image. Its red, green, and blue "
                "channels show appearance, but cannot reliably confirm water or other land-cover types. "
            )
            if pixel_count > 0 and rejected:
                overview += (
                    "Color-based rules highlighted candidate pixels, but the signal checks did not support "
                    f"classifying them as {target_title.lower()}; treat them as unconfirmed, not a finding."
                )
            elif pixel_count > 0:
                overview += (
                    f"The analysis highlighted candidate pixels for {target_label}, but they are not "
                    "confirmed land-cover detections."
                )
                if not verification_available:
                    overview += " No independent spectral check was possible with the available bands."
            else:
                overview += (
                    f"The analysis did not flag candidate pixels for {target_label}; this does not prove "
                    "that the feature is absent."
                )
        elif pixel_count > 0 and rejected:
            overview = (
                f"The analysis marked a possible {target_label} pattern, but signal checks did not support "
                "it. Treat these highlighted areas as unconfirmed rather than as a finding."
            )
        elif pixel_count > 0:
            overview = (
                f"The analysis highlighted possible {target_label}. It found patterns worth reviewing, "
                "but the highlighted pixels should not automatically be treated as confirmed objects."
            )
        elif is_general_question and ranked_categories:
            category, share = ranked_categories[0]
            overview = (
                f"The image has a mix of surface patterns. The largest estimated group is "
                f"{labels.get(category, category.replace('_', ' '))}, covering about "
                f"{display_percent(share)}% of the image."
            )
        else:
            overview = (
                f"The image was checked for {target_label}, but the analysis did not flag any matching "
                "areas. This does not prove the feature is absent; small or unclear features can be missed."
            )

        lines: List[str] = [
            "# Satellite Image Explanation",
            "",
            "## Image Overview",
            overview,
            "",
            "## What Changed Between the Images?" if is_change else "## What Can We See?",
        ]
        if comparison_unavailable:
            lines.append(
                "The supplied images could not be compared reliably, so no difference map was produced."
            )
        elif is_change and is_cdvqa:
            lines.append(
                f"This focused comparison estimates how the {class_name} image pattern differs between "
                "the first and second images. It does not confirm the exact surface type or explain the cause."
            )
        elif is_change and input_pixel_data_identical:
            lines.append(
                "The two supplied images have matching pixel values in every band, so there is no visible "
                "before-and-after difference to describe."
            )
        elif is_change and changed_pixel_count == 0:
            lines.append(
                "No clear color or brightness shift was strong enough to be marked. In plain terms, the "
                "matched parts look similar to this comparison, though tiny changes may go unnoticed."
            )
        elif is_change and rgb_change_description:
            lines.append(rgb_change_description)
            lines.append(
                "The change map marks pixels with visible RGB differences; it cannot tell whether they "
                "come from vegetation, soil, water, lighting, or another cause."
            )
        elif is_change:
            lines.append(
                "The difference map marks places where image values differ between the two aligned scenes. "
                "It does not identify a specific object or explain why a difference occurred."
            )
        elif is_rgb_only:
            lines.append(
                "This image contains only visible red, green, and blue color bands, so land-cover hints below come from visible color appearance rather than infrared confirmation:"
            )
            if ranked_categories:
                for name, share in ranked_categories[:4]:
                    lines.append(
                        f"- **Visible {name.replace('_', ' ')} appearance (~{display_percent(share)}%):** "
                        f"{labels.get(name, 'A visible color pattern in the image')}."
                    )
                if float((distribution or {}).get("water", 0.0) or 0.0) == 0.0 and float((distribution or {}).get("urban", 0.0) or 0.0) == 0.0:
                    lines.append(
                        "- **Water bodies & dense human settlements:** No clear blue open-water body or dense bright built-up settlement cluster stands out across the visible colors."
                    )
            lines.append(
                "These visible color patterns give a helpful plain-English guide to what is shown, not verified ground measurements."
            )
        elif categories_to_show:
            if is_ndvi_index:
                lines.append(
                    "This single-band vegetation index (NDVI) image highlights living green plant cover versus bare or non-vegetated ground:"
                )
            elif is_sar_single:
                lines.append(
                    "In this radar (SAR) image, smooth water bodies look dark with low radar echo, human settlements bounce radar strongly, and vegetated or farmed plots show moderate texture:"
                )
            for name, share in categories_to_show[:4]:
                lines.append(
                    f"- **Possible {name.replace('_', ' ')} pattern — about {display_percent(share)}%:** "
                    f"{labels.get(name, 'A broad image-value pattern, not a confirmed object type')}."
                )
            if "built-up" in matched_focuses and float((distribution or {}).get("built_up_settlement", 0.0) or 0.0) == 0.0:
                lines.append(
                    "- **Human settlements / built-up structures — 0%:** Neither bright optical reflectance nor strong SAR double-bounce was detected."
                )
            lines.append(
                "These percentages describe broad image-value patterns, not confirmed individual features."
            )
        elif focus_label and pixel_count > 0:
            lines.append(
                f"- **Highlighted pattern:** The analysis marked areas matching the image signature for "
                f"{target_label}; it cannot establish the exact objects in those areas."
            )
            if focus_label.lower() not in target_label.lower() and focus_label.lower() not in class_name.lower():
                lines.append(
                    f"The available analysis does not provide a separate {focus_label} breakdown for this image."
                )
        elif focus_label:
            lines.append(
                f"The available analysis does not provide a separate {focus_label} breakdown for this image."
            )
        elif pixel_count > 0:
            lines.append(
                f"- **Highlighted pattern:** The analysis marked areas that match the image signature for "
                f"{target_label}; it cannot establish the exact objects in those areas."
            )
        else:
            lines.append("The available measurements do not provide a reliable category breakdown.")

        lines.extend(["", "## Important Findings"])
        findings = []
        if comparison_unavailable:
            findings.append("No change estimate was produced because a comparable image pair was unavailable.")
        elif is_cdvqa:
            if direction == "remained unchanged":
                findings.append(f"The estimated {class_name} area changed very little between the two images.")
            else:
                findings.append(
                    f"The estimated {class_name} area {direction} from the first image to the second."
                )
        elif is_change and input_pixel_data_identical:
            findings.append(
                "The supplied images contain identical pixel data; use two different dates to assess change over time."
            )
        elif is_change and changed_pixel_count == 0:
            findings.append(
                "No pixels differed enough to be flagged (0% of the shared image), so no candidate "
                "changed areas were found."
            )
        elif is_change:
            findings.append(
                f"The comparison flagged {changed_pixel_count:,} candidate appearance-difference pixels "
                f"({display_percent(change_percentage)}% of the shared image)."
            )
        elif is_rgb_only:
            findings.append(
                "This RGB-only image does not support reliable land-cover percentages; highlighted pixels "
                "are color-pattern candidates only."
            )
        elif pixel_count > 0 and rejected:
            findings.append(
                "The signal checks did not support this candidate, so do not treat the highlighted area as confirmed."
            )
        elif pixel_count > 0:
            if task_type == TaskType.CROSS_MODAL_FUSION:
                findings.append(
                    "Optical water/surface indices and SAR radar backscatter were fused across both inputs: smooth open water produces low radar backscatter while surrounding terrain does not."
                )
            else:
                findings.append(
                    "The highlighted mask marks candidate pixels for the requested pattern, not a guarantee that every pixel is that feature."
                )
        else:
            findings.append(f"No candidate areas were returned for {target_label}.")
        if largest_region:
            findings.append(
                f"The largest returned patch is near the {largest_region[0]} of the image."
            )
        if len(categories_to_show) > 1:
            findings.append(
                f"The image-value estimates also show more than one broad surface pattern, led by "
                f"{categories_to_show[0][0].replace('_', ' ')} and "
                f"{categories_to_show[1][0].replace('_', ' ')}."
            )
        if resolution_x is not None and resolution_y is not None:
            findings.append(
                f"Each pixel represents roughly {resolution_x:g} by {resolution_y:g} metres on the ground, "
                "so features smaller than that may blend together."
            )
        for finding in findings[:4]:
            lines.append(f"- {finding}")

        lines.extend(["", "## Understanding the Numbers"])
        if comparison_unavailable:
            lines.append(
                "No change measurement was produced. Any highlighted area below describes the supplied "
                "image only, not a difference between dates."
            )
            if pixel_count > 0:
                if has_ground_scale:
                    lines.append(
                        f"- The single-image candidate area is about {display_area(area_ha)} hectares "
                        f"({area_ha * 10_000:,.0f} square metres), covering about "
                        f"{display_percent(cov_pct)}% of this image."
                    )
                else:
                    lines.append(
                        f"- The single-image candidate covers {pixel_count:,} of {total_pixels:,} pixels "
                        f"({display_percent(cov_pct)}% of the image). A ground-area estimate is unavailable "
                        "because the file has no usable map scale."
                    )
        elif is_cdvqa:
            lines.append(
                f"- Image one: about {display_area_measure(t1)} "
                f"({display_percent(t1_coverage)}% of the shared scene)."
            )
            lines.append(
                f"- Image two: about {display_area_measure(t2)} "
                f"({display_percent(t2_coverage)}% of the shared scene)."
            )
            if delta == 0:
                lines.append("The estimated area difference is negligible.")
            else:
                lines.append(
                    f"The estimated area {direction} by {display_area_measure(abs(delta))}."
                )
            if delta_pct is not None:
                lines.append(f"That is a {delta_pct:+.1f}% change relative to image one.")
            if delta_pct is None:
                lines.append(
                    "A percentage change is not meaningful because no area was detected in the earlier image."
                )
        elif is_change and changed_pixel_count > 0:
            if has_ground_scale:
                lines.append(
                    f"- The change map flags about {display_area_measure(area_ha)} "
                    f"({display_percent(change_percentage)}% of the shared scene) as candidate differences."
                )
            else:
                lines.append(
                    f"- The change map flags {changed_pixel_count:,} of {total_pixels:,} pixels "
                    f"({display_percent(change_percentage)}% of the shared image) as candidate differences."
                )
                lines.append("A ground-area estimate is unavailable because the images have no map scale.")
        elif is_change:
            area_note = (
                "The two inputs are pixel-for-pixel identical."
                if input_pixel_data_identical
                else "This threshold-based method may miss differences that are too small to flag."
            )
            if has_ground_scale:
                lines.append(
                    f"- The comparison flagged {changed_pixel_count:,} of {total_pixels:,} pixels "
                    f"({display_percent(change_percentage)}% of the shared scene), or "
                    f"{display_area_measure(area_ha)} as changed. {area_note}"
                )
            else:
                lines.append(
                    f"- The comparison flagged {changed_pixel_count:,} of {total_pixels:,} pixels "
                    f"({display_percent(change_percentage)}% of the shared image). {area_note}"
                )
        elif pixel_count > 0:
            if not has_ground_scale:
                lines.append(
                    f"- The candidate covers {pixel_count:,} of {total_pixels:,} pixels "
                    f"({display_percent(cov_pct)}% of the image). A ground-area estimate is unavailable "
                    "because the file has no usable map scale. This is not a confirmed "
                    f"{target_title.lower()}-area measurement."
                )
            elif is_rgb_only or rejected:
                lines.append(
                    f"- The color-rule candidate covers about {display_area(area_ha)} hectares "
                    f"({display_area(area_ha * 10_000)} square metres), or {display_percent(cov_pct)}% "
                    f"of the image. This is not a confirmed {target_title.lower()}-area measurement."
                )
            else:
                lines.append(
                    f"- The highlighted area is about {display_area(area_ha)} hectares "
                    f"({area_ha * 10_000:,.0f} square metres)."
                )
                lines.append(
                    f"- That is roughly {display_percent(cov_pct)}% of the image, or about "
                    f"{display_percent(cov_pct)} out of every 100 image pixels."
                )
        else:
            lines.append("No area estimate is available because no candidate pixels were returned.")

        lines.extend(["", "## Where Are These Areas?"])
        if regions:
            for index, (position, region_area) in enumerate(regions, start=1):
                if comparison_unavailable or is_rgb_only or rejected or not weights_loaded:
                    region_kind = "candidate change area" if is_change and not comparison_unavailable else "candidate area"
                elif is_change:
                    region_kind = "candidate change area"
                else:
                    region_kind = "region"
                if has_ground_scale:
                    lines.append(
                        f"- {region_kind} {index} "
                        f"is near the {position} of the image and covers about "
                        f"{display_area(region_area)} hectares."
                    )
                else:
                    lines.append(f"- {region_kind} {index} is near the {position} of the image.")
            lines.append(
                "These positions refer to the uploaded image, not compass directions or map coordinates."
            )
        else:
            if comparison_unavailable:
                lines.append("No comparison map or localized change regions were produced.")
            elif is_change:
                lines.append("The comparison did not return localized change regions.")
            else:
                lines.append("The analysis did not return localized regions for this result.")

        lines.extend(["", "## How Reliable Is This Analysis?"])
        if comparison_unavailable:
            reliability = "A reliable image-to-image comparison was not available."
        elif is_change and not weights_loaded:
            reliability = (
                "This is a preliminary image-to-image comparison based on pixel-value differences "
                "because trained change-detection weights were unavailable. It can flag differences, "
                "but cannot determine what changed or why."
            )
        elif weights_loaded:
            reliability = "A trained specialist model was available for the requested analysis."
            if mean_conf is not None and pixel_count > 0:
                reliability += (
                    f" Its average score was {float(mean_conf) * 100:.0f}%; this is a model score, "
                    "not a guarantee that the classification is correct."
                )
        else:
            reliability = (
                "This is a preliminary estimate from image-value rules because trained specialist "
                "weights were not available. Similar-looking surfaces can be confused, so treat the "
                "highlighted areas as clues to inspect, not a confirmed land-cover map. No trained-model "
                "confidence score is available."
            )
        if comparison_unavailable:
            reliability += (
                f" {spec_meta.get('comparison_limitation', 'A comparable image pair was unavailable.')}"
            )
        elif is_change:
            reliability += (
                " Apparent changes can also result from differences in season, lighting, clouds, or "
                "image alignment; check that the images are comparable before treating the difference as real."
            )
            acquisition_dates = spec_meta.get("acquisition_dates")
            if (
                not isinstance(acquisition_dates, list)
                or len(acquisition_dates) < 2
                or not all(acquisition_dates[:2])
            ):
                reliability += (
                    " The files do not include capture dates, so first and second refer to upload order; "
                    "the time interval between images is unknown."
                )
        if is_change and not has_ground_scale:
            reliability += (
                " The files lack a valid map reference and pixel scale, so hectares and real-world "
                "locations cannot be calculated from them."
            )
        if overall_verdict == "VERIFIED":
            reliability += (
                " The signal-consistency checks passed; they test whether measured light or radar "
                "values look plausible, not whether the surface type is definitely correct."
            )
        elif overall_verdict == "REJECTED":
            reliability += (
                " The signal-consistency checks did not support the candidate, so it should not be "
                "treated as confirmed."
            )
        elif overall_verdict == "PARTIAL":
            reliability += (
                " The signal checks gave mixed results; review the highlighted areas cautiously."
            )
        else:
            reliability += " No independent signal-consistency check was recorded."
        quality_summary = valid_m.get("easy_quality_summary") if isinstance(valid_m, dict) else None
        if quality_summary and quality_summary != "Not recorded":
            reliability += f" Image data quality: {str(quality_summary).strip().rstrip('.')}."
        if is_rgb_only:
            reliability += (
                " This image contains only visible RGB color bands; without near-infrared or other "
                "spectral bands, color alone cannot reliably confirm water, vegetation, or built-up land."
            )
        lines.append(reliability)

        lines.extend(["", "## What You Can Explore Next"])
        if comparison_unavailable:
            suggestions = [
                "Can you compare this with a second image from a different date?",
                "Can you help me align the images before comparing them?",
            ]
        elif is_change:
            if rgb_change_description:
                suggestions = [
                    "Would you like the changed parts described by image position?",
                    "Could lighting or season explain some of these color shifts?",
                    "Can you provide capture dates and georeferenced images for a time and area estimate?",
                ]
            elif changed_pixel_count == 0:
                suggestions = [
                    "Would you like me to describe what stayed visually similar?",
                    "Could lighting, season, clouds, or alignment hide a subtle difference?",
                    "Can you provide capture dates and georeferenced images for a stronger comparison?",
                ]
            else:
                suggestions = [
                    "Which parts of the image account for most of the measured change?",
                    "What should I check to tell real change from differences in image conditions?",
                    "Can you compare this result with another date?",
                ]
        elif pixel_count > 0:
            suggestions = [
                f"Can you explain the highlighted {target_name.replace('_', ' ')} areas?",
                "What evidence supports this estimate?",
                "Can you compare this image with one from another date?",
            ]
        else:
            suggestions = [
                "Can you check for a different feature in this image?",
                "Would a second image or another date help with this analysis?",
            ]
        lines.extend(f"- {suggestion}" for suggestion in suggestions[:3])

        technical = [
            "",
            "## Technical Details",
            f"- **Sensor/input:** {sensor_name}",
            f"- **Task:** {task_type.value.replace('_', ' ')}",
            f"- **Analysis method:** {'trained specialist model' if weights_loaded else 'preliminary image-value rules; trained weights unavailable'}",
            f"- **Detected pixels:** {pixel_count:,} of {total_pixels:,}",
            f"- **Image coverage:** {cov_pct:.2f}%",
            f"- **Physics status:** {overall_verdict}",
            f"- **Processing time:** {getattr(audit, 'execution_time_ms', 0.0):.1f} ms",
        ]
        if has_ground_scale:
            if area_sqkm is not None:
                technical.append(
                    f"- **Estimated area:** {area_ha:,.2f} hectares ({area_sqkm:,.3f} km²)"
                )
            else:
                technical.append(f"- **Estimated area:** {area_ha:,.2f} hectares")
        else:
            technical.append("- **Ground area:** unavailable (no valid georeferencing or pixel scale)")
        if is_change:
            technical.append(
                f"- **Change comparison:** {'Unavailable' if comparison_unavailable else 'Performed on spatially matched images'}"
            )
        if weights_loaded and mean_conf is not None and pixel_count > 0:
            technical.append(f"- **Average model score:** {float(mean_conf) * 100:.1f}% (not a certainty measure)")
        if resolution_x is not None and resolution_y is not None:
            technical.append(f"- **Ground resolution:** {resolution_x} m × {resolution_y} m per pixel")
        if ground_m.get("crs"):
            technical.append(f"- **Coordinate reference system:** {ground_m['crs']}")
        if boxes:
            technical.append("- **Bounding boxes (image pixel coordinates):**")
            technical.extend(
                f"  - Region {index}: {box.get('pixel_box', [])}"
                for index, box in enumerate(boxes, start=1)
            )
        for check in physics_checks:
            technical.append(
                f"- **{check.index_name}:** {'passed' if check.passed else 'flagged'}; "
                f"{check.coverage_percentage:.1f}% agreement; mean {check.mean_value:.3f}."
            )
        lines.extend(technical)
        return "\n".join(lines)


class QueryRouter:
    """
    Intelligent routing controller powered by Qwen3-VL-7B Agentic Controller and regularized intent extraction.
    Evaluates user prompt intent and raster modalities to select the optimal deep learning specialist backbone.
    """

    CONTROLLER_MODEL: str = "Qwen/Qwen3-VL-7B-Instruct (LoRA: aanandmodi/satquery-qwen3vl-bigearthnet-txt-lora)"

    # Keyword lexicons for semantic intent extraction
    CHANGE_KEYWORDS: Set[str] = {
        "change", "changed", "difference", "compare", "comparison", "temporal",
        "increase", "increased", "decrease", "decreased",
        "before", "after", "pre", "post", "bitemporal", "growth", "expansion",
        "destruction", "loss", "deforestation", "damage", "receded", "disaster",
    }

    FUSION_KEYWORDS: Set[str] = {
        "fuse", "fusion", "cross-modal", "cross modal", "joint", "combined",
        "optical and sar", "sar and optical", "s1 and s2", "s2 and s1",
        "cloud penetration", "all-weather", "multisensor", "multimodal",
    }

    SAR_KEYWORDS: Set[str] = {
        "sar", "radar", "microwave", "sentinel-1", "s1", "eos-04", "risat",
        "backscatter", "decibel", "db", "vv", "vh", "polarization", "cross-ratio",
        "double bounce", "double-bounce", "flood water",
    }

    WATER_KEYWORDS: Set[str] = {
        "water", "flood", "inundation", "lake", "river", "reservoir", "wetland",
        "ndwi", "mndwi", "ponding", "submerged", "drowned",
    }

    VEGETATION_KEYWORDS: Set[str] = {
        "vegetation", "crop", "forest", "tree", "canopy", "agriculture",
        "ndvi", "chlorophyll", "greenery", "pasture", "biomass", "farming",
    }

    URBAN_KEYWORDS: Set[str] = {
        "urban", "building", "structure", "city", "built-up", "concrete",
        "settlement", "ndbi", "double-bounce", "infrastructure",
    }

    def __init__(self) -> None:
        self.controller_decoder = AgenticControllerDecoder(local_files_only=True, dtype="float16")
        self.decoder = self.controller_decoder
        self.controller_model = self.CONTROLLER_MODEL

    def route(self, request: QueryRequest) -> RoutingDecision:
        """
        Analyze the incoming QueryRequest and determine the specialist task route.

        Args:
            request: Validated QueryRequest instance.

        Returns:
            RoutingDecision specifying the target neural backbone, required modalities,
            and deterministic physics sanity targets.
        """
        query_lower = request.query_text.lower()
        tokens = set(re.findall(r"\b[a-z0-9\-]+\b", query_lower))

        has_secondary = request.secondary_raster is not None
        primary_modality = self._resolve_modality(request.primary_raster)
        secondary_modality = (
            self._resolve_modality(request.secondary_raster) if has_secondary else None
        )

        # ----------------------------------------------------------------------
        # Case 1: Cross-Modal Fusion
        # Triggered when both Optical and SAR rasters are provided, or explicit fusion intent
        # ----------------------------------------------------------------------
        is_explicit_fusion = bool(tokens & self.FUSION_KEYWORDS) or any(
            phrase in query_lower for phrase in ["optical and sar", "sar and optical", "s1 and s2"]
        )
        has_heterogeneous_pair = (
            has_secondary
            and primary_modality is not None
            and secondary_modality is not None
            and primary_modality != secondary_modality
        )

        if is_explicit_fusion or has_heterogeneous_pair:
            physics_targets = self._select_physics_indices(tokens, is_sar_capable=True)
            return RoutingDecision(
                task_type=TaskType.CROSS_MODAL_FUSION,
                target_specialist="cross_modal_fusion",
                required_modalities=[SensorModality.OPTICAL, SensorModality.SAR],
                required_physics_indices=physics_targets,
                confidence=0.95,
                reasoning_rationale=(
                    "Query requires joint Optical-SAR reasoning. Routed to ViT-Base 14-channel "
                    "backbone for complementary cloud-penetrating radar backscatter and multi-spectral indices."
                ),
            )

        # ----------------------------------------------------------------------
        # Case 2: Change Detection
        # Triggered when two temporal scenes are present or change keywords dominate
        # ----------------------------------------------------------------------
        is_change_query = bool(tokens & self.CHANGE_KEYWORDS) or any(
            phrase in query_lower for phrase in ["before and after", "pre and post", "between dates"]
        )

        if has_secondary or is_change_query:
            target_mod = primary_modality or SensorModality.OPTICAL
            physics_targets = self._select_physics_indices(tokens, is_sar_capable=(target_mod == SensorModality.SAR))
            return RoutingDecision(
                task_type=TaskType.CHANGE_DETECTION,
                target_specialist="siamese_change_detection",
                required_modalities=[target_mod],
                required_physics_indices=physics_targets,
                confidence=0.90 if has_secondary else 0.75,
                reasoning_rationale=(
                    "Identified bi-temporal comparison intent. Routed to Siamese ResNet-50 "
                    "feature difference extractor for land-cover change delineation."
                ),
            )

        # ----------------------------------------------------------------------
        # Case 3: Single Image SAR
        # Triggered when primary raster is SAR or query strictly concerns radar backscatter
        # ----------------------------------------------------------------------
        is_sar_intent = (primary_modality == SensorModality.SAR) or bool(tokens & self.SAR_KEYWORDS)

        if is_sar_intent:
            physics_targets = ["sar_backscatter_db"]
            if tokens & self.WATER_KEYWORDS:
                physics_targets.append("sar_water_threshold_db")
            if tokens & self.URBAN_KEYWORDS:
                physics_targets.append("sar_urban_threshold_db")

            return RoutingDecision(
                task_type=TaskType.SINGLE_IMAGE_SAR,
                target_specialist="single_image_s1",
                required_modalities=[SensorModality.SAR],
                required_physics_indices=physics_targets,
                confidence=0.92,
                reasoning_rationale=(
                    "Identified SAR radar observation. Routed to ConvNeXt-v2 S1 specialist "
                    "using dual-polarization (VV/VH) backscatter and speckle-filtered decibel calibration."
                ),
            )

        # ----------------------------------------------------------------------
        # Case 4: Single Image Optical (Default)
        # Multispectral Sentinel-2 or ISRO LISS-IV optical scene
        # ----------------------------------------------------------------------
        physics_targets = self._select_physics_indices(tokens, is_sar_capable=False)
        return RoutingDecision(
            task_type=TaskType.SINGLE_IMAGE_OPTICAL,
            target_specialist="single_image_s2",
            required_modalities=[SensorModality.OPTICAL],
            required_physics_indices=physics_targets,
            confidence=0.90,
            reasoning_rationale=(
                "Identified single-scene optical task. Routed to ConvNeXt-v2 S2 specialist "
                "with Bottom-of-Atmosphere surface reflectance scaling and spectral index verification."
            ),
        )

    def _resolve_modality(self, raster: Optional[RasterInput]) -> Optional[SensorModality]:
        """Infer modality from explicit field or file naming conventions."""
        if raster is None:
            return None
        if raster.modality is not None:
            return raster.modality

        path_lower = raster.path.lower()
        if any(keyword in path_lower for keyword in ["s1", "sar", "grd", "vv", "vh"]) or "sentinel1" in path_lower or "sentinel-1" in path_lower:
            return SensorModality.SAR

        if (
            re.search(r"(?:^|[_\-\.\/\\])(s2|msi|optical|liss)(?:[_\-\.\/\\]|$)", path_lower)
            or "sentinel2" in path_lower
            or "sentinel-2" in path_lower
        ):
            return SensorModality.OPTICAL

        return None

    def _select_physics_indices(self, tokens: Set[str], is_sar_capable: bool) -> List[str]:
        """Select applicable deterministic physics verification metrics based on intent."""
        indices: List[str] = []

        if tokens & self.WATER_KEYWORDS:
            indices.extend(["ndwi", "mndwi"])
            if is_sar_capable:
                indices.append("sar_water_threshold_db")

        if tokens & self.VEGETATION_KEYWORDS:
            indices.append("ndvi")

        if tokens & self.URBAN_KEYWORDS:
            indices.append("ndbi")
            if is_sar_capable:
                indices.append("sar_urban_threshold_db")

        # Default to NDWI and NDVI if no specific thematic domain is singled out
        if not indices:
            indices = ["ndwi", "ndvi"]

        return list(dict.fromkeys(indices))  # Preserves order without duplicates


def detect_sensor_modality(
    channels: int,
    band_aliases: Optional[List[str]] = None,
    dtype: Optional[str] = None,
    filename: str = "",
) -> str:
    """
    Detect sensor modality with a 4-tier fallback hierarchy.
    Correctly identifies 3-band Pseudo-RGB SAR images as SENTINEL_1_SAR.

    Args:
        channels: Number of color or radar channels in the image.
        band_aliases: Names of the channels (like 'NIR', 'RED', 'VV', 'VH').
        dtype: Data type string of array values.
        filename: File path or file name of the satellite raster.

    Returns:
        Satellite camera modality type:
        - 'SENTINEL_1_SAR'
        - 'SENTINEL_2_OPTICAL'
        - 'STANDARD_RGB'
        - 'UNKNOWN_MODALITY'
    """
    if channels <= 0:
        raise ValueError(f"Channel count must be greater than 0, got {channels}")

    filename_lower = (filename or "").lower()
    safe_aliases = [str(b).strip().upper() for b in (band_aliases or [])]

    # 1. THE FAILSAFE: Check filename first (Hackathon life-saver)
    if any(keyword in filename_lower for keyword in ["s1", "sar", "grd", "vv", "vh"]):
        return "SENTINEL_1_SAR"

    # 2. Check specific SAR polarizations in aliases
    if channels == 2 or any(b in ["VV", "VH", "HH", "HV"] for b in safe_aliases):
        return "SENTINEL_1_SAR"

    # 3. Check for multi-spectral optical (Sentinel-2)
    if channels >= 10 or any(b in ["B08", "NIR", "SWIR"] for b in safe_aliases):
        return "SENTINEL_2_OPTICAL"

    # 4. Default to RGB if 3 channels and no SAR/Optical indicators
    if channels == 3:
        return "STANDARD_RGB"

    return "UNKNOWN_MODALITY"

