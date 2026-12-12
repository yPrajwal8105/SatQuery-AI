import base64
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

import cv2
import numpy as np
from PIL import Image

from satquery_core.src.controller.router import AgenticControllerDecoder, QueryRouter
from satquery_core.src.controller.schemas import QueryRequest, RasterInput, TaskType
from satquery_core.src.engine import SatQueryEngine
from satquery_core.src.export.report_generator import ReportGenerator
from satquery_core.src.physics.indices import verify_detection_physics
from satquery_core.src.export.visualizer import ArtifactVisualizer
from satquery_core.src.ingestion.geotiff_loader import GeoTIFFData, GeoTIFFLoader
from satquery_core.src.specialists.change_detection import ChangeDetectionSpecialist
from satquery_core.src.specialists.single_image import SingleImageSpecialist


class DetailedReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.audit = SimpleNamespace(
            specialist_model="test-specialist",
            verdict="VERIFIED",
            physics_checks=[],
            execution_time_ms=12.5,
        )

    def test_visual_caption_prompt_excludes_measurements_and_land_cover_claims(self) -> None:
        prompt = SatQueryEngine._build_multimodal_scene_prompt(
            TaskType.SINGLE_IMAGE_OPTICAL
        ).lower()

        self.assertIn("dominant colors and textures", prompt)
        self.assertIn("where the main patterns appear", prompt)
        self.assertIn("be specific to this image", prompt)
        self.assertIn("do not infer land-cover types from color alone", prompt)
        self.assertIn("do not include numbers, measurements", prompt)
        self.assertIn("return only the visual description", prompt)

    def test_single_image_without_map_scale_reports_pixel_coverage_not_hectares(self) -> None:
        decoder = object.__new__(AgenticControllerDecoder)
        report = decoder.synthesize_vlm_answer(
            query="Describe this image.",
            task_type=TaskType.SINGLE_IMAGE_OPTICAL,
            statistics={
                "specialist_metadata": {
                    "target_class": "barren",
                    "georeferencing_available": False,
                },
                "detected_pixel_count": 472,
                "total_pixels": 1000,
                "area_hectares": 0.0,
                "coverage_percentage": 47.2,
                "ground_metrics": {"georeferencing_available": False},
                "sensor_info": {"easy_name": "STANDARD_RGB"},
                "valid_data_stats": {},
                "physics_gatekeeper": {},
                "bounding_boxes": [],
            },
            audit=SimpleNamespace(
                physics_checks=[],
                verdict="UNVERIFIED",
                execution_time_ms=12.5,
                input_shapes={"primary_raw": [3, 32, 32]},
            ),
        ).split("## Technical Details", 1)[0]

        self.assertIn("472 of 1,000 pixels (47.2% of the image)", report)
        self.assertIn("ground-area estimate is unavailable", report)
        self.assertNotIn("hectares", report)
        self.assertNotIn("square metres", report)

    def test_vlm_preview_preserves_uint8_rgb_brightness(self) -> None:
        rgb = np.zeros((3, 5, 6), dtype=np.uint8)
        rgb[0] = 128
        rgb[1] = 192
        rgb[2] = 255

        preview = np.asarray(SatQueryEngine._prepare_vlm_image(rgb))
        loaded_preview = np.asarray(
            SatQueryEngine._prepare_vlm_image(rgb.astype(np.float32), source_dtype="uint8")
        )
        expected = np.broadcast_to([128, 192, 255], (5, 6, 3))

        np.testing.assert_array_equal(preview, expected)
        np.testing.assert_array_equal(loaded_preview, expected)

    def test_geotiff_loader_records_capture_date_and_real_georeferencing(self) -> None:
        profile = {}
        GeoTIFFLoader._record_source_metadata(
            profile,
            source_crs="EPSG:4326",
            transform=(0.01, 0.0, 80.0, 0.0, -0.01, 17.0),
            tags={"DATE_ACQUIRED": "2024-06-18"},
        )

        self.assertTrue(profile["has_georeferencing"])
        self.assertEqual(profile["acquisition_datetime"], "2024-06-18")

        GeoTIFFLoader._record_source_metadata(
            profile,
            source_crs=None,
            transform=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            tags={},
        )
        self.assertFalse(profile["has_georeferencing"])
        self.assertIsNone(profile["acquisition_datetime"])

    def test_rgb_change_summary_measures_channel_and_quadrant_shifts(self) -> None:
        before = SimpleNamespace(
            count=3,
            array=np.zeros((3, 4, 4), dtype=np.uint8),
            metadata={"dtype": "uint8"},
        )
        after_array = np.zeros((3, 4, 4), dtype=np.uint8)
        after_array[0, :2, :2] = 20
        after_array[1] = 10
        after = SimpleNamespace(count=3, array=after_array, metadata={"dtype": "uint8"})

        summary = SatQueryEngine._summarize_rgb_changes(
            before,
            after,
            np.ones((4, 4), dtype=bool),
        )

        self.assertIsNotNone(summary)
        self.assertEqual(summary["mean_rgb_delta"], [5.0, 10.0, 0.0])
        self.assertEqual(summary["regions"][0]["position"], "upper-left")
        self.assertEqual(summary["regions"][0]["mean_rgb_delta"], [20.0, 10.0, 0.0])

    def test_structured_report_is_plain_language_and_keeps_raw_details_separate(self) -> None:
        decoder = object.__new__(AgenticControllerDecoder)
        report = decoder.synthesize_vlm_answer(
            query="Give info of this image",
            task_type=TaskType.SINGLE_IMAGE_OPTICAL,
            statistics={
                "specialist_metadata": {
                    "target_class": "water",
                    "weights_loaded": False,
                    "class_distribution": {"water": 60.0, "urban": 25.0, "barren": 15.0},
                },
                "detected_pixel_count": 120,
                "total_pixels": 1000,
                "area_hectares": 1.2,
                "coverage_percentage": 12.0,
                "ground_metrics": {"resolution_x_meters": 10, "resolution_y_meters": 10},
                "sensor_info": {},
                "valid_data_stats": {},
                "physics_gatekeeper": {"is_verified": True},
                "bounding_boxes": [{
                    "sector": "Central-Eastern",
                    "pixel_box": [175, 9, 506, 491],
                    "area_hectares": 1.2,
                    "confidence": 90,
                }],
            },
            audit=self.audit,
        )
        main_report = report.split("## Technical Details", 1)[0]

        self.assertIn("## Image Overview", main_report)
        self.assertIn("## What Can We See?", main_report)
        self.assertIn("## Important Findings", main_report)
        self.assertIn("## Understanding the Numbers", main_report)
        self.assertIn("## Where Are These Areas?", main_report)
        self.assertIn("## How Reliable Is This Analysis?", main_report)
        self.assertIn("## What You Can Explore Next", main_report)
        self.assertIn("12% of the image", main_report)
        self.assertIn("center-right", main_report)
        self.assertNotIn("[175, 9, 506, 491]", main_report)
        self.assertIn("[175, 9, 506, 491]", report)
        self.assertNotIn("confidence 90", report)

    def test_targeted_report_omits_unrelated_category_patterns(self) -> None:
        decoder = object.__new__(AgenticControllerDecoder)
        report = decoder.synthesize_vlm_answer(
            query="Find water",
            task_type=TaskType.SINGLE_IMAGE_OPTICAL,
            statistics={
                "specialist_metadata": {
                    "target_class": "water",
                    "class_distribution": {"water": 60.0, "urban": 25.0, "barren": 15.0},
                },
                "detected_pixel_count": 120,
                "total_pixels": 1000,
                "area_hectares": 1.2,
                "coverage_percentage": 12.0,
                "ground_metrics": {},
                "sensor_info": {},
                "valid_data_stats": {},
                "physics_gatekeeper": {},
                "bounding_boxes": [],
            },
            audit=self.audit,
        )

        self.assertIn("Possible water pattern — about 60%", report)
        self.assertNotIn("Possible urban pattern", report)
        self.assertNotIn("Possible barren pattern", report)

    def test_visual_caption_is_separate_and_cannot_override_report_metrics(self) -> None:
        report = "# Satellite Image Explanation\n\n## Image Overview\nOverview text.\n\n## What Can We See?\nContent."
        captioned = SatQueryEngine._insert_visual_description(
            report,
            "The image has a dark blue background with a bright cyan shape near the center.",
        )
        comparison_captioned = SatQueryEngine._insert_visual_description(
            report,
            "The two images look nearly identical, with no clear visible differences.",
            heading="What looks different between the images",
        )
        rejected = SatQueryEngine._insert_visual_description(
            report,
            "The highlighted area is 999 hectares.",
        )

        self.assertIn("### What the image visually looks like", captioned)
        self.assertIn("bright cyan shape", captioned)
        self.assertIn("### What looks different between the images", comparison_captioned)
        self.assertEqual(rejected, report)

    def test_comparison_vlm_receives_both_images(self) -> None:
        engine = object.__new__(SatQueryEngine)
        engine.router = SimpleNamespace(decoder=SimpleNamespace(last_report_model=""))
        images = [Image.new("RGB", (4, 4)), Image.new("RGB", (4, 4))]
        prompt = SatQueryEngine._build_visual_comparison_prompt()

        with patch.object(engine, "_query_ollama", return_value="No clear visual differences.") as query:
            answer = engine.query_vlm(images, query=prompt)

        self.assertEqual(answer, "No clear visual differences.")
        self.assertEqual(query.call_args.kwargs["images"], images)
        prompt = prompt.lower()
        self.assertIn("do not assume they show the same place", prompt)
        self.assertIn("do not assume", prompt)
        self.assertIn("describe visible colors and patterns in each image separately", prompt)

    def test_change_report_does_not_claim_a_result_without_a_comparable_pair(self) -> None:
        decoder = object.__new__(AgenticControllerDecoder)
        report = decoder.synthesize_vlm_answer(
            query="Has the built-up area increased?",
            task_type=TaskType.SINGLE_IMAGE_OPTICAL,
            statistics={
                "specialist_metadata": {
                    "target_class": "urban",
                    "change_comparison_requested": True,
                    "comparison_available": False,
                    "comparison_limitation": "A second image is required for a change comparison.",
                },
                "detected_pixel_count": 0,
                "total_pixels": 1000,
                "area_hectares": 0.0,
                "coverage_percentage": 0.0,
                "ground_metrics": {},
                "sensor_info": "SENTINEL_2_OPTICAL",
                "valid_data_stats": {},
                "physics_gatekeeper": {},
                "bounding_boxes": [],
            },
            audit=self.audit,
        )

        self.assertIn("cannot be identified as changes to the same place", report)
        self.assertIn("No affected-pixel count, percentage, or area is reported", report)
        self.assertIn("## 1. Comparison Overview", report)
        self.assertIn("## 6. Final Takeaway", report)
        self.assertNotIn("measured increase", report.lower())

    def test_unaligned_rgb_report_describes_image_relative_tone_differences(self) -> None:
        decoder = object.__new__(AgenticControllerDecoder)
        report = decoder.synthesize_vlm_answer(
            query="What changed between these two images?",
            task_type=TaskType.CHANGE_DETECTION,
            statistics={
                "specialist_metadata": {
                    "target_class": "land_cover_change",
                    "weights_loaded": False,
                    "change_comparison_requested": True,
                    "comparison_available": False,
                    "comparison_alignment": {
                        "status": "failed",
                        "method": "feature_based_affine",
                    },
                    "acquisition_dates": [None, None],
                    "image_appearance_summaries": [
                        {
                            "description": "green-toned patches and tan/brown areas.",
                            "largest_dark_green_patches": [
                                {"position": "lower-right"},
                                {"position": "lower-left"},
                                {"position": "upper-center"},
                            ],
                            "regions": [
                                {
                                    "position": "upper-right",
                                    "green_tone_percentage": 4.7,
                                    "tan_brown_tone_percentage": 87.0,
                                },
                            ],
                        },
                        {
                            "description": "green-toned patches and tan/brown areas.",
                            "largest_dark_green_patches": [
                                {"position": "upper-left"},
                                {"position": "lower-left"},
                                {"position": "lower-right"},
                            ],
                            "regions": [
                                {
                                    "position": "upper-right",
                                    "green_tone_percentage": 17.1,
                                    "tan_brown_tone_percentage": 68.7,
                                },
                            ],
                        },
                    ],
                },
                "detected_pixel_count": 0,
                "total_pixels": 0,
                "area_hectares": 0.0,
                "coverage_percentage": 0.0,
                "ground_metrics": {"georeferencing_available": False},
                "sensor_info": "STANDARD_RGB",
                "valid_data_stats": {},
                "physics_gatekeeper": {},
                "bounding_boxes": [],
            },
            audit=SimpleNamespace(
                physics_checks=[],
                verdict="UNVERIFIED",
                execution_time_ms=12.5,
                input_shapes={"primary_raw": [3, 512, 512]},
            ),
        )

        self.assertIn(
            "lower right, lower left, upper center in Image 1 and near upper left, lower left, lower right in Image 2",
            report,
        )
        self.assertIn("Green-toned color is about 4.7% in Image 1 and 17.1% in Image 2", report)
        self.assertIn("screen quadrant in each upload", report)
        self.assertIn("not vegetation or land-cover measurements", report)
        self.assertIn("cannot be reliably interpreted as changes to the same ground region", report)
        self.assertNotIn("hectares", report.lower())
        self.assertNotIn("changed pixels", report.lower())

    def test_change_report_explains_when_no_difference_pixels_are_flagged(self) -> None:
        decoder = object.__new__(AgenticControllerDecoder)
        report = decoder.synthesize_vlm_answer(
            query="What changed between these two dates?",
            task_type=TaskType.CHANGE_DETECTION,
            statistics={
                "specialist_metadata": {
                    "target_class": "land_cover_change",
                    "weights_loaded": False,
                    "change_comparison_requested": True,
                    "comparison_available": True,
                    "comparison_alignment": {
                        "status": "aligned",
                        "method": "shared_georeferenced_grid",
                    },
                    "changed_pixel_count": 0,
                    "change_percentage": 0.0,
                    "georeferencing_available": False,
                    "acquisition_dates": [None, None],
                },
                "detected_pixel_count": 0,
                "total_pixels": 1000,
                "area_hectares": 0.0,
                "coverage_percentage": 0.0,
                "ground_metrics": {"georeferencing_available": False},
                "sensor_info": "STANDARD_RGB",
                "valid_data_stats": {},
                "physics_gatekeeper": {},
                "bounding_boxes": [],
            },
            audit=SimpleNamespace(
                physics_checks=[],
                verdict="UNVERIFIED",
                execution_time_ms=12.5,
                input_shapes={"primary_raw": [3, 32, 32]},
            ),
        )

        self.assertIn("No pixels crossed the comparison threshold", report)
        self.assertIn("No candidate difference area was measured", report)
        self.assertIn("their time order is not verified", report)
        self.assertNotIn("0.00 hectares", report)
        self.assertIn("No trained change-detection weights were available", report)
        self.assertNotIn("No candidate areas were returned", report)

    def test_change_report_identifies_pixel_for_pixel_duplicate_inputs(self) -> None:
        decoder = object.__new__(AgenticControllerDecoder)
        report = decoder.synthesize_vlm_answer(
            query="What changed between these two dates?",
            task_type=TaskType.CHANGE_DETECTION,
            statistics={
                "specialist_metadata": {
                    "target_class": "land_cover_change",
                    "weights_loaded": False,
                    "change_comparison_requested": True,
                    "comparison_available": True,
                    "comparison_alignment": {
                        "status": "aligned",
                        "method": "shared_georeferenced_grid",
                    },
                    "changed_pixel_count": 0,
                    "change_percentage": 0.0,
                    "input_pixel_data_identical": True,
                },
                "detected_pixel_count": 0,
                "total_pixels": 1000,
                "area_hectares": 0.0,
                "coverage_percentage": 0.0,
                "ground_metrics": {},
                "sensor_info": {"easy_name": "Sentinel-2 optical"},
                "valid_data_stats": {},
                "physics_gatekeeper": {},
                "bounding_boxes": [],
            },
            audit=SimpleNamespace(
                physics_checks=[],
                verdict="UNVERIFIED",
                execution_time_ms=12.5,
                input_shapes={"primary_raw": [12, 32, 32]},
            ),
        )

        self.assertIn("pixel-for-pixel identical", report)
        self.assertIn("there is no visible image difference to map", report)
        self.assertIn("does not prove that the real landscape was unchanged", report)

    def test_rgb_comparison_report_explains_visible_shifts_without_inventing_area_or_dates(self) -> None:
        decoder = object.__new__(AgenticControllerDecoder)
        report = decoder.synthesize_vlm_answer(
            query="What changed between these two images?",
            task_type=TaskType.CHANGE_DETECTION,
            statistics={
                "specialist_metadata": {
                    "target_class": "land_cover_change",
                    "weights_loaded": False,
                    "change_comparison_requested": True,
                    "comparison_available": True,
                    "comparison_alignment": {
                        "status": "aligned",
                        "method": "shared_georeferenced_grid",
                    },
                    "changed_pixel_count": 160990,
                    "change_percentage": 61.4,
                    "georeferencing_available": False,
                    "acquisition_dates": [None, None],
                    "rgb_change_summary": {
                        "mean_rgb_delta": [1.3, 6.3, 2.3],
                        "regions": [
                            {
                                "position": "upper-left",
                                "changed_percentage": 60.0,
                                "mean_rgb_delta": [0.6, 8.4, 1.7],
                            },
                            {
                                "position": "upper-right",
                                "changed_percentage": 60.0,
                                "mean_rgb_delta": [-21.3, -6.0, -5.7],
                            },
                            {
                                "position": "lower-left",
                                "changed_percentage": 60.0,
                                "mean_rgb_delta": [10.2, 13.4, 7.5],
                            },
                            {
                                "position": "lower-right",
                                "changed_percentage": 60.0,
                                "mean_rgb_delta": [14.1, 8.1, 5.1],
                            },
                        ],
                    },
                },
                "detected_pixel_count": 160990,
                "total_pixels": 262144,
                "area_hectares": 0.0,
                "coverage_percentage": 61.4,
                "ground_metrics": {"georeferencing_available": False},
                "sensor_info": "STANDARD_RGB",
                "valid_data_stats": {},
                "physics_gatekeeper": {},
                "bounding_boxes": [],
            },
            audit=SimpleNamespace(
                physics_checks=[],
                verdict="UNVERIFIED",
                execution_time_ms=12.5,
                input_shapes={"primary_raw": [3, 512, 512]},
            ),
        )

        self.assertIn("## 2. Major Changes Observed", report)
        self.assertIn("Changed patches look greener overall in the second image.", report)
        self.assertIn("upper left areas look greener", report)
        self.assertIn("lower left and lower right areas look brighter", report)
        self.assertIn("160,990 of 262,144 shared pixels (61.4%)", report)
        self.assertIn("their time order is not verified", report)
        self.assertIn("## 5. Reliability of the Comparison", report)
        self.assertNotIn("0.00 hectares", report)
        self.assertNotIn("hectares as candidate", report)
        self.assertNotIn("m per pixel", report)

    def test_categorical_comparison_report_shows_before_after_and_net_change(self) -> None:
        decoder = object.__new__(AgenticControllerDecoder)
        report = decoder.synthesize_vlm_answer(
            query="Has the built-up area increased?",
            task_type=TaskType.CHANGE_DETECTION,
            statistics={
                "specialist_metadata": {
                    "target_class": "urban",
                    "weights_loaded": False,
                    "change_comparison_requested": True,
                    "comparison_available": True,
                    "comparison_alignment": {
                        "status": "aligned",
                        "method": "shared_georeferenced_grid",
                    },
                    "is_cdvqa": True,
                    "cdvqa_target_class": "built-up",
                    "cdvqa_categorical_verdict": "Increased",
                    "cdvqa_t1_pixels": 100,
                    "cdvqa_t2_pixels": 150,
                    "cdvqa_t1_ha": 1.0,
                    "cdvqa_t2_ha": 1.5,
                    "cdvqa_delta_ha": 0.5,
                    "cdvqa_delta_pct": 50.0,
                },
                "detected_pixel_count": 20,
                "total_pixels": 1000,
                "area_hectares": 0.2,
                "coverage_percentage": 2.0,
                "ground_metrics": {},
                "sensor_info": {"easy_name": "Sentinel-2 optical"},
                "valid_data_stats": {},
                "physics_gatekeeper": {},
                "bounding_boxes": [],
            },
            audit=SimpleNamespace(
                physics_checks=[],
                verdict="UNVERIFIED",
                execution_time_ms=12.5,
                input_shapes={"primary_raw": [12, 32, 32]},
            ),
        )

        self.assertNotIn("built-up area increased", report.lower())
        self.assertIn("No trained change-detection weights were available", report)

    def test_rgb_only_vegetation_report_discloses_missing_near_infrared_evidence(self) -> None:
        decoder = object.__new__(AgenticControllerDecoder)
        report = decoder.synthesize_vlm_answer(
            query="Identify vegetation",
            task_type=TaskType.SINGLE_IMAGE_OPTICAL,
            statistics={
                "specialist_metadata": {"target_class": "vegetation", "weights_loaded": False},
                "detected_pixel_count": 10,
                "total_pixels": 100,
                "area_hectares": 0.1,
                "coverage_percentage": 10.0,
                "ground_metrics": {},
                "sensor_info": "STANDARD_RGB",
                "valid_data_stats": {},
                "physics_gatekeeper": {},
                "bounding_boxes": [],
            },
            audit=SimpleNamespace(
                physics_checks=[],
                verdict="UNVERIFIED",
                execution_time_ms=12.5,
                input_shapes={"primary_raw": [3, 10, 10]},
            ),
        )

        self.assertIn("only visible RGB color bands", report)
        self.assertIn("color alone cannot reliably confirm water, vegetation, or built-up land", report)

    def test_rgb_only_water_candidate_is_not_reported_as_confirmed_water(self) -> None:
        decoder = object.__new__(AgenticControllerDecoder)
        report = decoder.synthesize_vlm_answer(
            query="Find water",
            task_type=TaskType.SINGLE_IMAGE_OPTICAL,
            statistics={
                "specialist_metadata": {
                    "target_class": "water",
                    "weights_loaded": False,
                    "class_distribution": {"water": 70.7, "urban": 16.5, "barren": 12.8},
                },
                "detected_pixel_count": 730,
                "total_pixels": 1000,
                "area_hectares": 7331.25,
                "coverage_percentage": 73.2,
                "ground_metrics": {},
                "sensor_info": "STANDARD_RGB",
                "valid_data_stats": {},
                "physics_gatekeeper": {
                    "is_verified": None,
                    "verification_available": False,
                },
                "bounding_boxes": [{
                    "sector": "Central",
                    "pixel_box": [1, 2, 3, 4],
                    "area_hectares": 3698.44,
                    "confidence": 80,
                }],
            },
            audit=SimpleNamespace(
                physics_checks=[],
                verdict="UNVERIFIED",
                execution_time_ms=12.5,
                input_shapes={"primary_raw": [3, 1001, 1001]},
            ),
        )

        self.assertIn("read as a visible-color RGB image", report)
        self.assertIn("No independent spectral check was possible", report)
        self.assertIn("RGB-only image does not support reliable land-cover percentages", report)
        self.assertNotIn("Possible water pattern — about 70.7%", report)
        self.assertIn("This is not a confirmed water-area measurement", report)
        self.assertIn("candidate area 1", report)

    def test_rgb_only_water_check_is_unavailable_without_nir(self) -> None:
        visible_bands = np.full((5, 5), 0.4, dtype=np.float32)

        result = verify_detection_physics(
            tensor_dict={
                "RED": visible_bands,
                "GREEN": visible_bands,
                "BLUE": visible_bands,
            },
            bbox=[0, 0, 4, 4],
            target="water",
        )

        self.assertIsNone(result["is_verified"])
        self.assertFalse(result["verification_available"])
        self.assertIn("near-infrared", result["easy_explanation"])

    def test_change_comparability_requires_georeferencing_and_same_grid(self) -> None:
        transform = (10.0, 0.0, 100.0, 0.0, -10.0, 200.0)
        first = SimpleNamespace(
            array=np.zeros((3, 20, 20)),
            count=3,
            crs="EPSG:32644",
            transform=transform,
            band_names=["Red", "Green", "Blue"],
            metadata={"has_georeferencing": True},
        )
        same_grid = SimpleNamespace(
            array=np.zeros((3, 20, 20)),
            count=3,
            crs="EPSG:32644",
            transform=transform,
            band_names=["Red", "Green", "Blue"],
            metadata={"has_georeferencing": True},
        )
        shifted_grid = SimpleNamespace(
            array=np.zeros((3, 20, 20)),
            count=3,
            crs="EPSG:32644",
            transform=(10.0, 0.0, 110.0, 0.0, -10.0, 200.0),
            band_names=["Red", "Green", "Blue"],
            metadata={"has_georeferencing": True},
        )
        other_crs = SimpleNamespace(
            array=np.zeros((3, 20, 20)),
            count=3,
            crs="EPSG:4326",
            transform=transform,
            band_names=["Red", "Green", "Blue"],
            metadata={"has_georeferencing": True},
        )
        other_shape = SimpleNamespace(
            array=np.zeros((3, 19, 20)),
            count=3,
            crs="EPSG:32644",
            transform=transform,
            band_names=["Red", "Green", "Blue"],
            metadata={"has_georeferencing": True},
        )
        different_bands = SimpleNamespace(
            array=np.zeros((4, 20, 20)),
            count=4,
            crs="EPSG:32644",
            transform=transform,
            band_names=["Red", "Green", "Blue", "NIR"],
            metadata={"has_georeferencing": True},
        )
        unreferenced_same_grid = SimpleNamespace(
            array=np.zeros((3, 20, 20)),
            count=3,
            crs="EPSG:4326",
            transform=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            band_names=["Red", "Green", "Blue"],
            metadata={"has_georeferencing": False},
        )

        self.assertTrue(SatQueryEngine._are_rasters_change_comparable(first, same_grid))
        self.assertFalse(SatQueryEngine._are_rasters_change_comparable(first, shifted_grid))
        self.assertFalse(SatQueryEngine._are_rasters_change_comparable(first, other_crs))
        self.assertFalse(SatQueryEngine._are_rasters_change_comparable(first, other_shape))
        self.assertFalse(SatQueryEngine._are_rasters_change_comparable(first, different_bands))
        self.assertFalse(
            SatQueryEngine._are_rasters_change_comparable(
                unreferenced_same_grid,
                unreferenced_same_grid,
            )
        )

    def test_feature_registration_aligns_a_shared_rgb_scene_and_preserves_inputs(self) -> None:
        rng = np.random.default_rng(42)
        reference_rgb = np.full((256, 256, 3), 24, dtype=np.uint8)
        for _ in range(90):
            x, y = rng.integers(8, 240, size=2)
            width, height = rng.integers(4, 18, size=2)
            color = rng.integers(50, 255, size=3, dtype=np.uint8).tolist()
            cv2.rectangle(
                reference_rgb,
                (int(x), int(y)),
                (min(255, int(x + width)), min(255, int(y + height))),
                color,
                thickness=-1,
            )
        for index in range(8):
            cv2.putText(
                reference_rgb,
                f"F{index}",
                (8 + index * 28, 245),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

        source_rgb = cv2.warpAffine(
            reference_rgb,
            np.float32([[1, 0, 9], [0, 1, -6]]),
            (256, 256),
        )

        def make_raster(rgb: np.ndarray) -> GeoTIFFData:
            return GeoTIFFData(
                array=np.moveaxis(rgb.copy(), -1, 0),
                crs="EPSG:4326",
                transform=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
                width=256,
                height=256,
                count=3,
                nodata=None,
                bounds=(0.0, 0.0, 256.0, 256.0),
                metadata={"has_georeferencing": False},
                band_names=["Red", "Green", "Blue"],
            )

        reference = make_raster(reference_rgb)
        source = make_raster(source_rgb)
        original_source = source.array.copy()
        aligned, overlap, diagnostics = SatQueryEngine._register_unreferenced_rgb_pair(
            reference,
            source,
        )

        self.assertIsNotNone(aligned)
        self.assertIsNotNone(overlap)
        self.assertEqual(diagnostics["status"], "aligned_image_space")
        self.assertGreaterEqual(diagnostics["inliers"], 12)
        self.assertGreater(float(np.mean(overlap)), 0.9)
        self.assertLess(float(np.mean(np.abs(aligned.array[:, overlap] - reference.array[:, overlap]))), 5.0)
        np.testing.assert_array_equal(source.array, original_source)

    def test_feature_registration_rejects_images_without_matchable_features(self) -> None:
        black = GeoTIFFData(
            array=np.zeros((3, 64, 64), dtype=np.uint8),
            crs="EPSG:4326",
            transform=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            width=64,
            height=64,
            count=3,
            nodata=None,
            bounds=(0.0, 0.0, 64.0, 64.0),
            metadata={"has_georeferencing": False},
            band_names=["Red", "Green", "Blue"],
        )

        aligned, overlap, diagnostics = SatQueryEngine._register_unreferenced_rgb_pair(
            black,
            black,
        )

        self.assertIsNone(aligned)
        self.assertIsNone(overlap)
        self.assertEqual(diagnostics["status"], "failed")
        self.assertIn("features", diagnostics["reason"])

    def test_rgb_change_analysis_does_not_apply_water_index_and_respects_overlap(self) -> None:
        before = np.zeros((3, 32, 32), dtype=np.float32)
        after = np.full((3, 32, 32), 0.4, dtype=np.float32)

        def make_raster(array: np.ndarray) -> GeoTIFFData:
            return GeoTIFFData(
                array=array,
                crs="EPSG:4326",
                transform=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
                width=32,
                height=32,
                count=3,
                nodata=None,
                bounds=(0.0, 0.0, 32.0, 32.0),
            )

        specialist = object.__new__(ChangeDetectionSpecialist)
        specialist.in_channels = 4
        specialist.weights_loaded = False
        specialist.model_identifier = ChangeDetectionSpecialist.MODEL_IDENTIFIER
        valid_mask = np.ones((32, 32), dtype=bool)
        valid_mask[:4] = False
        probability, mask, metadata = specialist.infer(
            make_raster(before),
            make_raster(after),
            valid_mask=valid_mask,
        )

        self.assertFalse(metadata["water_index_applied"])
        self.assertEqual(metadata["total_pixels"], int(np.sum(valid_mask)))
        self.assertFalse(np.any(mask[:4]))
        self.assertTrue(np.all(probability[:4] == 0))

    def test_increase_query_is_routed_to_change_analysis(self) -> None:
        router = object.__new__(QueryRouter)
        decision = router.route(
            QueryRequest(
                query_text="Has the built-up area increased?",
                primary_raster=RasterInput(path="sentinel2_pre.tif"),
            )
        )

        self.assertEqual(decision.task_type, TaskType.CHANGE_DETECTION)

    def test_change_estimate_uses_raster_pixel_area_and_handles_zero_baseline(self) -> None:
        engine = object.__new__(SatQueryEngine)
        before = np.zeros((3, 2, 2), dtype=np.float32)
        after = np.full((3, 2, 2), 0.4, dtype=np.float32)
        transform = (10.0, 0.0, 500000.0, 0.0, -10.0, 4000000.0)
        pre_raster = SimpleNamespace(
            count=3,
            transform=transform,
            get_band=lambda index: before[index - 1],
        )
        post_raster = SimpleNamespace(
            count=3,
            get_band=lambda index: after[index - 1],
        )

        result = engine._evaluate_cdvqa_query(
            query_text="Has the built-up area increased?",
            pre_geotiff=pre_raster,
            post_geotiff=post_raster,
            change_mask=np.ones((2, 2), dtype=bool),
        )

        self.assertIsNotNone(result)
        self.assertEqual(result["cdvqa_categorical_verdict"], "Increased")
        self.assertEqual(result["cdvqa_delta_ha"], 0.04)
        self.assertIsNone(result["cdvqa_delta_pct"])

    def test_fallback_report_is_detailed_and_does_not_invent_targets(self) -> None:
        decoder = object.__new__(AgenticControllerDecoder)
        report = decoder.synthesize_vlm_answer(
            query="Find water",
            task_type=TaskType.SINGLE_IMAGE_OPTICAL,
            statistics={
                "specialist_metadata": {"target_class": "water"},
                "detected_pixel_count": 0,
                "total_pixels": 1000,
                "area_hectares": 0.0,
                "coverage_percentage": 0.0,
                "mean_probability": 0.0,
                "ground_metrics": {},
                "sensor_info": {"easy_name": "Optical satellite"},
                "valid_data_stats": {"easy_quality_summary": "98% valid pixels"},
                "physics_gatekeeper": {"is_verified": True},
                "bounding_boxes": [],
            },
            audit=self.audit,
        )

        self.assertIn("did not flag any matching areas", report)
        self.assertIn("## Technical Details", report)
        self.assertIn("## Understanding the Numbers", report)
        self.assertIn("## Image Overview", report)
        self.assertNotIn("Roads, residential buildings", report)
        self.assertNotIn("100% reliable", report)
        self.assertIn("## What You Can Explore Next", report)
        self.assertIn("No trained-model confidence score is available", report)

    def test_rejected_detection_is_reported_as_unconfirmed(self) -> None:
        decoder = object.__new__(AgenticControllerDecoder)
        report = decoder.synthesize_vlm_answer(
            query="Find water",
            task_type=TaskType.SINGLE_IMAGE_OPTICAL,
            statistics={
                "specialist_metadata": {"target_class": "water"},
                "detected_pixel_count": 5,
                "total_pixels": 1000,
                "area_hectares": 0.1,
                "coverage_percentage": 0.5,
                "mean_probability": 0.8,
                "ground_metrics": {},
                "sensor_info": {},
                "valid_data_stats": {},
                "physics_gatekeeper": {"is_verified": False},
                "bounding_boxes": [
                    {
                        "sector": "Central-Eastern",
                        "pixel_box": [1, 2, 3, 4],
                        "area_hectares": 0.5,
                        "confidence": 90,
                    }
                ],
            },
            audit=SimpleNamespace(
                physics_checks=[],
                verdict="REJECTED",
                execution_time_ms=10.0,
            ),
        )

        self.assertIn("signal-consistency checks did not support", report)
        self.assertIn("**Physics status:** REJECTED", report)
        self.assertIn("REJECTED", report)
        self.assertIn("[1, 2, 3, 4]", report)
        self.assertNotIn("confidence 90", report)

    def test_untrained_single_image_analysis_is_deterministic_without_model_inference(self) -> None:
        specialist = object.__new__(SingleImageSpecialist)
        specialist.modality = "optical"
        specialist.in_channels = 4
        specialist.num_classes = len(SingleImageSpecialist.OPTICAL_CLASSES)
        specialist.class_names = SingleImageSpecialist.OPTICAL_CLASSES
        specialist.model_identifier = SingleImageSpecialist.OPTICAL_MODEL_ID
        specialist.weights_loaded = False

        array = np.stack([
            np.full((8, 8), 0.2, dtype=np.float32),
            np.full((8, 8), 0.3, dtype=np.float32),
            np.full((8, 8), 0.1, dtype=np.float32),
            np.full((8, 8), 0.05, dtype=np.float32),
        ])
        raster = SimpleNamespace(
            array=array,
            count=4,
            get_band=lambda band: array[band - 1],
        )

        first = specialist.infer(raster, target_class_name="water")
        second = specialist.infer(raster, target_class_name="water")

        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertFalse(first[2]["weights_loaded"])
        self.assertEqual(first[2]["analysis_method"], "spectral_rules_only")

    def test_preliminary_bounding_box_label_omits_score(self) -> None:
        mask = np.zeros((32, 32), dtype=bool)
        mask[4:28, 4:28] = True
        boxes = ArtifactVisualizer.extract_bounding_boxes(
            binary_mask=mask,
            label_text="water",
            confidence=0.9,
            prob_map=mask.astype(np.float32),
            show_confidence=False,
            pixel_area_hectares=0.25,
        )

        self.assertTrue(boxes)
        self.assertEqual(boxes[0]["label"], "Water")
        self.assertEqual(boxes[0]["area_hectares"], 144.0)

    def test_preliminary_report_omits_model_confidence(self) -> None:
        decoder = object.__new__(AgenticControllerDecoder)
        report = decoder.synthesize_vlm_answer(
            query="Find water",
            task_type=TaskType.SINGLE_IMAGE_OPTICAL,
            statistics={
                "specialist_metadata": {
                    "target_class": "water",
                    "weights_loaded": False,
                    "class_distribution": {"water": 60.0, "urban": 25.0, "barren": 15.0},
                },
                "detected_pixel_count": 5,
                "total_pixels": 1000,
                "area_hectares": 0.1,
                "coverage_percentage": 0.5,
                "mean_probability": 0.9,
                "ground_metrics": {
                    "resolution_x_meters": 10,
                    "resolution_y_meters": 20,
                    "easy_size_comparison": "about 0.1 football fields",
                },
                "sensor_info": {},
                "valid_data_stats": {},
                "physics_gatekeeper": {"is_verified": True},
                "bounding_boxes": [{
                    "sector": "Central-Eastern",
                    "pixel_box": [1, 2, 3, 4],
                    "area_hectares": 0.1,
                    "confidence": 90,
                }],
            },
            audit=self.audit,
        )

        self.assertIn("preliminary estimate from image-value rules", report)
        self.assertIn("Possible water pattern — about 60%", report)
        self.assertIn("0.1 hectares", report)
        self.assertIn("10 m × 20 m per pixel", report)
        self.assertIn("not a confirmed land-cover map", report)
        self.assertIn("10 by 20 metres on the ground", report)
        self.assertIn("No trained-model confidence score is available", report)
        self.assertIn("[1, 2, 3, 4]", report)
        self.assertNotIn("confidence 90", report)
        self.assertNotIn("Physics verification verdict: VERIFIED", report)

    def test_query_vlm_uses_local_ollama_qwen_vision_model(self) -> None:
        decoder = SimpleNamespace(
            is_loaded=False,
            last_report_model="SatQuery evidence-based report fallback",
        )
        engine = object.__new__(SatQueryEngine)
        engine.router = SimpleNamespace(decoder=decoder)
        mock_response = MagicMock()
        mock_response.__enter__.return_value = mock_response
        mock_response.read.return_value = json.dumps({
            "message": {"content": "## In Plain Language\nThe image contains visible patterns."}
        }).encode("utf-8")

        with patch(
            "satquery_core.src.engine.urllib.request.urlopen",
            return_value=mock_response,
        ) as urlopen:
            answer = engine.query_vlm(
                image=Image.new("RGB", (4, 3), color="blue"),
                query="Write a grounded report.",
                fallback_text="Fallback report.",
            )

        self.assertIn("The image contains visible patterns", answer)
        self.assertEqual(decoder.last_report_model, "Ollama: qwen2.5vl:3b")
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "qwen2.5vl:3b")
        self.assertEqual(payload["messages"][1]["content"], "Write a grounded report.")
        image_bytes = base64.b64decode(payload["messages"][1]["images"][0])
        self.assertEqual(Image.open(BytesIO(image_bytes)).size, (4, 3))

    def test_mistral_report_request_sends_text_only_and_uses_environment_key(self) -> None:
        engine = object.__new__(SatQueryEngine)
        engine.MISTRAL_MODEL = "mistral-test-model"
        mock_response = MagicMock()
        mock_response.__enter__.return_value = mock_response
        mock_response.read.return_value = json.dumps({
            "choices": [{"message": {"content": "The estimate is preliminary."}}]
        }).encode("utf-8")

        with (
            patch.dict(os.environ, {"MISTRAL_API_KEY": "test-key-not-a-secret"}),
            patch(
                "satquery_core.src.engine.urllib.request.urlopen",
                return_value=mock_response,
            ) as urlopen,
        ):
            answer = engine._query_mistral_report(
                query="Explain the water estimate.",
                report="Possible water pattern: 60%.",
            )

        self.assertEqual(answer, "The estimate is preliminary.")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, engine.MISTRAL_API_URL)
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key-not-a-secret")
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "mistral-test-model")
        self.assertIn("Possible water pattern: 60%.", payload["messages"][1]["content"])
        self.assertNotIn("images", payload["messages"][1])

    def test_mistral_report_provider_can_be_disabled_or_auto_enabled(self) -> None:
        with patch.dict(
            os.environ,
            {"SATQUERY_REPORT_PROVIDER": "local", "MISTRAL_API_KEY": "test-key"},
        ):
            self.assertFalse(SatQueryEngine._should_use_mistral_report())

        with patch.dict(
            os.environ,
            {"SATQUERY_REPORT_PROVIDER": "auto", "MISTRAL_API_KEY": "test-key"},
        ):
            self.assertTrue(SatQueryEngine._should_use_mistral_report())

    def test_plain_language_explanation_is_added_without_replacing_report_metrics(self) -> None:
        report = "# Satellite Image Explanation\n\n## Understanding the Numbers\n\n60%."

        enhanced = SatQueryEngine._insert_plain_language_explanation(
            report,
            "This estimate covers about six out of every ten image pixels.",
        )

        self.assertIn("## Plain-language explanation", enhanced)
        self.assertIn("six out of every ten", enhanced)
        self.assertIn("## Understanding the Numbers\n\n60%.", enhanced)

    def test_markdown_export_preserves_report_headings(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            path = Path(output_dir) / "report.md"
            ReportGenerator.save_markdown_report(
                {
                    "summary_text": "# Detailed Analysis\n\n## Findings\n- Water detected",
                    "metadata": {},
                    "statistics": {},
                    "audit_trace": {},
                    "artifacts": {},
                },
                path,
            )
            markdown = path.read_text(encoding="utf-8")

        self.assertIn("# Detailed Analysis", markdown)
        self.assertNotIn("> # Detailed Analysis", markdown)

    def test_markdown_export_does_not_claim_untrained_model_confidence(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            path = Path(output_dir) / "report.md"
            ReportGenerator.save_markdown_report(
                {
                    "summary_text": "Preliminary band-based estimate.",
                    "metadata": {},
                    "statistics": {
                        "mean_probability": 0.9,
                        "specialist_metadata": {"weights_loaded": False},
                    },
                    "audit_trace": {"verdict": "VERIFIED"},
                    "artifacts": {},
                },
                path,
            )
            markdown = path.read_text(encoding="utf-8")

        self.assertIn("PRELIMINARY (No trained specialist weights loaded)", markdown)
        self.assertIn("Preliminary band-based estimate", markdown)
        self.assertNotIn("Mean Model Confidence", markdown)

    def test_adjacent_unreferenced_pair_detects_mosaic_and_blocks_pixel_change(self) -> None:
        img_a = Path("Test_Images/0A.tif")
        img_b = Path("Test_Images/0B.tif")
        if not img_a.exists() or not img_b.exists():
            self.skipTest("Test_Images/0A.tif or 0B.tif not present.")

        with (
            tempfile.TemporaryDirectory() as output_dir,
            patch.dict(
                os.environ,
                {"SATQUERY_REPORT_PROVIDER": "local", "SATQUERY_FALLBACK_VLM_PROVIDER": "none"},
            ),
        ):
            engine = SatQueryEngine()
            output = engine.execute_query(
                QueryRequest(
                    query_text="Compare these two satellite images and detect changes",
                    primary_raster=RasterInput(path=str(img_a)),
                    secondary_raster=RasterInput(path=str(img_b)),
                ),
                save_artifacts=True,
                output_dir=output_dir,
            )
            self.assertIsNotNone(output.artifacts)
            self.assertTrue(output.artifacts.mosaic_image_path)
            self.assertTrue(Path(output.artifacts.mosaic_image_path).exists())
            self.assertIsNone(output.artifacts.mask_image_path)

        spec_meta = output.statistics["specialist_metadata"]
        self.assertFalse(spec_meta["comparison_available"])
        self.assertTrue(spec_meta["tile_adjacency"]["adjacent"])
        self.assertEqual(spec_meta["tile_adjacency"]["relationship"], "horizontal_left_to_right")
        self.assertIn("## 1. At a Glance", output.summary_text)
        self.assertIn("## 2. What Changed Between the Two Images?", output.summary_text)
        self.assertIn("## 3. Important Changes by Region", output.summary_text)
        self.assertIn("## 4. Change Statistics", output.summary_text)
        self.assertIn("## 5. Why Might These Changes Have Occurred?", output.summary_text)
        self.assertIn("## 6. Overall Conclusion", output.summary_text)
        self.assertIn("## 7. Explore Further", output.summary_text)
        self.assertIn("neighboring tiles", output.summary_text.lower())
        self.assertTrue(spec_meta.get("change_insights"))
        regions = spec_meta.get("comparison_regions", [])
        self.assertTrue(regions)
        self.assertIn("possible_interpretation", regions[0])
        self.assertTrue(str(regions[0].get("image1_crop", "")).startswith("data:image/png;base64,"))
        self.assertTrue(str(regions[0].get("image2_crop", "")).startswith("data:image/png;base64,"))

    def test_mistral_402_falls_back_to_qwen_vl_without_raw_error(self) -> None:
        img_a = Path("Test_Images/0A.tif")
        img_b = Path("Test_Images/0B.tif")
        if not img_a.exists() or not img_b.exists():
            self.skipTest("Test_Images/0A.tif or 0B.tif not present.")

        def fake_urlopen(req, timeout=60):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "mistral.ai" in url:
                raise urllib.error.HTTPError(
                    url=url,
                    code=402,
                    msg="Payment Required",
                    hdrs=None,
                    fp=BytesIO(b'{"message":"You need a subscription","type":"billing_no_api_budget_configured"}'),
                )
            mock_ollama = MagicMock()
            mock_ollama.__enter__.return_value = mock_ollama
            mock_ollama.read.return_value = json.dumps({
                "message": {
                    "content": (
                        "Image 1 displays rectangular tan fields beside a dark wooded patch, while Image 2 "
                        "shows denser green cultivated parcels in the central region."
                    )
                }
            }).encode("utf-8")
            return mock_ollama

        with (
            patch.dict(
                os.environ,
                {
                    "SATQUERY_REPORT_PROVIDER": "mistral",
                    "SATQUERY_FALLBACK_VLM_PROVIDER": "qwen",
                    "SATQUERY_OLLAMA_MODEL": "qwen2.5vl:3b",
                    "MISTRAL_API_KEY": "test-key",
                },
            ),
            patch("satquery_core.src.engine.urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            engine = SatQueryEngine()
            output = engine.execute_query(
                QueryRequest(
                    query_text="Compare these two satellite images",
                    primary_raster=RasterInput(path=str(img_a), timestamp="2023-03-10"),
                    secondary_raster=RasterInput(path=str(img_b), timestamp="2023-09-22"),
                ),
                save_artifacts=False,
            )

        spec_meta = output.statistics["specialist_metadata"]
        vlm_meta = spec_meta.get("vlm_visual_understanding", {})
        self.assertTrue(vlm_meta.get("used"))
        self.assertGreaterEqual(vlm_meta.get("images_passed", 0), 3)
        self.assertIn("2023-03-10", output.summary_text)
        self.assertIn("2023-09-22", output.summary_text)
        self.assertIn("rectangular tan fields", output.summary_text)
        self.assertNotIn("402", output.summary_text)
        self.assertNotIn("billing", output.summary_text.lower())
        self.assertNotIn("error", output.statistics["mistral_status"])
        self.assertIn("Qwen-VL", output.audit_trace.controller_model)

    def test_mistral_complete_report_for_change_detection_and_error_status(self) -> None:
        img_a = Path("Test_Images/0A.tif")
        img_b = Path("Test_Images/0B.tif")
        if not img_a.exists() or not img_b.exists():
            self.skipTest("Test_Images/0A.tif or 0B.tif not present.")

        mock_response = MagicMock()
        mock_response.__enter__.return_value = mock_response
        mock_response.read.return_value = json.dumps({
            "choices": [{
                "message": {
                    "content": "# Satellite Image Comparison\n\n## 1. Comparison Overview\nMistral report."
                }
            }]
        }).encode("utf-8")

        with (
            patch.dict(
                os.environ,
                {"SATQUERY_REPORT_PROVIDER": "mistral", "MISTRAL_API_KEY": "test-key"},
            ),
            patch(
                "satquery_core.src.engine.urllib.request.urlopen",
                return_value=mock_response,
            ),
        ):
            engine = SatQueryEngine()
            output = engine.execute_query(
                QueryRequest(
                    query_text="Compare these two satellite images",
                    primary_raster=RasterInput(path=str(img_a)),
                    secondary_raster=RasterInput(path=str(img_b)),
                ),
                save_artifacts=False,
            )

        self.assertIn("Mistral report.", output.summary_text)
        self.assertTrue(output.statistics["mistral_status"]["active"])
        self.assertIn("Mistral:", output.audit_trace.controller_model)


if __name__ == "__main__":
    unittest.main()
