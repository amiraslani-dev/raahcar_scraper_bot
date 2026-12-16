"""
Unit tests for Phase 2 site-image plate processing in scraper_bot.
All HTTP calls and YOLO inference are mocked so tests run fast and offline.
"""
import io
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRAPER_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if SCRAPER_ROOT not in sys.path:
    sys.path.insert(0, SCRAPER_ROOT)

import celery_app  # noqa: E402
import config  # noqa: E402
import image_processor  # noqa: E402
import tasks  # noqa: E402


def _make_fake_box(xyxy, conf=0.9, cls_idx=0):
    coords = np.array(xyxy, dtype=np.float32)
    return SimpleNamespace(
        cls=[cls_idx],
        conf=[conf],
        xyxy=[coords],
    )


def _make_mock_yolo(boxes_list, names=None):
    names = names or {0: "Plate"}
    result = SimpleNamespace(boxes=boxes_list, names=names)
    model = MagicMock()
    model.return_value = [result]
    return model


def _create_test_image_bytes(width=400, height=300, plate_rect=(120, 180, 280, 220), fmt="JPEG"):
    arr = np.full((height, width, 3), 140, dtype=np.uint8)
    if plate_rect is not None:
        x1, y1, x2, y2 = plate_rect
        arr[y1:y2, x1:x2] = [245, 245, 245]
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class TestImageProcessorSiteMode(unittest.TestCase):
    def test_legacy_call_applies_watermark_and_returns_path(self):
        """Legacy process_image_file(in, out) applies watermark and returns output_path string."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            in_path = os.path.join(tmp_dir, "in.jpg")
            out_path = os.path.join(tmp_dir, "out.webp")
            with open(in_path, "wb") as f:
                f.write(_create_test_image_bytes(plate_rect=None))

            empty_model = _make_mock_yolo([])
            with patch.object(image_processor, "get_models", return_value=(None, empty_model, None, None)), \
                 patch.object(image_processor, "apply_top_right_watermark", wraps=image_processor.apply_top_right_watermark) as wm_spy:
                result = image_processor.process_image_file(in_path, out_path)

            self.assertEqual(result, out_path)
            self.assertTrue(os.path.exists(out_path))
            wm_spy.assert_called_once()

    def test_site_mode_with_plate_detected_skips_watermark_and_covers_plate(self):
        """apply_watermark=False, return_meta=True covers plate, skips watermark, returns plate_detected=True."""
        plate_box = [120, 180, 280, 220]  # 160x40 -> ar=4.0 >= 2.2, bright white pixels
        with tempfile.TemporaryDirectory() as tmp_dir:
            in_path = os.path.join(tmp_dir, "in.jpg")
            out_path = os.path.join(tmp_dir, "out.webp")
            with open(in_path, "wb") as f:
                f.write(_create_test_image_bytes(plate_rect=tuple(plate_box)))

            plate_model = _make_mock_yolo([_make_fake_box(plate_box, conf=0.92, cls_idx=0)])
            with patch.object(image_processor, "get_models", return_value=(None, plate_model, None, None)), \
                 patch.object(image_processor, "apply_top_right_watermark") as wm_mock:
                result_path, meta = image_processor.process_image_file(
                    in_path,
                    out_path,
                    apply_watermark=False,
                    return_meta=True,
                )

            self.assertEqual(result_path, out_path)
            self.assertEqual(meta, {"plate_detected": True})
            self.assertTrue(os.path.exists(out_path))
            wm_mock.assert_not_called()

            # Verify plate region was actually modified (badge border/logo drawn over pure white)
            with Image.open(out_path) as out_img:
                out_arr = np.array(out_img.convert("RGB"))
            roi = out_arr[180:220, 120:280]
            self.assertLess(roi.min(), 200, "Expected dark badge frame/logo pixels inside plate region")

    def test_site_mode_without_plate_skips_watermark_and_skips_disk_write(self):
        """apply_watermark=False, return_meta=True with no plate skips writing output and returns plate_detected=False."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            in_path = os.path.join(tmp_dir, "in.jpg")
            out_path = os.path.join(tmp_dir, "out.webp")
            with open(in_path, "wb") as f:
                f.write(_create_test_image_bytes(plate_rect=None))

            empty_model = _make_mock_yolo([])
            with patch.object(image_processor, "get_models", return_value=(None, empty_model, None, None)), \
                 patch.object(image_processor, "apply_top_right_watermark") as wm_mock:
                result_path, meta = image_processor.process_image_file(
                    in_path,
                    out_path,
                    apply_watermark=False,
                    return_meta=True,
                )

            self.assertIsNone(result_path)
            self.assertEqual(meta, {"plate_detected": False})
            self.assertFalse(os.path.exists(out_path))
            wm_mock.assert_not_called()


class TestSiteImageCeleryTasks(unittest.TestCase):
    def test_poll_site_images_disabled_enqueues_nothing(self):
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = {"enabled": False, "items": []}

        with patch.object(tasks.requests, "post", return_value=mock_resp) as post_mock, \
             patch.object(tasks.process_site_image_task, "apply_async") as enqueue_mock:
            res = tasks.poll_site_images_task()

        self.assertEqual(res["status"], "disabled")
        self.assertEqual(res["enqueued"], 0)
        enqueue_mock.assert_not_called()
        post_mock.assert_called_once()
        _, kwargs = post_mock.call_args
        self.assertEqual(kwargs["headers"]["X-API-KEY"], config.INGESTION_API_KEY)
        self.assertEqual(kwargs["json"], {"limit": config.SITE_IMAGES_BATCH_SIZE})

    def test_poll_site_images_enqueues_items_to_site_images_queue(self):
        items = [
            {"id": 10, "car_id": 1, "image_url": "https://example.com/10.webp"},
            {"id": 11, "car_id": 2, "image_url": "https://example.com/11.webp"},
        ]
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = {"enabled": True, "items": items}

        with patch.object(tasks.requests, "post", return_value=mock_resp), \
             patch.object(tasks.process_site_image_task, "apply_async") as enqueue_mock:
            res = tasks.poll_site_images_task()

        self.assertEqual(res, {"status": "enqueued", "enqueued": 2})
        self.assertEqual(enqueue_mock.call_count, 2)
        enqueue_mock.assert_any_call(args=[items[0]], queue="site_images")
        enqueue_mock.assert_any_call(args=[items[1]], queue="site_images")

    def test_process_site_image_plate_detected_uploads_webp_and_cleans_temp(self):
        item = {"id": 42, "car_id": 7, "image_url": "https://example.com/car42.webp"}
        img_bytes = _create_test_image_bytes(fmt="WEBP")
        dl_resp = MagicMock(status_code=200, content=img_bytes)
        dl_resp.raise_for_status = MagicMock()
        up_resp = MagicMock(status_code=200)
        up_resp.raise_for_status = MagicMock()

        def fake_process(in_p, out_p, **kwargs):
            self.assertFalse(kwargs.get("apply_watermark"))
            self.assertTrue(kwargs.get("return_meta"))
            with open(out_p, "wb") as f:
                f.write(b"RIFF....WEBP")
            return out_p, {"plate_detected": True}

        with tempfile.TemporaryDirectory() as tmp_root:
            with patch.object(tasks, "TEMP_IMAGE_DIR", tmp_root), \
                 patch.object(tasks.requests, "get", return_value=dl_resp), \
                 patch.object(tasks, "process_image_file", side_effect=fake_process), \
                 patch.object(tasks.requests, "post", return_value=up_resp) as post_mock:
                res = tasks.process_site_image_task(item)

            self.assertEqual(res, {"status": "done", "image_id": 42, "plate_detected": True})
            self.assertEqual(os.listdir(tmp_root), [], "Temp job directory must be cleaned up")

        post_mock.assert_called_once()
        url, kwargs = post_mock.call_args[0][0], post_mock.call_args[1]
        self.assertEqual(url, config.SITE_IMAGES_COMPLETE_ENDPOINT_TEMPLATE.format(image_id=42))
        self.assertEqual(kwargs["data"], {"plate_detected": "true"})
        self.assertIn("image", kwargs["files"])

    def test_process_site_image_no_plate_sends_json_and_cleans_temp(self):
        item = {"id": 43, "car_id": 8, "image_url": "https://example.com/car43.webp"}
        img_bytes = _create_test_image_bytes(fmt="WEBP")
        dl_resp = MagicMock(status_code=200, content=img_bytes)
        dl_resp.raise_for_status = MagicMock()
        up_resp = MagicMock(status_code=200)
        up_resp.raise_for_status = MagicMock()

        with tempfile.TemporaryDirectory() as tmp_root:
            with patch.object(tasks, "TEMP_IMAGE_DIR", tmp_root), \
                 patch.object(tasks.requests, "get", return_value=dl_resp), \
                 patch.object(tasks, "process_image_file", return_value=(None, {"plate_detected": False})), \
                 patch.object(tasks.requests, "post", return_value=up_resp) as post_mock:
                res = tasks.process_site_image_task(item)

            self.assertEqual(res, {"status": "done", "image_id": 43, "plate_detected": False})
            self.assertEqual(os.listdir(tmp_root), [], "Temp job directory must be cleaned up")

        post_mock.assert_called_once()
        url, kwargs = post_mock.call_args[0][0], post_mock.call_args[1]
        self.assertEqual(url, config.SITE_IMAGES_COMPLETE_ENDPOINT_TEMPLATE.format(image_id=43))
        self.assertEqual(kwargs["json"], {"plate_detected": False})
        self.assertNotIn("files", kwargs)

    def test_process_site_image_download_error_reports_fail_and_cleans_temp(self):
        item = {"id": 44, "car_id": 9, "image_url": "https://example.com/car44.webp"}
        fail_resp = MagicMock(status_code=200)

        with tempfile.TemporaryDirectory() as tmp_root:
            with patch.object(tasks, "TEMP_IMAGE_DIR", tmp_root), \
                 patch.object(tasks.requests, "get", side_effect=RuntimeError("HTTP 502 Bad Gateway")), \
                 patch.object(tasks.requests, "post", return_value=fail_resp) as post_mock:
                res = tasks.process_site_image_task(item)

            self.assertEqual(res["status"], "failed")
            self.assertEqual(res["image_id"], 44)
            self.assertEqual(os.listdir(tmp_root), [], "Temp job directory must be cleaned up on error")

        post_mock.assert_called_once()
        url, kwargs = post_mock.call_args[0][0], post_mock.call_args[1]
        self.assertEqual(url, config.SITE_IMAGES_FAIL_ENDPOINT_TEMPLATE.format(image_id=44))
        self.assertIn("HTTP 502 Bad Gateway", kwargs["json"]["error"])

    def test_site_image_model_load_failure_fails_loudly_and_reports_fail(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            in_path = os.path.join(tmp_dir, "in.webp")
            out_path = os.path.join(tmp_dir, "out.webp")
            with open(in_path, "wb") as f:
                f.write(_create_test_image_bytes(fmt="WEBP"))

            with patch.object(image_processor, "get_models", return_value=(None, None, None, None)):
                res_path, meta = image_processor.process_image_file(
                    in_path,
                    out_path,
                    apply_watermark=False,
                    return_meta=True,
                )

            self.assertIsNone(res_path)
            self.assertFalse(meta.get("plate_detected"))
            self.assertIn("No plate detection models could be loaded", meta.get("error", ""))

        item = {"id": 45, "car_id": 10, "image_url": "https://example.com/car45.webp"}
        img_bytes = _create_test_image_bytes(fmt="WEBP")
        dl_resp = MagicMock(status_code=200, content=img_bytes)
        dl_resp.raise_for_status = MagicMock()
        fail_resp = MagicMock(status_code=200)

        with tempfile.TemporaryDirectory() as tmp_root:
            with patch.object(tasks, "TEMP_IMAGE_DIR", tmp_root), \
                 patch.object(tasks.requests, "get", return_value=dl_resp), \
                 patch.object(image_processor, "get_models", return_value=(None, None, None, None)), \
                 patch.object(tasks.requests, "post", return_value=fail_resp) as post_mock:
                res = tasks.process_site_image_task(item)

            self.assertEqual(res["status"], "failed")
            self.assertEqual(res["image_id"], 45)
            self.assertEqual(os.listdir(tmp_root), [], "Temp job directory must be cleaned up")

        post_mock.assert_called_once()
        url, kwargs = post_mock.call_args[0][0], post_mock.call_args[1]
        self.assertEqual(url, config.SITE_IMAGES_FAIL_ENDPOINT_TEMPLATE.format(image_id=45))
        self.assertIn("No plate detection models could be loaded", kwargs["json"]["error"])


class TestCeleryConfigAndRouting(unittest.TestCase):
    def test_beat_schedule_and_task_routes(self):
        beat = celery_app.app.conf.beat_schedule
        self.assertIn("poll-site-images-for-plate-blur", beat)
        entry = beat["poll-site-images-for-plate-blur"]
        self.assertEqual(entry["task"], "tasks.poll_site_images_task")
        self.assertEqual(entry["schedule"], config.SITE_IMAGES_POLL_INTERVAL_SECONDS)

        routes = celery_app.app.conf.task_routes
        self.assertEqual(routes.get("tasks.poll_site_images_task"), {"queue": "site_images"})
        self.assertEqual(routes.get("tasks.process_site_image_task"), {"queue": "site_images"})


if __name__ == "__main__":
    unittest.main()
