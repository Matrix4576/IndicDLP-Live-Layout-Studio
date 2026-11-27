import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image

import app


class TaskJsonExportTests(unittest.TestCase):
    def test_single_page_export_matches_label_studio_task_shape(self):
        page = Image.new("RGB", (100, 200), "white")
        detections = [
            {"label": "paragraph", "box": [10, 20, 60, 100]},
            {"label": "image", "box": [5, 120, 90, 190]},
        ]

        exported = app.build_task_export(
            7,
            "194901028 page 001",
            "194901028 page 001.jpg",
            page,
            detections,
            {0: "sample OCR"},
        )
        parsed = json.loads(json.dumps(exported, ensure_ascii=False))

        self.assertIsInstance(parsed, list)
        self.assertEqual(len(parsed), 1)
        task = parsed[0]
        self.assertEqual(task["data"], {
            "image": "https://huggingface.co/datasets/Matrix44/batch_03/resolve/main/194901028%20page%20001.jpg",
            "filename": "194901028 page 001.jpg",
            "page_number": 1,
        })
        self.assertEqual(task["id"], 7)
        self.assertEqual(len(task["annotations"]), 1)
        annotation = task["annotations"][0]
        self.assertEqual(annotation["task"], 7)
        self.assertEqual(annotation["result_count"], 2)
        self.assertEqual([r["from_name"] for r in annotation["result"]], ["label", "ocr", "label"])
        self.assertEqual([r["type"] for r in annotation["result"]], ["rectanglelabels", "textarea", "rectanglelabels"])
        self.assertEqual(annotation["result"][0]["value"]["rectanglelabels"], ["BodyText"])
        self.assertEqual(annotation["result"][1]["value"]["text"], ["sample OCR"])
        self.assertEqual(annotation["result"][2]["value"]["rectanglelabels"], ["Image"])
        self.assertEqual(annotation["result"][0]["id"], annotation["result"][1]["id"])
        self.assertIsNone(task["project"])
        self.assertIsNone(annotation["completed_by"])

    def test_gemini_ocr_uses_native_async_client_and_closes_it(self):
        async def check_request():
            with patch("google.genai.Client") as client_factory:
                client = client_factory.return_value
                client.aio.models.generate_content = AsyncMock(
                    return_value=type("Response", (), {"text": "  text  "})()
                )
                client.aio.aclose = AsyncMock()
                result = await app.gemini_ocr_async(b"jpeg", "paragraph", "mock-model", "fake-key", 1, 1)
                self.assertEqual(result, "text")
                client.aio.models.generate_content.assert_awaited_once()
                client.aio.aclose.assert_awaited_once()
                client_factory.assert_called_once()

        asyncio.run(check_request())


if __name__ == "__main__":
    unittest.main()
