"""Unit and static checks for single-session persistence, background jobs, and responsive UI."""

from __future__ import annotations

import ast
import base64
import importlib.util
import io
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "webui" / "app.py"
BOOT_SH_PATH = REPO_ROOT / "docker" / "boot.sh"


def _install_gradio_stub() -> types.ModuleType:
    """Install a lightweight Gradio stub so webui/app.py can be imported without Gradio installed."""
    if "gradio" in sys.modules:
        return sys.modules["gradio"]

    gr = types.ModuleType("gradio")

    def update(**kwargs):
        return {"__type__": "update", **kwargs}

    class _DummyComponent:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            self.value = kwargs.get("value")

        def __getattr__(self, _name):
            def _event(*_a, **_kw):
                return self

            return _event

    class _DummyContext(_DummyComponent):
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    class _DummyProgress:
        def __call__(self, *_args, **_kwargs):
            return None

    class _DummyBlocks(_DummyContext):
        def launch(self, **_kwargs):
            return None

    class _DummySelectData:
        index = 0

    gr.update = update
    gr.Blocks = _DummyBlocks
    gr.Tabs = _DummyContext
    gr.Tab = _DummyContext
    gr.Row = _DummyContext
    gr.Column = _DummyContext
    gr.Group = _DummyContext
    gr.Accordion = _DummyContext
    gr.State = _DummyComponent
    gr.Timer = _DummyComponent
    gr.Markdown = _DummyComponent
    gr.HTML = _DummyComponent
    gr.Dropdown = _DummyComponent
    gr.Radio = _DummyComponent
    gr.Checkbox = _DummyComponent
    gr.Slider = _DummyComponent
    gr.Number = _DummyComponent
    gr.Textbox = _DummyComponent
    gr.Button = _DummyComponent
    gr.Image = _DummyComponent
    gr.File = _DummyComponent
    gr.Gallery = _DummyComponent
    gr.Video = _DummyComponent
    gr.Progress = _DummyProgress
    gr.SelectData = _DummySelectData

    sys.modules["gradio"] = gr
    return gr


def _load_app_module():
    _install_gradio_stub()
    spec = importlib.util.spec_from_file_location("webui_app_test", APP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["webui_app_test"] = module
    spec.loader.exec_module(module)
    return module


APP = _load_app_module()


def _make_rgb(color: tuple[int, int, int] = (120, 40, 200), size=(64, 48)) -> Image.Image:
    return Image.new("RGB", size, color)


def _make_mask_data_url(size=(64, 48)) -> str:
    img = Image.new("L", size, 0)
    for x in range(10, 30):
        for y in range(10, 30):
            img.putpixel((x, y), 255)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class SingleSessionStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.state_dir = Path(self._tmp.name) / "ui_state"
        self.outside_dir = Path(self._tmp.name) / "output"
        self.outside_dir.mkdir(parents=True, exist_ok=True)
        self.store = APP.SingleSessionStore(self.state_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_settings_roundtrip_across_reload(self) -> None:
        self.store.update_settings(
            model_select=APP.MODEL_H3,
            qwen_prompt="test prompt",
            qwen_steps=26,
            qwen_realism=False,
            qwen_resolution="1280",
            h3_duration=8.5,
            viewer_limit="Alle",
        )
        reloaded = APP.SingleSessionStore(self.state_dir)
        s = reloaded.get_snapshot()["settings"]
        self.assertEqual(s["model_select"], APP.MODEL_H3)
        self.assertEqual(s["qwen_prompt"], "test prompt")
        self.assertEqual(s["qwen_steps"], 26)
        self.assertFalse(s["qwen_realism"])
        self.assertEqual(s["qwen_resolution"], 1280)
        self.assertEqual(s["h3_duration"], 8.5)
        self.assertEqual(s["viewer_limit"], "Alle")

    def test_corrupt_state_json_falls_back_cleanly(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        (self.state_dir / "state.json").write_text("{not-valid-json", encoding="utf-8")
        recovered = APP.SingleSessionStore(self.state_dir)
        s = recovered.get_snapshot()["settings"]
        self.assertEqual(s["model_select"], APP.MODEL_QWEN)
        self.assertEqual(s["qwen_mode"], APP.QWEN_MODE_STANDARD)

    def test_missing_paths_and_legacy_values_cleaned(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "settings": {
                "model_select": "nonexistent_model",
                "qwen_lora_1": "deleted_lora.safetensors",
                "h3_variant": "Qualität (10Eros-Max v1.0 raw · ohne Turbo · 20 Steps)",
                "qwen_resolution": 9999,
            },
            "inputs": {
                "qwen_image_path": str(self.state_dir / "missing.png"),
                "qwen_bulk_paths": [str(self.state_dir / "gone1.png")],
            },
            "outputs": {
                "latest_qwen_image_path": str(self.state_dir / "gone_out.png"),
                "qwen_gallery": [[str(self.state_dir / "gone_g.png"), "cap"]],
                "h3_video_path": str(self.state_dir / "gone.mp4"),
                "progress_html": APP.render_progress_html("Job", "Läuft...", 50, state="running"),
                "progress_state": "running",
            },
        }
        (self.state_dir / "state.json").write_text(json.dumps(payload), encoding="utf-8")

        reloaded = APP.SingleSessionStore(self.state_dir)
        snap = reloaded.get_snapshot()
        self.assertEqual(snap["settings"]["model_select"], APP.MODEL_QWEN)
        self.assertEqual(snap["settings"]["h3_variant"], APP.H3_VARIANT_QUALITY)
        self.assertEqual(snap["settings"]["qwen_resolution"], APP.QWEN_DEFAULT_RESOLUTION)
        self.assertIsNone(snap["inputs"]["qwen_image_path"])
        self.assertEqual(snap["inputs"]["qwen_bulk_paths"], [])
        self.assertIsNone(snap["outputs"]["latest_qwen_image_path"])
        self.assertEqual(snap["outputs"]["qwen_gallery"], [])
        self.assertIsNone(snap["outputs"]["h3_video_path"])
        self.assertEqual(snap["outputs"]["progress_state"], "idle")
        self.assertIn('data-state="idle"', snap["outputs"]["progress_html"])

    def test_input_image_and_painted_mask_roundtrip(self) -> None:
        img = _make_rgb((10, 200, 30))
        p1 = self.store.save_input_image("qwen_image", img)
        self.assertIsNotNone(p1)
        assert p1 is not None
        self.assertTrue(Path(p1).is_file())

        p2 = self.store.save_input_image("qwen_image", _make_rgb((200, 20, 30)))
        self.assertIsNotNone(p2)
        self.assertNotEqual(p1, p2)
        self.assertFalse(Path(p1).exists())
        self.assertTrue(Path(p2).is_file())

        mask_url = _make_mask_data_url()
        mp = self.store.save_painted_mask_data_url(mask_url)
        self.assertIsNotNone(mp)
        restored_url = self.store.get_painted_mask_data_url()
        self.assertTrue(restored_url.startswith("data:image/png;base64,"))
        bg_url = self.store.get_mask_editor_bg_data_url()
        self.assertTrue(bg_url.startswith("data:image/jpeg;base64,"))

        self.store.save_painted_mask_data_url("")
        self.assertEqual(self.store.get_painted_mask_data_url(), "")
        self.assertIsNone(self.store.get_snapshot()["inputs"]["qwen_mask_painted_path"])

    def test_bulk_files_save_and_clear(self) -> None:
        src1 = self.outside_dir / "a.png"
        src2 = self.outside_dir / "b.png"
        _make_rgb((255, 0, 0)).save(src1)
        _make_rgb((0, 255, 0)).save(src2)
        saved = self.store.save_bulk_files([str(src1), str(src2)])
        self.assertEqual(len(saved), 2)
        for p in saved:
            self.assertTrue(Path(p).is_file())
        # Calling save_bulk_files again with the already-persisted paths is idempotent
        saved_again = self.store.save_bulk_files(saved)
        self.assertEqual(saved_again, saved)
        for p in saved_again:
            self.assertTrue(Path(p).is_file())
            self.assertNotIn("001_001_", Path(p).name)
        self.store.clear_bulk_files()
        self.assertEqual(self.store.get_snapshot()["inputs"]["qwen_bulk_paths"], [])
        self.assertTrue(src1.is_file())
        self.assertTrue(src2.is_file())

    def test_reset_leaves_output_dir_untouched(self) -> None:
        keep_file = self.outside_dir / "keep_me.png"
        _make_rgb().save(keep_file)
        self.store.update_settings(qwen_prompt="custom", qwen_steps=42)
        self.store.save_input_image("qwen_image", _make_rgb())
        fresh = self.store.reset_inputs_and_settings()
        self.assertEqual(fresh["settings"]["qwen_prompt"], "")
        self.assertEqual(fresh["settings"]["qwen_steps"], APP.QWEN_DEFAULT_STEPS)
        self.assertIsNone(fresh["inputs"]["qwen_image_path"])
        self.assertTrue(keep_file.is_file())


class SingleSessionJobManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.state_dir = Path(self._tmp.name) / "ui_state"
        self.store = APP.SingleSessionStore(self.state_dir)
        self.mgr = APP.SingleSessionJobManager(self.store)
        self._orig_store = APP._SESSION_STORE
        self._orig_mgr = APP._JOB_MANAGER
        APP._SESSION_STORE = self.store
        APP._JOB_MANAGER = self.mgr

    def tearDown(self) -> None:
        self.mgr.wait_for_idle(timeout=3.0)
        APP._SESSION_STORE = self._orig_store
        APP._JOB_MANAGER = self._orig_mgr
        self._tmp.cleanup()

    def _start_qwen_args(self) -> dict:
        return {
            "unet_name": APP.QWEN_UNET_BF16,
            "realism_boost": True,
            "inpaint_mode": APP.QWEN_MODE_STANDARD,
            "primary_image": _make_rgb(),
            "bulk_files": None,
            "painted_mask_data": "",
            "mask_override": None,
            "mask_prompt": "clothing",
            "mask_index": "",
            "mask_blur": 16,
            "mask_grow": 8,
            "ref_image": None,
            "prompt_text": "hello",
            "negative_prompt": "",
            "lora_1": "None",
            "strength_1": 1.0,
            "lora_2": "None",
            "strength_2": 1.0,
            "steps": 8,
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "cfg_norm_strength": 1.0,
            "denoise": 1.0,
            "seed_input": -1,
            "num_generations": 2,
            "resolution": 0,
            "cache_dtype": "default",
        }

    def test_qwen_background_job_revs_and_sync_tick(self) -> None:
        img1 = _make_rgb((10, 10, 200))
        img2 = _make_rgb((200, 10, 10))
        tmp_zip = Path(self._tmp.name) / "bulk.zip"
        tmp_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
        step_gate = threading.Event()

        def fake_run_qwen_edit(**_kwargs):
            yield (
                APP.gr.update(),
                APP.gr.update(),
                APP.gr.update(),
                APP.gr.update(),
                APP.gr.update(value=None, visible=False),
                APP.render_progress_html("Qwen", "Step 1/2", 25.0, state="running"),
                "Running step 1",
            )
            step_gate.set()
            yield (
                img1,
                [(img1, "cap 1")],
                img1,
                APP.gr.update(),
                APP.gr.update(),
                APP.render_progress_html("Qwen", "1/2 fertig", 50.0, state="running"),
                "Done 1/2",
            )
            yield (
                img2,
                [(img1, "cap 1"), (img2, "cap 2")],
                img2,
                APP.gr.update(),
                APP.gr.update(value=str(tmp_zip), visible=True),
                APP.render_progress_html("Qwen", "2/2 fertig", 100.0, state="done"),
                "OK (2/2)",
            )

        with mock.patch.object(APP, "run_qwen_edit", side_effect=fake_run_qwen_edit):
            self.mgr.start_qwen_edit(**self._start_qwen_args())
            self.assertTrue(self.mgr.wait_for_idle(timeout=5.0))

        live = self.mgr.get_live_state()
        self.assertGreaterEqual(live["status_rev"], 3)
        self.assertGreaterEqual(live["media_rev"], 2)
        latest_p = live["outputs"]["latest_qwen_image_path"]
        self.assertIsNotNone(latest_p)
        self.assertTrue(Path(latest_p).is_file())
        self.assertTrue(Path(latest_p).name.endswith("_002.png"), latest_p)
        self.assertEqual(len(list((self.state_dir / "results").glob("qwen_latest_*.png"))), 1)
        self.assertEqual(len(live["outputs"]["qwen_gallery"]), 2)
        self.assertTrue(Path(live["outputs"]["qwen_bulk_zip_path"]).is_file())

        # Sync tick with matching revs -> all no-op updates (anti-flicker)
        same_sync = {
            "status_rev": live["status_rev"],
            "media_rev": live["media_rev"],
            "enhance_rev": live["enhance_rev"],
        }
        noop = APP.on_studio_sync_tick(same_sync)
        for item in noop:
            self.assertTrue(APP._is_gr_update(item))
            self.assertNotIn("value", item)

        # Sync tick with stale status_rev only -> media stays no-op
        stale_status = {
            "status_rev": live["status_rev"] - 1,
            "media_rev": live["media_rev"],
            "enhance_rev": live["enhance_rev"],
        }
        status_only = APP.on_studio_sync_tick(stale_status)
        self.assertNotIn("value", status_only[0])  # latest image
        self.assertNotIn("value", status_only[1])  # gallery
        self.assertEqual(status_only[6], "OK (2/2)")

        # Sync tick with stale media_rev -> delivers media updates
        stale_media = {
            "status_rev": live["status_rev"],
            "media_rev": live["media_rev"] - 1,
            "enhance_rev": live["enhance_rev"],
        }
        media_upd = APP.on_studio_sync_tick(stale_media)
        self.assertEqual(media_upd[0]["value"], live["outputs"]["latest_qwen_image_path"])
        self.assertEqual(len(media_upd[1]["value"]), 2)
        self.assertTrue(media_upd[3]["visible"])

    def test_rejects_second_parallel_job_and_guards_vram_free(self) -> None:
        release = threading.Event()

        def blocking_qwen(**_kwargs):
            yield (
                APP.gr.update(),
                APP.gr.update(),
                APP.gr.update(),
                APP.gr.update(),
                APP.gr.update(),
                APP.render_progress_html("Qwen", "Läuft...", 10.0, state="running"),
                "Läuft...",
            )
            release.wait(timeout=3.0)
            yield (
                APP.gr.update(),
                APP.gr.update(),
                APP.gr.update(),
                APP.gr.update(),
                APP.gr.update(),
                APP.render_progress_html("Qwen", "Fertig", 100.0, state="done"),
                "Fertig",
            )

        with mock.patch.object(APP, "run_qwen_edit", side_effect=blocking_qwen):
            self.mgr.start_qwen_edit(**self._start_qwen_args())
            time.sleep(0.05)
            self.assertTrue(self.mgr.is_running())

            _, busy_msg = self.mgr.start_qwen_edit(**self._start_qwen_args())
            self.assertIn("läuft bereits", busy_msg)

            with mock.patch.object(APP, "free_comfyui_vram") as mock_free:
                APP.on_model_change(APP.MODEL_H3, APP.MODEL_QWEN, APP.QWEN_MODE_STANDARD)
                APP.on_qwen_unet_change(APP.QWEN_UNET_INT8)
                mock_free.assert_not_called()

            release.set()
            self.assertTrue(self.mgr.wait_for_idle(timeout=5.0))

    def test_cross_device_cancel_stops_background_job(self) -> None:
        started_ev = threading.Event()

        def cancellable_qwen(**kwargs):
            cancel_ev = APP._get_cancel_event(kwargs["session_id"])
            started_ev.set()
            for _ in range(50):
                if cancel_ev.is_set():
                    yield (
                        APP.gr.update(),
                        APP.gr.update(),
                        APP.gr.update(),
                        APP.gr.update(),
                        APP.gr.update(),
                        APP.render_progress_html("Qwen", "Abgebrochen", 0.0, state="cancelled"),
                        "SOFORT ABGEBROCHEN",
                    )
                    return
                time.sleep(0.02)

        with (
            mock.patch.object(APP, "run_qwen_edit", side_effect=cancellable_qwen),
            mock.patch.object(APP, "interrupt_comfyui", return_value=(True, "ok")) as mock_int,
        ):
            self.mgr.start_qwen_edit(**self._start_qwen_args())
            self.assertTrue(started_ev.wait(timeout=2.0))
            msg = APP.request_cancel()
            self.assertIn("Sofort-Abbruch", msg)
            mock_int.assert_called_once()
            self.assertTrue(self.mgr.wait_for_idle(timeout=3.0))

        self.assertIn("ABGEBROCHEN", self.mgr.get_live_state()["status_text"])

    def test_h3_video_persists_and_survives_load(self) -> None:
        tmp_mp4 = Path(self._tmp.name) / "clip.mp4"
        tmp_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")

        def fake_h3(**_kwargs):
            yield (
                str(tmp_mp4),
                APP.render_progress_html("H3", "Video fertig", 100.0, state="done"),
                "OK (H3)",
            )

        with mock.patch.object(APP, "run_h3_i2v", side_effect=fake_h3):
            self.mgr.start_h3_i2v(
                _make_rgb(), None, "walk", "", "", APP.H3_VARIANT_TURBO, True,
                5.0, APP.H3_RES_480P, APP.H3_ASPECT_AUTO, 8, 1.0, "euler", "simple", -1,
            )
            self.assertTrue(self.mgr.wait_for_idle(timeout=5.0))

        saved_vid = self.store.get_snapshot()["outputs"]["h3_video_path"]
        self.assertIsNotNone(saved_vid)
        assert saved_vid is not None
        self.assertTrue(Path(saved_vid).is_file())
        self.assertIn("results", str(saved_vid))

        load_tuple = APP.on_studio_load()
        self.assertEqual(load_tuple[8]["value"], saved_vid)

    def test_h3_enhance_updates_prompts_and_revs(self) -> None:
        def fake_enhance(**_kwargs):
            yield APP.gr.update(), APP.gr.update(), "Lade VLM..."
            yield (
                APP.gr.update(value="Enhanced video prompt"),
                APP.gr.update(value="Soft room tone"),
                "Prompt verbessert",
            )

        with mock.patch.object(APP, "enhance_h3_prompt", side_effect=fake_enhance):
            self.mgr.start_h3_enhance(_make_rgb(), None, "short", "", 5.0, True)
            self.assertTrue(self.mgr.wait_for_idle(timeout=5.0))

        live = self.mgr.get_live_state()
        self.assertEqual(live["enhance_rev"], 1)
        self.assertEqual(live["h3_prompt"], "Enhanced video prompt")
        self.assertEqual(live["h3_audio_prompt"], "Soft room tone")

        upd = APP.on_studio_sync_tick({"status_rev": live["status_rev"], "media_rev": live["media_rev"], "enhance_rev": 0})
        self.assertEqual(upd[7]["value"], "Enhanced video prompt")
        self.assertEqual(upd[8]["value"], "Soft room tone")

        # Initial uninitialized client sync (enhance_rev == -1) must not overwrite prompt inputs
        init_upd = APP.on_studio_sync_tick({"status_rev": live["status_rev"], "media_rev": live["media_rev"], "enhance_rev": -1})
        self.assertNotIn("value", init_upd[7])
        self.assertNotIn("value", init_upd[8])

    def test_preset_and_turbo_persist_dropdown_component_values_as_json(self) -> None:
        APP._apply_qwen_preset_and_persist("turbonu", 0.75)
        reloaded = APP.SingleSessionStore(self.state_dir)
        s = reloaded.get_snapshot()["settings"]
        self.assertIsInstance(s["qwen_lora_1"], str)
        self.assertIsInstance(s["qwen_lora_2"], str)
        self.assertIsInstance(s["qwen_unet"], str)
        self.assertEqual(s["qwen_steps"], 8)

        APP._toggle_qwen_turbo_and_persist(True)
        reloaded2 = APP.SingleSessionStore(self.state_dir)
        s2 = reloaded2.get_snapshot()["settings"]
        self.assertIsInstance(s2["qwen_lora_2"], str)
        self.assertTrue(s2["qwen_turbo"])
        self.assertEqual(s2["qwen_steps"], APP.QWEN_TURBO_STEPS)

    def test_send_qwen_image_to_video_reads_from_store_after_reload(self) -> None:
        out_path = self.store.save_result_image("qwen_latest_abc.png", _make_rgb((12, 34, 56)))
        self.store.update_outputs(latest_qwen_image_path=out_path)
        with mock.patch.object(APP, "free_comfyui_vram", return_value=(True, "ok")):
            res = APP.send_qwen_image_to_video(None)
        self.assertEqual(res[0]["value"], APP.MODEL_H3)
        self.assertIsInstance(res[1]["value"], Image.Image)
        self.assertEqual(self.store.get_snapshot()["settings"]["model_select"], APP.MODEL_H3)
        self.assertIsNotNone(self.store.get_snapshot()["inputs"]["h3_image_path"])


class StaticHygieneTests(unittest.TestCase):
    def test_no_change_listeners_on_guarded_components(self) -> None:
        tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
        forbidden = {
            "model_select",
            "qwen_unet_in",
            "qwen_mode_in",
            "h3_audio_enabled_in",
            "qwen_image_in",
            "qwen_ref_image_in",
            "qwen_mask_override_in",
            "h3_image_in",
            "h3_last_image_in",
            "viewer_limit_in",
            "viewer_autorefresh_in",
        }
        violations = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "change"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in forbidden
            ):
                violations.append(f"{node.func.value.id}.change at line {node.lineno}")
        self.assertEqual(violations, [], f"Forbidden .change() listeners found: {violations}")

    def test_allowed_paths_includes_ui_state_dir(self) -> None:
        src = APP_PATH.read_text(encoding="utf-8")
        self.assertIn('str(UI_STATE_DIR)', src)
        self.assertIn('UI_STATE_DIR.mkdir(parents=True, exist_ok=True)', src)

    def test_boot_sh_strict_lf(self) -> None:
        raw = BOOT_SH_PATH.read_bytes()
        self.assertNotIn(b"\r", raw, "docker/boot.sh contains CRLF line endings!")
        self.assertIn(b"UI_STATE_DIR", raw)


class H3TextEncoderSelectionTests(unittest.TestCase):
    def _load_download_models(self):
        dl_path = REPO_ROOT / "docker" / "download_models.py"
        spec = importlib.util.spec_from_file_location("download_models_test", dl_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _mock_h3_object_info(self, clip_opts: list[str]) -> dict:
        return {
            "UNETLoader": {
                "input": {
                    "required": {
                        "unet_name": [[APP.H3_MODEL_TURBO]],
                        "weight_dtype": [["default"]],
                    }
                }
            },
            "CLIPLoader": {
                "input": {
                    "required": {
                        "clip_name": [clip_opts],
                        "type": [["qwen_image", "minimax"]],
                        "device": [["default"]],
                    }
                }
            },
            "VAELoader": {
                "input": {
                    "required": {
                        "vae_name": [[APP.H3_DEFAULT_VIDEO_VAE, APP.H3_DEFAULT_AUDIO_VAE]],
                    }
                }
            },
            "LoadImage": {"input": {"required": {"image": [["first.png"]]}}},
            "MiniMaxH3ImageToVideo": {
                "input": {
                    "required": {
                        "clip": ["CLIP"],
                        "vae": ["VAE"],
                        "prompt": ["STRING"],
                        "width": ["INT"],
                        "height": ["INT"],
                        "length": ["INT"],
                    },
                    "optional": {
                        "first_frame": ["IMAGE"],
                        "last_frame": ["IMAGE"],
                    },
                }
            },
            "BasicGuider": {"input": {"required": {"model": ["MODEL"], "conditioning": ["CONDITIONING"]}}},
            "RandomNoise": {"input": {"required": {"noise_seed": ["INT"]}}},
            "KSamplerSelect": {"input": {"required": {"sampler_name": [["euler", "res_multistep"]]}}},
            "BasicScheduler": {
                "input": {
                    "required": {
                        "model": ["MODEL"],
                        "scheduler": [["simple"]],
                        "steps": ["INT"],
                        "denoise": ["FLOAT"],
                    }
                }
            },
            "SamplerCustomAdvanced": {
                "input": {
                    "required": {
                        "noise": ["NOISE"],
                        "guider": ["GUIDER"],
                        "sampler": ["SAMPLER"],
                        "sigmas": ["SIGMAS"],
                        "latent_image": ["LATENT"],
                    }
                }
            },
            "VAEDecode": {"input": {"required": {"samples": ["LATENT"], "vae": ["VAE"]}}},
            "VAEDecodeAudio": {"input": {"required": {"samples": ["LATENT"], "vae": ["VAE"]}}},
            "CreateVideo": {
                "input": {
                    "required": {"images": ["IMAGE"], "fps": ["FLOAT"]},
                    "optional": {"audio": ["AUDIO"]},
                }
            },
            "SaveVideo": {
                "input": {
                    "required": {
                        "video": ["VIDEO"],
                        "filename_prefix": ["STRING"],
                        "format": [["mp4", "auto"]],
                        "codec": [["h264", "auto"]],
                    }
                }
            },
        }

    def _build_graph(self, clip_opts: list[str]) -> dict:
        return APP.build_h3_i2v_graph(
            object_info=self._mock_h3_object_info(clip_opts),
            model_file=APP.H3_MODEL_TURBO,
            first_image_name="first.png",
            prompt="test motion",
            width=512,
            height=512,
            length=22,
            steps=8,
            cfg=1.0,
            sampler="euler",
            scheduler="simple",
            seed=42,
            enable_audio=True,
        )

    def test_download_models_and_app_match_ultra_heretic(self) -> None:
        dl = self._load_download_models()
        expected_repo = "ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot"
        expected_file = "qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors"
        expected_dest = f"text_encoders/{expected_file}"

        self.assertEqual(APP.H3_DEFAULT_TEXT_ENCODER, expected_file)
        self.assertEqual(dl.KNOWN_SIZES.get(expected_file), 26363476151)
        self.assertIn((expected_repo, expected_file, expected_dest, ""), dl.HF_ASSETS_H3)
        self.assertNotIn("qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", dl.KNOWN_SIZES)

    def test_prefers_ultra_heretic_over_8b_and_nvfp4(self) -> None:
        heretic = "qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors"
        nvfp4 = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
        qwen8b = "qwen3vl_8b_int8_convrot.safetensors"

        graph = self._build_graph([qwen8b, nvfp4, heretic])
        self.assertEqual(graph[APP.H3_NODE_CLIP]["inputs"]["clip_name"], heretic)

    def test_matches_ultra_heretic_in_subfolder(self) -> None:
        sub = "H3/qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors"
        qwen8b = "qwen3vl_8b_int8_convrot.safetensors"

        graph = self._build_graph([qwen8b, sub])
        self.assertEqual(graph[APP.H3_NODE_CLIP]["inputs"]["clip_name"], sub)

    def test_falls_back_to_nvfp4_when_only_nvfp4_present(self) -> None:
        nvfp4 = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
        qwen8b = "qwen3vl_8b_int8_convrot.safetensors"

        graph = self._build_graph([qwen8b, nvfp4])
        self.assertEqual(graph[APP.H3_NODE_CLIP]["inputs"]["clip_name"], nvfp4)

    def test_rejects_only_qwen_8b_encoder(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            self._build_graph(["qwen3vl_8b_int8_convrot.safetensors"])
        self.assertIn(APP.H3_DEFAULT_TEXT_ENCODER, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
