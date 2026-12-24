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
    gr.CheckboxGroup = _DummyComponent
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
            "h3_two_pass_in",
            "h3_face_fix_in",
            "h3_cond_mode_in",
            "qwen_image_in",
            "qwen_ref_image_in",
            "qwen_mask_override_in",
            "h3_image_in",
            "h3_last_image_in",
            "h3_ref_image_in",
            "viewer_limit_in",
            "viewer_autorefresh_in",
            "viewer_direct_delete_in",
            "viewer_bulk_select_in",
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
        self.assertIn(b"latent_upscale_models", raw)
        self.assertIn(b"face_fix", raw)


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


class H3TwoPassAndRef2VATests(unittest.TestCase):
    def _load_download_models(self):
        dl_path = REPO_ROOT / "docker" / "download_models.py"
        spec = importlib.util.spec_from_file_location("download_models_h3_2p", dl_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _mock_full_h3_object_info(
        self, upscaler_opts: list[str] | None = None
    ) -> dict:
        if upscaler_opts is None:
            upscaler_opts = [APP.H3_DEFAULT_LATENT_UPSCALER]
        return {
            "UNETLoader": {
                "input": {
                    "required": {
                        "unet_name": [[APP.H3_MODEL_TURBO, APP.H3_MODEL_QUALITY]],
                        "weight_dtype": [["default"]],
                    }
                }
            },
            "CLIPLoader": {
                "input": {
                    "required": {
                        "clip_name": [[APP.H3_DEFAULT_TEXT_ENCODER]],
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
            "LoadImage": {
                "input": {
                    "required": {
                        "image": [["first.png", "last.png", "face.png"]],
                    }
                }
            },
            "MiniMaxH3SigmaShift": {
                "input": {
                    "required": {
                        "model": ["MODEL"],
                        "shift_video": ["FLOAT"],
                        "shift_audio": ["FLOAT"],
                    }
                }
            },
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
            "MiniMaxH3ReferenceToVideo": {
                "input": {
                    "required": {
                        "clip": ["CLIP"],
                        "prompt": ["STRING"],
                        "width": ["INT"],
                        "height": ["INT"],
                        "length": ["INT"],
                        "ref_image_size": [["match", "max"]],
                    },
                    "optional": {
                        "vae": ["VAE"],
                        "audio_vae": ["VAE"],
                        "ref_images": [
                            "COMFY_AUTOGROW_V3",
                            {
                                "template": {
                                    "input": {"required": {"ref_image": ["IMAGE"]}},
                                    "prefix": "ref_image_",
                                    "min": 0,
                                    "max": 9,
                                }
                            },
                        ],
                    },
                }
            },
            "MiniMaxH3AddGuide": {
                "input": {
                    "required": {
                        "positive": ["CONDITIONING"],
                        "latent": ["LATENT"],
                        "frame_idx": ["INT"],
                    },
                    "optional": {
                        "vae": ["VAE"],
                        "audio_vae": ["VAE"],
                        "image": ["IMAGE"],
                        "audio": ["AUDIO"],
                    },
                }
            },
            "LatentUpscaleModelLoader": {
                "input": {
                    "required": {
                        "model_name": [upscaler_opts],
                    }
                }
            },
            "MiniMaxH3LatentUpscaleWithModel": {
                "input": {
                    "required": {
                        "model": ["LATENT_UPSCALE_MODEL"],
                        "samples": ["LATENT"],
                        "width": ["INT"],
                        "height": ["INT"],
                    }
                }
            },
            "CLIPTextEncode": {
                "input": {
                    "required": {
                        "clip": ["CLIP"],
                        "text": ["STRING"],
                    }
                }
            },
            "CFGGuider": {
                "input": {
                    "required": {
                        "model": ["MODEL"],
                        "positive": ["CONDITIONING"],
                        "negative": ["CONDITIONING"],
                        "cfg": ["FLOAT"],
                    }
                }
            },
            "BasicGuider": {
                "input": {
                    "required": {
                        "model": ["MODEL"],
                        "conditioning": ["CONDITIONING"],
                    }
                }
            },
            "RandomNoise": {"input": {"required": {"noise_seed": ["INT"]}}},
            "KSamplerSelect": {
                "input": {"required": {"sampler_name": [["euler", "res_multistep", "lcm"]]}}
            },
            "BasicScheduler": {
                "input": {
                    "required": {
                        "model": ["MODEL"],
                        "scheduler": [["simple", "sgm_uniform", "beta"]],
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

    def test_download_models_includes_latent_upscaler(self) -> None:
        dl = self._load_download_models()
        fname = "minimax_h3_latent_upscaler_3d_v1_bf16.safetensors"
        expected = (
            "Comfy-Org/MiniMax-H3",
            fname,
            f"latent_upscale_models/{fname}",
            "",
        )
        self.assertEqual(dl.KNOWN_SIZES.get(fname), 690592992)
        self.assertIn(expected, dl.HF_ASSETS_H3)
        self.assertEqual(APP.H3_DEFAULT_LATENT_UPSCALER, fname)

    def test_compute_two_pass_dimensions_grid_and_ratios(self) -> None:
        img = _make_rgb(size=(1280, 720))
        for res in (APP.H3_RES_480P, APP.H3_RES_720P, APP.H3_RES_1080P):
            for aspect in (
                APP.H3_ASPECT_AUTO,
                APP.H3_ASPECT_16_9,
                APP.H3_ASPECT_9_16,
                APP.H3_ASPECT_1_1,
            ):
                (w1, h1), (w2, h2) = APP.compute_h3_two_pass_dimensions(img, res, aspect)
                self.assertNotEqual((w1, h1), (w2, h2))
                for val in (w1, h1, w2, h2):
                    self.assertEqual(val % 32, 0)
                    self.assertGreaterEqual(val, 256)
                self.assertGreater(w2 * h2, w1 * h1)
                if res == APP.H3_RES_1080P:
                    self.assertLessEqual(w2 * h2, APP.H3_MAX_PIXELS_2PASS + 1)
                else:
                    self.assertLessEqual(w2 * h2, APP.H3_MAX_PIXELS + 1)

    def test_sigma_inversion_matches_shift_12(self) -> None:
        for target in (0.15, 0.25, 0.30, 0.45, 0.60):
            d = APP._h3_sigma_to_basic_denoise(target, 12.0)
            reconstructed = (12.0 * d) / (1.0 + (12.0 - 1.0) * d)
            self.assertAlmostEqual(reconstructed, target, places=4)
            self.assertGreater(d, 0.0)
            self.assertLess(d, target)

    def test_resolve_cond_mode_auto_and_explicit(self) -> None:
        self.assertEqual(APP.resolve_h3_cond_mode(APP.H3_COND_MODE_AUTO, False, False), "i2v")
        self.assertEqual(
            APP.resolve_h3_cond_mode(APP.H3_COND_MODE_AUTO, True, False), "ref2va_anchor"
        )
        self.assertEqual(
            APP.resolve_h3_cond_mode(APP.H3_COND_MODE_AUTO, False, True), "ref2va_anchor"
        )
        self.assertEqual(APP.resolve_h3_cond_mode(APP.H3_COND_MODE_I2V, True, True), "i2v")
        self.assertEqual(
            APP.resolve_h3_cond_mode(APP.H3_COND_MODE_REF2VA_PURE, False, False),
            "ref2va_pure",
        )

    def test_two_pass_i2v_graph_wires_shift_upscaler_and_audio_from_pass1(self) -> None:
        graph = APP.build_h3_i2v_graph(
            object_info=self._mock_full_h3_object_info(),
            model_file=APP.H3_MODEL_TURBO,
            first_image_name="first.png",
            last_image_name="last.png",
            prompt="gentle camera push-in",
            width=864,
            height=480,
            length=124,
            steps=8,
            cfg=1.0,
            sampler="euler",
            scheduler="simple",
            seed=100,
            enable_audio=True,
            cond_mode="i2v",
            two_pass=True,
            upscale_width=1280,
            upscale_height=736,
            pass2_steps=4,
            pass2_denoise=0.30,
        )
        self.assertEqual(graph[APP.H3_NODE_SHIFT]["class_type"], "MiniMaxH3SigmaShift")
        self.assertEqual(graph[APP.H3_NODE_SHIFT]["inputs"]["shift_video"], 12.0)
        self.assertEqual(graph[APP.H3_NODE_SHIFT]["inputs"]["shift_audio"], 3.0)
        self.assertEqual(graph[APP.H3_NODE_GUIDER]["inputs"]["model"], [APP.H3_NODE_SHIFT, 0])
        self.assertEqual(
            graph[APP.H3_NODE_UPSCALER_LOAD]["class_type"], "LatentUpscaleModelLoader"
        )
        self.assertEqual(
            graph[APP.H3_NODE_UPSCALER_LOAD]["inputs"]["model_name"],
            APP.H3_DEFAULT_LATENT_UPSCALER,
        )
        self.assertEqual(
            graph[APP.H3_NODE_UPSCALE]["class_type"], "MiniMaxH3LatentUpscaleWithModel"
        )
        self.assertEqual(graph[APP.H3_NODE_UPSCALE]["inputs"]["width"], 1280)
        self.assertEqual(graph[APP.H3_NODE_UPSCALE]["inputs"]["height"], 736)
        self.assertEqual(graph[APP.H3_NODE_I2V_P2]["class_type"], "MiniMaxH3ImageToVideo")
        self.assertEqual(graph[APP.H3_NODE_I2V_P2]["inputs"]["width"], 1280)
        self.assertEqual(graph[APP.H3_NODE_I2V_P2]["inputs"]["height"], 736)
        self.assertEqual(graph[APP.H3_NODE_NOISE_P2]["inputs"]["noise_seed"], 101)
        self.assertAlmostEqual(
            graph[APP.H3_NODE_SCHEDULER_P2]["inputs"]["denoise"],
            APP._h3_sigma_to_basic_denoise(0.30, 12.0),
            places=5,
        )
        self.assertEqual(
            graph[APP.H3_NODE_VAE_DECODE]["inputs"]["samples"], [APP.H3_NODE_SAMPLER_P2, 0]
        )
        self.assertEqual(
            graph[APP.H3_NODE_VAE_DECODE_AUDIO]["inputs"]["samples"],
            [APP.H3_NODE_SAMPLER, 0],
        )

    def test_two_pass_ref2va_anchor_graph_with_face_ref(self) -> None:
        graph = APP.build_h3_i2v_graph(
            object_info=self._mock_full_h3_object_info(),
            model_file=APP.H3_MODEL_QUALITY,
            first_image_name="first.png",
            last_image_name="last.png",
            ref_image_name="face.png",
            prompt="she smiles slightly",
            width=864,
            height=480,
            length=124,
            steps=20,
            cfg=3.5,
            sampler="res_multistep",
            scheduler="simple",
            seed=7,
            enable_audio=True,
            cond_mode="ref2va_anchor",
            ref_image_size="max",
            two_pass=True,
            upscale_width=1280,
            upscale_height=736,
            pass2_steps=6,
            pass2_denoise=0.30,
        )
        r2v = graph[APP.H3_NODE_I2V]
        self.assertEqual(r2v["class_type"], "MiniMaxH3ReferenceToVideo")
        self.assertEqual(r2v["inputs"]["ref_image_size"], "max")
        self.assertEqual(r2v["inputs"]["ref_images.ref_image_1"], [APP.H3_NODE_FIRST_FRAME, 0])
        self.assertEqual(r2v["inputs"]["ref_images.ref_image_2"], [APP.H3_NODE_REF_IMAGE, 0])
        self.assertIn("<Picture 1>", r2v["inputs"]["prompt"])
        self.assertIn("<Picture 2>", r2v["inputs"]["prompt"])
        self.assertEqual(graph[APP.H3_NODE_ADD_GUIDE_FIRST]["class_type"], "MiniMaxH3AddGuide")
        self.assertEqual(graph[APP.H3_NODE_ADD_GUIDE_FIRST]["inputs"]["frame_idx"], 0)
        self.assertEqual(graph[APP.H3_NODE_ADD_GUIDE_LAST]["inputs"]["frame_idx"], -1)
        # Pass 2 anchors must branch off the clean MiniMaxH3ReferenceToVideo output
        self.assertEqual(
            graph[APP.H3_NODE_ADD_GUIDE_FIRST_P2]["inputs"]["positive"],
            [APP.H3_NODE_I2V, 0],
        )
        self.assertEqual(
            graph[APP.H3_NODE_ADD_GUIDE_FIRST_P2]["inputs"]["latent"],
            [APP.H3_NODE_UPSCALE, 0],
        )
        self.assertEqual(graph[APP.H3_NODE_GUIDER]["class_type"], "CFGGuider")
        self.assertEqual(graph[APP.H3_NODE_GUIDER_P2]["class_type"], "CFGGuider")
        self.assertEqual(
            graph[APP.H3_NODE_GUIDER_P2]["inputs"]["positive"],
            [APP.H3_NODE_ADD_GUIDE_LAST_P2, 0],
        )

    def test_two_pass_errors_cleanly_without_upscaler_model(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            APP.build_h3_i2v_graph(
                object_info=self._mock_full_h3_object_info(upscaler_opts=[]),
                model_file=APP.H3_MODEL_TURBO,
                first_image_name="first.png",
                prompt="test",
                width=864,
                height=480,
                length=22,
                steps=8,
                cfg=1.0,
                sampler="euler",
                scheduler="simple",
                seed=1,
                enable_audio=False,
                two_pass=True,
                upscale_width=1280,
                upscale_height=736,
            )
        self.assertIn(APP.H3_DEFAULT_LATENT_UPSCALER, str(ctx.exception))

    def test_studio_load_tuple_count_and_legacy_resolution_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "ui_state"
            state_dir.mkdir(parents=True, exist_ok=True)
            (state_dir / "state.json").write_text(
                json.dumps({"settings": {"h3_resolution": "720p (scharf, langsam)"}}),
                encoding="utf-8",
            )
            store = APP.SingleSessionStore(state_dir)
            s = store.get_snapshot()["settings"]
            self.assertEqual(s["h3_resolution"], APP.H3_RES_720P)
            self.assertTrue(s["h3_two_pass"])
            self.assertEqual(s["h3_cond_mode"], APP.H3_COND_MODE_AUTO)
            self.assertEqual(s["h3_ref_image_size"], "max")

        tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
        outputs_len = None
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "studio_load_outputs"
                and isinstance(node.value, ast.List)
            ):
                outputs_len = len(node.value.elts)
                break
        self.assertIsNotNone(outputs_len)
        self.assertEqual(len(APP.on_studio_load()), outputs_len)


_HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class FaceFixTests(unittest.TestCase):
    def _load_face_fix(self):
        ff_path = REPO_ROOT / "webui" / "face_fix.py"
        spec = importlib.util.spec_from_file_location("face_fix_unit_test", ff_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["face_fix_unit_test"] = module
        spec.loader.exec_module(module)
        return module

    def _load_download_models(self):
        dl_path = REPO_ROOT / "docker" / "download_models.py"
        spec = importlib.util.spec_from_file_location("download_models_ff_test", dl_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _basis_vec(self, *components: tuple[int, float]):
        import numpy as np

        v = np.zeros(512, dtype=np.float32)
        for idx, val in components:
            v[idx] = val
        return v / float(np.linalg.norm(v))

    def test_download_models_includes_all_face_fix_onnx_models(self) -> None:
        dl = self._load_download_models()
        expected = {
            "det_10g.onnx": 16923827,
            "w600k_r50.onnx": 174383860,
            "inswapper_128.onnx": 554253681,
            "GFPGANv1.4.onnx": 340256686,
        }
        listed_files = {entry[1] for entry in dl.HF_ASSETS_FACE_FIX}
        for name, size in expected.items():
            self.assertEqual(dl.KNOWN_SIZES.get(name), size)
            self.assertIn(name, listed_files)

    @unittest.skipUnless(_HAS_NUMPY, "numpy not installed in local Windows environment")
    def test_umeyama_similarity_transform_exact_recovery(self) -> None:
        import numpy as np

        ff = self._load_face_fix()
        src = ff.ARCFACE_DST_112.copy()
        angle = np.deg2rad(18.0)
        scale = 1.65
        rot = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
            dtype=np.float64,
        )
        t = np.array([27.5, -14.0], dtype=np.float64)
        dst = (scale * (src @ rot.T) + t).astype(np.float32)

        mat = ff.estimate_similarity_transform(src, dst)
        ones = np.ones((src.shape[0], 1), dtype=np.float32)
        proj = np.hstack([src, ones]) @ mat.T
        np.testing.assert_allclose(proj, dst, atol=1e-3)

    @unittest.skipUnless(_HAS_NUMPY, "numpy not installed in local Windows environment")
    def test_tracker_ignores_newly_entering_stranger(self) -> None:
        import numpy as np

        ff = self._load_face_fix()
        emb_woman = self._basis_vec((0, 1.0))
        emb_man = self._basis_vec((1, 1.0))
        kps_a = ff.ARCFACE_DST_112.copy()
        kps_b = ff.ARCFACE_DST_112.copy() + 200.0

        start = [
            ff.DetectedFace(
                bbox=np.array([100, 100, 220, 220], dtype=np.float32),
                score=0.95,
                kps=kps_a,
                emb=emb_woman,
            )
        ]
        tracker = ff.FaceIdentityTracker.from_detections(
            start,
            (720, 960),
            compute_latent=lambda e: e.reshape(1, -1).copy(),
            match_thresh=0.22,
        )
        frame_dets = [
            ff.DetectedFace(
                bbox=np.array([105, 105, 225, 225], dtype=np.float32),
                score=0.92,
                kps=kps_a + 5.0,
                emb=self._basis_vec((0, 0.85), (2, 0.52)),
            ),
            ff.DetectedFace(
                bbox=np.array([350, 100, 470, 220], dtype=np.float32),
                score=0.94,
                kps=kps_b,
                emb=emb_man,
            ),
        ]
        matches = tracker.match_frame(frame_dets, (960, 720))
        self.assertEqual(len(matches), 1)
        src, det, _smooth_kps = matches[0]
        self.assertEqual(src.idx, 0)
        self.assertIs(det, frame_dets[0])

    @unittest.skipUnless(_HAS_NUMPY, "numpy not installed in local Windows environment")
    def test_tracker_one_to_one_multi_person_and_ref_upgrade(self) -> None:
        import numpy as np

        ff = self._load_face_fix()
        emb_left = self._basis_vec((0, 1.0))
        emb_right = self._basis_vec((1, 1.0))
        emb_ref_right = self._basis_vec((1, 0.90), (2, 0.435))
        kps_l = ff.ARCFACE_DST_112.copy()
        kps_r = ff.ARCFACE_DST_112.copy() + np.array([300.0, 0.0], dtype=np.float32)

        start = [
            ff.DetectedFace(
                bbox=np.array([50, 100, 170, 220], dtype=np.float32),
                score=0.95,
                kps=kps_l,
                emb=emb_left,
            ),
            ff.DetectedFace(
                bbox=np.array([350, 100, 470, 220], dtype=np.float32),
                score=0.95,
                kps=kps_r,
                emb=emb_right,
            ),
        ]
        ref_face = ff.DetectedFace(
            bbox=np.array([0, 0, 200, 200], dtype=np.float32),
            score=0.99,
            kps=kps_r,
            emb=emb_ref_right,
        )
        tracker = ff.FaceIdentityTracker.from_detections(
            start,
            (720, 960),
            compute_latent=lambda e: (e * 2.0).reshape(1, -1).copy(),
            ref_face=ref_face,
            match_thresh=0.22,
        )
        # Right identity (idx=1) should have received the close-up ref latent; left (idx=0) stays untouched
        np.testing.assert_allclose(tracker.identities[0].swap_latent[0], emb_left * 2.0, atol=1e-5)
        np.testing.assert_allclose(tracker.identities[1].swap_latent[0], emb_ref_right * 2.0, atol=1e-5)

        frame_dets = [
            ff.DetectedFace(
                bbox=np.array([55, 105, 175, 225], dtype=np.float32),
                score=0.90,
                kps=kps_l,
                emb=self._basis_vec((0, 0.8), (3, 0.6)),
            ),
            ff.DetectedFace(
                bbox=np.array([355, 105, 475, 225], dtype=np.float32),
                score=0.91,
                kps=kps_r,
                emb=self._basis_vec((1, 0.78), (4, 0.62)),
            ),
        ]
        matches = tracker.match_frame(frame_dets, (960, 720))
        self.assertEqual(len(matches), 2)
        mapping = {src.idx: det for src, det, _kps in matches}
        self.assertIs(mapping[0], frame_dets[0])
        self.assertIs(mapping[1], frame_dets[1])

    @unittest.skipUnless(_HAS_NUMPY, "numpy not installed in local Windows environment")
    def test_apply_face_fix_errors_cleanly_when_models_missing(self) -> None:
        ff = self._load_face_fix()
        with tempfile.TemporaryDirectory() as tmp:
            in_mp4 = Path(tmp) / "in.mp4"
            in_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")
            out_mp4 = Path(tmp) / "out.mp4"
            empty_models = Path(tmp) / "empty_models"
            empty_models.mkdir()
            with self.assertRaises(RuntimeError) as ctx:
                ff.apply_face_fix_to_video(
                    in_mp4, out_mp4, _make_rgb(), models_dir=empty_models
                )
            self.assertIn("inswapper_128.onnx", str(ctx.exception))

    def test_job_manager_start_h3_face_fix_persists_video_and_bumps_rev(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "ui_state"
            store = APP.SingleSessionStore(state_dir)
            mgr = APP.SingleSessionJobManager(store)
            orig_store, orig_mgr = APP._SESSION_STORE, APP._JOB_MANAGER
            APP._SESSION_STORE, APP._JOB_MANAGER = store, mgr
            try:
                fixed_mp4 = Path(tmp) / "fixed.mp4"
                fixed_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42fixed")

                def fake_ff(**_kwargs):
                    yield (
                        str(fixed_mp4),
                        APP.render_progress_html("Face-Fix", "Fertig", 100.0, state="done"),
                        "OK (Face-Fix)",
                    )

                with mock.patch.object(APP, "run_h3_face_fix_existing", side_effect=fake_ff):
                    mgr.start_h3_face_fix(_make_rgb(), None, 0.80, 0.24)
                    self.assertTrue(mgr.wait_for_idle(timeout=5.0))

                live = mgr.get_live_state()
                self.assertGreaterEqual(live["media_rev"], 1)
                saved = store.get_snapshot()["outputs"]["h3_video_path"]
                self.assertIsNotNone(saved)
                assert saved is not None
                self.assertTrue(Path(saved).is_file())
                self.assertEqual(store.get_snapshot()["settings"]["h3_face_restore"], 0.80)
                self.assertEqual(store.get_snapshot()["settings"]["h3_face_thresh"], 0.24)
            finally:
                mgr.wait_for_idle(timeout=3.0)
                APP._SESSION_STORE, APP._JOB_MANAGER = orig_store, orig_mgr


class OutputViewerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.out_dir = self.root / "output"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.outside_dir = self.root / "outside"
        self.outside_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _create_image(self, rel: str, color=(100, 120, 140), size=(64, 48), mtime: float | None = None) -> Path:
        p = self.out_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        _make_rgb(color, size).save(p)
        if mtime is not None:
            import os

            os.utime(p, (mtime, mtime))
        return p

    def _create_video(self, rel: str, mtime: float | None = None) -> Path:
        p = self.out_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        if mtime is not None:
            import os

            os.utime(p, (mtime, mtime))
        return p

    def test_refresh_auto_selects_newest_and_is_flicker_free(self) -> None:
        p_old = self._create_image("old.png", (10, 20, 30), mtime=1000.0)
        p_new = self._create_image("sub/new.png", (200, 100, 50), size=(80, 60), mtime=2000.0)
        self._create_video("clip.mp4", mtime=1500.0)

        res = APP.refresh_output_viewer(output_dir=self.out_dir, force=True)
        self.assertEqual(len(res), 10)
        gallery, paths, info_md, _vid_dd, sig, sel_path, src_img, payload_json, meta_md, bulk_upd = res

        self.assertEqual(len(gallery), 2)
        self.assertEqual(paths, [str(p_new), str(p_old)])
        self.assertEqual(sel_path, str(p_new))
        self.assertEqual(src_img, str(p_new))
        payload = json.loads(payload_json)
        self.assertTrue(payload["hasImage"])
        self.assertEqual(payload["index"], 0)
        self.assertEqual(payload["total"], 2)
        self.assertEqual(payload["rel"], "sub/new.png")
        self.assertEqual(payload["dims"], "80 × 60 px")
        self.assertIn("sub/new.png", meta_md)
        self.assertEqual(bulk_upd["choices"], ["sub/new.png", "old.png"])
        self.assertIn("Bilder:** `2`", info_md)

        # Same signature with force=False -> all no-ops except sig
        noop = APP.refresh_output_viewer(prev_sig=sig, output_dir=self.out_dir, force=False)
        self.assertEqual(len(noop), 10)
        self.assertEqual(noop[4], sig)
        for i, item in enumerate(noop):
            if i == 4:
                continue
            self.assertTrue(APP._is_gr_update(item), f"Slot {i} was not gr.update()")
            self.assertNotIn("value", item)

    def test_refresh_preserves_selected_path_when_newer_file_arrives(self) -> None:
        p1 = self._create_image("a.png", mtime=1000.0)
        res1 = APP.refresh_output_viewer(output_dir=self.out_dir, force=True)
        self.assertEqual(res1[5], str(p1))

        p2 = self._create_image("b.png", mtime=2000.0)
        res2 = APP.refresh_output_viewer(
            prev_sig=res1[4],
            current_selected_path=str(p1),
            output_dir=self.out_dir,
            force=False,
        )
        self.assertEqual(res2[1], [str(p2), str(p1)])
        self.assertEqual(res2[5], str(p1))
        payload = json.loads(res2[7])
        self.assertEqual(payload["index"], 1)
        self.assertEqual(payload["total"], 2)

    def test_select_and_step_wrap_around_clear_pending_delete(self) -> None:
        p1 = self._create_image("01.png", mtime=1000.0)
        p2 = self._create_image("02.png", mtime=2000.0)
        p3 = self._create_image("03.png", mtime=3000.0)
        paths = [str(p3), str(p2), str(p1)]

        evt = APP.gr.SelectData()
        evt.index = 1
        sel = APP.on_select_output_image(paths, False, evt, output_dir=self.out_dir)
        self.assertEqual(len(sel), 7)
        self.assertEqual(sel[0], str(p2))
        self.assertIsNone(sel[4])
        self.assertFalse(sel[5]["visible"])

        nxt = APP.on_step_output_image(paths, str(p1), False, 1, output_dir=self.out_dir)
        self.assertEqual(nxt[0], str(p3))
        self.assertEqual(json.loads(nxt[2])["index"], 0)

        prv = APP.on_step_output_image(paths, str(p3), False, -1, output_dir=self.out_dir)
        self.assertEqual(prv[0], str(p1))
        self.assertEqual(json.loads(prv[2])["index"], 2)
        self.assertIsNone(prv[4])
        self.assertFalse(prv[5]["visible"])

    def test_safe_resolve_and_delete_reject_invalid_paths(self) -> None:
        valid = self._create_image("ok.png")
        outside = self.outside_dir / "secret.png"
        _make_rgb().save(outside)
        hidden = self.out_dir / ".hidden.png"
        _make_rgb().save(hidden)
        txt = self.out_dir / "notes.txt"
        txt.write_text("hi", encoding="utf-8")
        sub = self.out_dir / "subdir"
        sub.mkdir()

        self.assertIsNone(APP._safe_resolve_output_file("../outside/secret.png", self.out_dir))
        self.assertIsNone(APP._safe_resolve_output_file(str(outside), self.out_dir))
        self.assertIsNone(APP._safe_resolve_output_file(str(hidden), self.out_dir))
        self.assertIsNone(APP._safe_resolve_output_file(str(txt), self.out_dir))
        self.assertIsNone(APP._safe_resolve_output_file(str(sub), self.out_dir))
        self.assertEqual(
            APP._safe_resolve_output_file(str(valid), self.out_dir, APP.OUTPUT_IMAGE_EXTENSIONS),
            valid.resolve(),
        )

        deleted, errors = APP.delete_output_files(
            ["../outside/secret.png", str(txt), str(valid), str(valid)],
            output_dir=self.out_dir,
            allowed_extensions=APP.OUTPUT_IMAGE_EXTENSIONS,
        )
        self.assertEqual(deleted, ["ok.png"])
        self.assertEqual(len(errors), 2)
        self.assertFalse(valid.exists())
        self.assertTrue(outside.exists())
        self.assertTrue(hidden.exists())
        self.assertTrue(txt.exists())

    def test_single_image_delete_two_step_and_direct_mode(self) -> None:
        p1 = self._create_image("first.png", mtime=1000.0)
        p2 = self._create_image("second.png", mtime=2000.0)
        init = APP.refresh_output_viewer(output_dir=self.out_dir, force=True)
        paths, sig = init[1], init[4]

        # 2-step: request arms confirmation without deleting
        armed = APP.on_request_delete_selected_image(
            str(p2), paths, "", 50, sig, None, False, [], output_dir=self.out_dir
        )
        self.assertEqual(len(armed), 13)
        self.assertTrue(p2.exists())
        self.assertEqual(armed[10], str(p2))
        self.assertTrue(armed[11]["visible"])
        self.assertIn("second.png", armed[12])

        # Cancel hides confirmation and keeps file
        cancel = APP.on_cancel_delete_selected_image()
        self.assertIsNone(cancel[0])
        self.assertFalse(cancel[1]["visible"])
        self.assertTrue(p2.exists())

        # Confirm deletes p2 and selects remaining p1
        confirmed = APP.on_confirm_delete_selected_image(
            str(p2), paths, "", 50, sig, None, False, [], output_dir=self.out_dir
        )
        self.assertEqual(len(confirmed), 13)
        self.assertFalse(p2.exists())
        self.assertTrue(p1.exists())
        self.assertEqual(confirmed[5], str(p1))
        self.assertIsNone(confirmed[10])
        self.assertFalse(confirmed[11]["visible"])

        # Direct delete removes last image immediately and leaves empty state
        direct = APP.on_request_delete_selected_image(
            str(p1), confirmed[1], "", 50, confirmed[4], None, True, [], output_dir=self.out_dir
        )
        self.assertEqual(len(direct), 13)
        self.assertFalse(p1.exists())
        self.assertIsNone(direct[5])
        self.assertFalse(json.loads(direct[7])["hasImage"])

    def test_bulk_delete_removes_only_checked_images(self) -> None:
        p1 = self._create_image("keep.png", mtime=1000.0)
        p2 = self._create_image("del_a.png", mtime=2000.0)
        p3 = self._create_image("sub/del_b.png", mtime=3000.0)
        init = APP.refresh_output_viewer(output_dir=self.out_dir, force=True)

        sel_all = APP.on_bulk_select_all_output_images(init[1], output_dir=self.out_dir)
        self.assertEqual(sel_all[0]["value"], ["sub/del_b.png", "del_a.png", "keep.png"])
        cleared = APP.on_bulk_clear_output_images()
        self.assertEqual(cleared[0]["value"], [])

        armed = APP.on_request_bulk_delete_output_images(
            ["del_a.png", "sub/del_b.png"], "", 50, init[4], None, str(p3), False, output_dir=self.out_dir
        )
        self.assertEqual(len(armed), 13)
        self.assertTrue(armed[10]["visible"])
        self.assertTrue(p2.exists())
        self.assertTrue(p3.exists())

        done = APP.on_confirm_bulk_delete_output_images(
            ["del_a.png", "sub/del_b.png"], "", 50, init[4], None, str(p3), False, output_dir=self.out_dir
        )
        self.assertEqual(len(done), 13)
        self.assertTrue(p1.exists())
        self.assertFalse(p2.exists())
        self.assertFalse(p3.exists())
        self.assertEqual(done[5], str(p1))
        self.assertFalse(done[10]["visible"])
        self.assertIn("2 Bild(er) gelöscht", done[12])

    def test_video_delete_updates_dropdown_and_player(self) -> None:
        v1 = self._create_video("old.mp4", mtime=1000.0)
        v2 = self._create_video("new.mp4", mtime=2000.0)

        armed = APP.on_request_delete_output_video(
            "new.mp4", "", 50, False, output_dir=self.out_dir
        )
        self.assertEqual(len(armed), 7)
        self.assertTrue(armed[4]["visible"])
        self.assertTrue(v2.exists())

        cancelled = APP.on_cancel_delete_output_video()
        self.assertFalse(cancelled[0]["visible"])

        deleted = APP.on_confirm_delete_output_video(
            "new.mp4", "", 50, output_dir=self.out_dir
        )
        self.assertEqual(len(deleted), 7)
        self.assertFalse(v2.exists())
        self.assertTrue(v1.exists())
        self.assertEqual(deleted[1], str(v1))
        self.assertIn("new.mp4", deleted[6])

    def test_viewer_assets_and_build_ui_succeed(self) -> None:
        src = APP_PATH.read_text(encoding="utf-8")
        self.assertIn("allow_preview=False", src)
        self.assertIn(".ozv-src-bridge", APP.CUSTOM_CSS)
        self.assertIn("#viewer-gallery .grid-wrap", APP.CUSTOM_CSS)
        self.assertIn("__outputZoomViewer", APP.OUTPUT_VIEWER_INIT_JS)
        self.assertIn("__outputZoomViewer.sync", APP.OUTPUT_VIEWER_SYNC_JS)
        self.assertIn("__outputZoomViewer.setDirectDelete", APP.OUTPUT_VIEWER_SET_DIRECT_DELETE_JS)
        ui = APP.build_ui()
        self.assertIsNotNone(ui)


if __name__ == "__main__":
    unittest.main()
