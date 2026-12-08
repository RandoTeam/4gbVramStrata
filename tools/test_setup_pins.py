"""Tests for setup.py's reproducible installs (#214): the engine of the checkout's own release first (the latest as
the fallback), Hugging Face files at pinned revisions (the current files when a revision is gone), the pinned
requirements file, and an existing install left as it is.  Mocked network - nothing is downloaded.

    python -m unittest tools.test_setup_pins
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import sys
import tempfile
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402

SHA = re.compile(r"/resolve/[0-9a-f]{40}/")


class Response(io.BytesIO):
    def __init__(self, body=b"", status=200):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def not_found(url):
    return urllib.error.HTTPError(url, 404, "Not Found", {}, None)


def quiet(fn, *args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        return fn(*args, **kw), out.getvalue()


class HuggingFacePins(unittest.TestCase):
    def test_every_model_url_is_pinned(self):
        for name, fam in setup.FAMILIES.items():
            if fam.get("ready"):                       # ready-made packs: pinned per file (test_ready_packs_pinned)
                continue
            for key in ("hf", "mmproj_hf"):
                if key == "mmproj_hf" and "mmproj" not in fam:   # GLM 5.3 Flash: no image encoder
                    continue
                with self.subTest(family=name, key=key):
                    self.assertRegex(fam[key], SHA)
                    self.assertNotIn("/resolve/main/", fam[key])
        self.assertRegex(setup.HF, SHA)

    def test_ready_packs_pinned(self):
        """NVFP4: every size names a repository of NVFP4_REPOS, pinned by a commit; every file has a size and a
        SHA-256, and the pack folder, dense GGUF, n-gram table and embedding are each there."""
        sizes = [m for m, d in setup.MODELS.items() if d.get("repo")]
        self.assertEqual(sorted(sizes), ["NVFP4", "NVFP4-NVIDIA"])
        for m in sizes:
            t = setup.NVFP4_REPOS[setup.MODELS[m]["repo"]]
            self.assertRegex(t["revision"], r"^[0-9a-f]{40}$")
            for path, (role, size, sha) in t["files"].items():
                with self.subTest(model=m, path=path):
                    self.assertIn(role, ("pack", "dense", "ple", "embd"))
                    self.assertGreater(size, 0)
                    self.assertRegex(sha, r"^[0-9a-f]{64}$")
            p = setup.ready_paths(m, setup.Path("M"))
            self.assertEqual(sorted(p), ["dense", "embd", "pack", "ple"])
            self.assertEqual(p["pack"].name, "pack")
            self.assertIn("experts.bin", t["files"] and [x.split("/")[-1] for x in t["files"]])

    def test_unpinned(self):
        url = setup.FAMILIES["swift"]["hf"] + "x.gguf"
        self.assertEqual(setup.hf_unpinned(url),
                         "https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/x.gguf")
        self.assertEqual(setup.hf_unpinned("https://example.com/a/b"), "https://example.com/a/b")

    def test_every_swift_file_has_a_pin(self):
        """Without SWIFT_FILES the main path skipped verification for every Swift file (`if s.name in fam.get("sha256",
        {})`): every shard of every size it ships and its vision encoder must be pinned by size and SHA-256."""
        fam = setup.FAMILIES["swift"]
        names = []
        for model in ("IQ2_XS", "IQ3_XXS", "IQ3_S"):
            for i in range(1, setup.model_shards(fam, model) + 1):
                names.append(setup.model_file(fam, model, i))
        names.append(fam["mmproj"])
        for name in names:
            with self.subTest(file=name):
                self.assertIn(name, fam["sha256"])
                size, sha = fam["sha256"][name]
                self.assertGreater(size, 0)
                self.assertRegex(sha, r"^[0-9a-f]{64}$")
        self.assertEqual(sorted(fam["sha256"]), sorted(names))          # no pin for a file the family does not ship

    def test_every_qwen4_url_is_pinned(self):
        """Qwen4-35B-A3B and ISTA-DASLab's GSQ-RCO quantization: both repositories and both vision encoders at a 40-hex
        commit, never /resolve/main/."""
        for name in ("qwen4", "qwen4-gsq-rco"):
            fam = setup.QWEN4_FAMILIES[name]
            for key in ("hf", "mmproj_hf"):
                with self.subTest(family=name, key=key):
                    self.assertRegex(fam[key], SHA)
                    self.assertNotIn("/resolve/main/", fam[key])

    def test_a_gone_revision_downloads_the_current_file(self):
        seen = []

        def urlopen(req, timeout=None):
            seen.append((req.get_method(), req.full_url))
            if "/resolve/main/" not in req.full_url:
                raise not_found(req.full_url)
            return Response(b"model bytes", status=200)

        # the pinned Hugging Face path itself (setup's --source huggingface; auto may pick ModelScope)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(setup.urllib.request, "urlopen", urlopen), \
                mock.patch.dict(setup.os.environ, {"STRATA_SOURCE": "huggingface"}):
            dst = Path(d) / "m.gguf"
            _, out = quiet(setup.download, setup.FAMILIES["qwen"]["mmproj_hf"] + "m.gguf", dst)
            self.assertEqual(dst.read_bytes(), b"model bytes")
        self.assertIn("not at the pinned revision any more", out)
        self.assertEqual([m for m, _ in seen], ["HEAD", "HEAD", "GET"])
        self.assertTrue(all("/resolve/main/" in u for _, u in seen[1:]))

    def test_a_pin_sized_file_is_not_downloaded_from_main(self):
        """#32: the pinned revision is gone and the repository's current file has another size.  A re-download cannot fix
        a stale pin, so setup stops before the first byte: only the two HEADs, no GET, nothing written."""
        pinned = setup.FAMILIES["qwen"]["mmproj_hf"] + "mmproj-Qwen3.8-Flash-Next-BF16.gguf"
        seen = []

        def urlopen(req, timeout=None):
            seen.append((req.get_method(), req.full_url))
            if "/resolve/main/" not in req.full_url:
                raise not_found(req.full_url)
            return Response(b"another revision's bytes")        # 24 bytes, not the pinned 907,543,520

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(setup.urllib.request, "urlopen", urlopen), \
                mock.patch.object(setup, "_UNPINNED_FALLBACKS", set()), \
                mock.patch.dict(setup.os.environ, {"STRATA_SOURCE": "huggingface"}):
            dst = Path(d) / "mmproj.gguf"
            with self.assertRaises(SystemExit) as raised, contextlib.redirect_stdout(io.StringIO()) as out:
                setup.download(pinned, dst, expect=(907543520, "0" * 64))
            self.assertEqual(raised.exception.code, 2)
            self.assertFalse(dst.exists())
            self.assertFalse(dst.with_name(dst.name + ".part").exists())
        self.assertEqual([m for m, _ in seen], ["HEAD", "HEAD"])
        self.assertIn("/resolve/main/", seen[1][1])
        self.assertIn("the pin is stale, not the download", out.getvalue())

    def test_a_wrong_pin_never_deletes_a_complete_file(self):
        """#32: same size, other bytes.  The file is complete and right-sized, so the pin is stale, not the download: it
        is kept as <name>.stale-pin (the .done mark and the original name go), both digests are printed, and setup stops
        with code 2 instead of asking for the same multi-GB download again."""
        pinned = setup.FAMILIES["qwen"]["mmproj_hf"] + "mmproj-Qwen3.8-Flash-Next-BF16.gguf"
        body = b"the repository's current bytes"
        want = hashlib.sha256(b"the file the pin names").hexdigest()
        got = hashlib.sha256(body).hexdigest()
        seen = []

        def urlopen(req, timeout=None):
            seen.append((req.get_method(), req.full_url))
            if "/resolve/main/" not in req.full_url:
                raise not_found(req.full_url)
            return Response(body)                              # the HEAD's Content-Length is the pinned size

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(setup.urllib.request, "urlopen", urlopen), \
                mock.patch.object(setup, "_UNPINNED_FALLBACKS", set()), \
                mock.patch.object(setup.time, "sleep", lambda s: None), \
                mock.patch.dict(setup.os.environ, {"STRATA_SOURCE": "huggingface"}):
            dst = Path(d) / "mmproj.gguf"
            stale = dst.with_name(dst.name + ".stale-pin")
            marker = dst.with_name(dst.name + ".verify-failures")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                setup.download(pinned, dst, expect=(len(body), want))
                self.assertEqual(dst.read_bytes(), body)
                self.assertTrue(setup.done(dst))
                with self.assertRaises(SystemExit) as raised:
                    setup.verify_sha256(dst, len(body), want)
            self.assertEqual(raised.exception.code, 2)
            self.assertEqual(stale.read_bytes(), body)
            self.assertFalse(dst.exists())
            self.assertFalse(dst.with_name(dst.name + ".done").exists())
            self.assertTrue(marker.exists())
        self.assertEqual([m for m, _ in seen], ["HEAD", "HEAD", "GET"])   # one download, and only that one
        text = out.getvalue()
        self.assertIn(got, text)                               # "got"
        self.assertIn(want, text)                              # "expected" (the pin)
        self.assertIn("stale pin", text)
        self.assertIn(stale.name, text)
        self.assertNotIn("run setup again", text)

    def test_two_verification_failures_stop_without_a_third_download(self):
        """#32: the run after the stale-pin stop reads <name>.verify-failures and refuses at once - no HEAD, no GET, so
        the same multi-GB download is not started a third time."""
        pinned = setup.FAMILIES["qwen"]["mmproj_hf"] + "mmproj-Qwen3.8-Flash-Next-BF16.gguf"
        want = (907543520, "0" * 64)

        def urlopen(req, timeout=None):
            raise AssertionError(f"asked the network for a file whose pin is stale: {req.get_method()} {req.full_url}")

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(setup.urllib.request, "urlopen", urlopen), \
                mock.patch.object(setup, "_UNPINNED_FALLBACKS", set()):
            dst = Path(d) / "mmproj.gguf"
            marker = dst.with_name(dst.name + ".verify-failures")
            marker.write_text(f"sha256 {want[1]}\ngot {'f' * 64}\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as raised, contextlib.redirect_stdout(io.StringIO()) as out:
                setup.download(pinned, dst, expect=want)
            self.assertEqual(raised.exception.code, 2)
            self.assertTrue(marker.exists())                   # still recorded for the next run
            self.assertFalse(dst.exists())
        text = out.getvalue()
        self.assertIn("stale", text)
        self.assertIn(want[1], text)
        self.assertIn("run git pull", text)

    def test_a_complete_part_is_finished_without_a_request(self):
        """A .part with every byte (setup stopped between the last byte and the rename): renamed, not resumed with a
        range past its end - the server answers that with 416, which download() retried 30 times, 10 s apart."""
        seen = []

        def urlopen(req, timeout=None):
            seen.append((req.get_method(), req.headers.get("Range")))
            if req.get_method() == "HEAD":
                return Response(b"model bytes")
            raise urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", {}, None)

        with tempfile.TemporaryDirectory() as d, mock.patch.object(setup.urllib.request, "urlopen", urlopen), \
                mock.patch.object(setup.time, "sleep", lambda s: None):
            dst = Path(d) / "m.gguf"
            dst.with_name("m.gguf.part").write_bytes(b"model bytes")
            quiet(setup.download, "https://example.com/m.gguf", dst)
            self.assertEqual(dst.read_bytes(), b"model bytes")
            self.assertTrue(setup.done(dst))
        self.assertEqual(seen, [("HEAD", None)])

    def test_mtp_fetch_is_pinned_and_falls_back(self):
        import mtp_fetch
        self.assertRegex(mtp_fetch.REPO, SHA)
        self.assertIn(mtp_fetch.REVISION, mtp_fetch.REPO)
        pinned = mtp_fetch.REPO

        def urlopen(req, timeout=None):
            raise not_found(req.full_url)

        try:
            with mock.patch.object(mtp_fetch.urllib.request, "urlopen", urlopen), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(mtp_fetch.resolve_repo(), "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main/")
            self.assertIn("pinned revision", err.getvalue())
        finally:
            mtp_fetch.REPO = pinned

    def test_hf_endpoint(self):
        # #495: HF_ENDPOINT (a mirror) serves the same pinned revision; a trailing slash and blanks are dropped
        repo = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
        with mock.patch.dict(setup.os.environ, {}, clear=False):
            setup.os.environ.pop("HF_ENDPOINT", None)
            self.assertEqual(setup.hf(repo), f"https://huggingface.co/{repo}/resolve/{setup.HF_REVISIONS[repo]}/")
            for value in ("https://hf-mirror.com", "https://hf-mirror.com/", " https://hf-mirror.com/ "):
                setup.os.environ["HF_ENDPOINT"] = value
                url = setup.hf(repo)
                self.assertEqual(url, f"https://hf-mirror.com/{repo}/resolve/{setup.HF_REVISIONS[repo]}/")
                self.assertRegex(url, SHA)
                self.assertEqual(setup.hf_unpinned(url + "x.gguf"), f"https://hf-mirror.com/{repo}/resolve/main/x.gguf")
            setup.os.environ["HF_ENDPOINT"] = ""
            self.assertEqual(setup.hf_endpoint(), "https://huggingface.co")

    def test_mtp_fetch_honours_hf_endpoint(self):
        import importlib
        import mtp_fetch
        try:
            with mock.patch.dict(mtp_fetch.os.environ, {"HF_ENDPOINT": "https://hf-mirror.com/"}):
                importlib.reload(mtp_fetch)
                self.assertTrue(mtp_fetch.REPO.startswith("https://hf-mirror.com/Qwen/Qwen3.8-Flash-Next/resolve/"))
                self.assertRegex(mtp_fetch.REPO, SHA)
                self.assertTrue(mtp_fetch.pinned())                 # the tensors' SHA-256 checks still apply
        finally:
            importlib.reload(mtp_fetch)
        self.assertTrue(mtp_fetch.REPO.startswith("https://huggingface.co/"))

    def test_step5_names_the_folder(self):
        # #495: where setup expects the model files, and how to give it files downloaded by hand
        from test_setup_golden import PROFILES, install
        ram, found = PROFILES["96GB-1x16GB"]
        with mock.patch.dict(setup.os.environ, {"HF_ENDPOINT": "https://hf-mirror.com"}):
            code, out, cfg, _ = install(ram, found, ["--family", "qwen", "--model", "IQ3_XXS", "--no-start"])
        self.assertEqual(code, 0)
        text = out.replace("\\", "/")
        self.assertRegex(text, r"The model files go in .*/models/IQ3_XXS")
        self.assertIn("put them here with their original names (Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                      text)
        self.assertIn("--gguf-dir", text)
        self.assertIn("Downloading from https://hf-mirror.com (HF_ENDPOINT)", text)


class Engine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "engine").mkdir()
        self.patches = [mock.patch.object(setup, "ROOT", self.root),
                        mock.patch.object(setup, "source_version", lambda: "0.1.31")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def fake_download(self, got, wrote=None):
        def download(url, dst, what=None, **kw):
            got.append(url)
            if wrote is not None:
                wrote.append(Path(dst))
            with zipfile.ZipFile(dst, "w") as z:
                z.writestr("BUILD.json", json.dumps({"version": ".".join(map(str, setup.MIN_ENGINE)), "archs": [89]}))
                z.writestr(setup.EXE, b"engine")
        return download

    def fake_digest(self, wrote):
        """The SHA-256 of whatever the fake download just wrote, computed for real.

        `get_prebuilt()` now checks the archive against GitHub's size and SHA-256 before it unpacks
        anything, so a test that mocks the download has to supply a hash or it stops at the check. These
        tests are about WHICH release and WHICH asset are chosen, not about the bytes; what happens when
        the hash is wrong has its own file (tools/test_setup_engine_hash.py).
        """
        def digest(asset, base):
            data = Path(wrote[-1]).read_bytes()
            return len(data), hashlib.sha256(data).hexdigest()
        return digest

    def run_get(self, published):
        heads, got, wrote = [], [], []

        def urlopen(req, timeout=None):
            heads.append(req.full_url)
            if not any(req.full_url.startswith(p) for p in published):
                raise not_found(req.full_url)
            return Response()

        with mock.patch.object(setup.urllib.request, "urlopen", urlopen), \
                mock.patch.object(setup, "download", self.fake_download(got, wrote)), \
                mock.patch.object(setup, "engine_digest", self.fake_digest(wrote)):
            eng, out = quiet(setup.get_prebuilt, setup.PREBUILT_URL, {"arch": 89}, "gpu")
        return eng, out, heads, got

    def test_bases(self):
        self.assertEqual(setup.prebuilt_bases(setup.PREBUILT_URL),
                         ["https://github.com/Niko1221/Strata/releases/download/v0.1.31/", setup.PREBUILT_URL])
        self.assertEqual(setup.prebuilt_bases("https://mirror.example/x"), ["https://mirror.example/x/"])

    def test_the_checkout_s_release_first(self):
        tag = "https://github.com/Niko1221/Strata/releases/download/v0.1.31/"
        eng, out, heads, got = self.run_get([tag, setup.PREBUILT_URL])
        self.assertEqual(eng, self.root / "engine")
        self.assertEqual(got, [tag + setup.PREBUILT_ASSET])
        self.assertEqual(len(heads), 1)

    def test_latest_when_it_is_not_published(self):
        eng, out, heads, got = self.run_get([setup.PREBUILT_URL])
        self.assertEqual(eng, self.root / "engine")
        self.assertEqual(got, [setup.PREBUILT_URL + setup.PREBUILT_ASSET])
        self.assertIn("No ready-made engine for v0.1.31", out)

    def test_a_refused_archive_is_not_kept(self):
        """PR #324: a refused archive (too old, or no code for the GPU) kept its zip and .done mark, and every later
        run reused it ("already downloaded") instead of the published one."""
        for meta in ({"version": "0.1.0", "archs": [89]},
                     {"version": ".".join(map(str, setup.MIN_ENGINE)), "archs": [120]}):
            with self.subTest(meta=meta):
                wrote = []

                def download(url, dst, what=None, **kw):
                    wrote.append(Path(dst))
                    with zipfile.ZipFile(dst, "w") as z:
                        z.writestr("BUILD.json", json.dumps(meta))
                        z.writestr(setup.EXE, b"engine")
                    setup.mark(dst)

                with mock.patch.object(setup.urllib.request, "urlopen", lambda req, timeout=None: Response()), \
                        mock.patch.object(setup, "download", download), \
                        mock.patch.object(setup, "engine_digest", self.fake_digest(wrote)):
                    eng, _ = quiet(setup.get_prebuilt, setup.PREBUILT_URL, {"arch": 89}, "gpu")
                self.assertIsNone(eng)
                z = self.root / "engine" / setup.PREBUILT_ASSET
                self.assertFalse(z.exists())
                self.assertFalse(z.with_name(z.name + ".done").exists())

    def test_an_archive_that_does_not_unpack_is_not_kept(self):
        """#397, for an archive that does not unpack (not a zip, or a damaged one): it kept its zip and .done mark,
        so every later run failed on it, even after the right one was published."""
        with tempfile.TemporaryDirectory() as folder:  # a --prebuilt folder, through the real download()
            asset = Path(folder) / setup.PREBUILT_ASSET
            asset.write_bytes(b"<html>not a zip</html>")
            with self.assertRaises(zipfile.BadZipFile):
                quiet(setup.get_prebuilt, folder, {"arch": 89}, "gpu")
            with zipfile.ZipFile(asset, "w") as z:
                z.writestr("BUILD.json", json.dumps({"version": ".".join(map(str, setup.MIN_ENGINE)), "archs": [89]}))
                z.writestr(setup.EXE, b"engine")
            eng, _ = quiet(setup.get_prebuilt, folder, {"arch": 89}, "gpu")
        self.assertEqual(eng, self.root / "engine")
        self.assertEqual((self.root / "engine" / setup.EXE).read_bytes(), b"engine")

    def test_an_installed_engine_is_kept(self):
        (self.root / "engine" / "BUILD.json").write_text(json.dumps(
            {"version": ".".join(map(str, setup.MIN_ENGINE)), "archs": [89]}))
        (self.root / "engine" / setup.EXE).write_bytes(b"old")

        def urlopen(req, timeout=None):
            raise AssertionError("asked the network for an installed engine")

        with mock.patch.object(setup.urllib.request, "urlopen", urlopen):
            eng, out = quiet(setup.get_prebuilt, setup.PREBUILT_URL, {"arch": 89}, "gpu")
        self.assertEqual(eng, self.root / "engine")
        self.assertEqual((self.root / "engine" / setup.EXE).read_bytes(), b"old")


class Requirements(unittest.TestCase):
    def test_every_package_is_pinned(self):
        lines = setup.requirement_lines()
        names = {setup.req_name(x) for x in lines}
        for p in setup.PY_PACKAGES:
            self.assertIn(p, names)
        for x in lines:
            self.assertIn("==", x, x)
        self.assertEqual(setup.req_name('numpy==2.5.3; python_version >= "3.12"'), "numpy")
        self.assertEqual(setup.req_name("charset_normalizer==3"), "charset-normalizer")

    def pip(self, stamp, packages, installed=()):
        ran = []
        with tempfile.TemporaryDirectory() as d:
            if stamp is not None:
                (Path(d) / ".strata-pip.json").write_text(json.dumps(stamp))
            with mock.patch.object(setup.sys, "prefix", d), \
                    mock.patch.object(setup, "run", lambda cmd, **kw: ran.append(cmd)), \
                    mock.patch.object(setup, "_installed", lambda name: name in installed):
                quiet(setup.pip_install, packages, "the packages")
            after = json.loads((Path(d) / ".strata-pip.json").read_text()) if ran else stamp
        return [c for cmd in ran for c in cmd if "==" in c or c in setup.PY_PACKAGES], after

    def test_fresh_install_gets_every_pin(self):
        lines = setup.requirement_lines()
        ran, stamp = self.pip(None, lines)
        self.assertEqual(ran, lines)
        self.assertEqual(sorted(stamp), sorted(lines))
        self.assertEqual(self.pip(stamp, lines)[0], [])                       # the second run: nothing

    def test_an_install_from_before_the_pins_is_left_alone(self):
        lines = setup.requirement_lines()
        legacy = sorted(setup.PY_PACKAGES) + ["nvidia-cublas==13.0.2.14"]
        deps = {"markupsafe", "certifi", "charset-normalizer", "idna", "urllib3", "colorama"}
        self.assertEqual(self.pip(legacy, lines, installed=deps)[0], [])
        missing = [p for p in legacy if p != "psutil"]                         # an older list without psutil
        ran, _ = self.pip(missing, lines, installed=deps)
        self.assertEqual(ran, ["psutil==7.2.2"])

    def test_a_changed_pin_is_installed(self):
        lines = setup.requirement_lines()
        old = [x.replace("tqdm==4.70.1", "tqdm==4.60.0") for x in lines]
        ran, _ = self.pip(old, lines)
        self.assertEqual(ran, ["tqdm==4.70.1"])


if __name__ == "__main__":
    unittest.main()
