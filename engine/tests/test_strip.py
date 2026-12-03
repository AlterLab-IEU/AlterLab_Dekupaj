"""The channel strip: what the export renders (dekupaj/strip.py) is what the bench plays (web/fx-worklet.js).

The worklet runs in Node through a ten-line shim; that test is skipped where node is missing."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from conftest import ENGINE
from dekupaj import strip

SHIM = r"""
const fs = require("fs"), vm = require("vm");
const job = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
let Proc = null;
const ctx = { sampleRate: job.sr, AudioWorkletProcessor: class { constructor() { this.port = { postMessage() {}, onmessage: null }; } },
  registerProcessor: (n, c) => { Proc = c; }, console };
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8") + "\nglobalThis.__D = DEFAULT;", ctx);
const p = new Proc({ processorOptions: { fx: job.fx } });
const L = Float32Array.from(job.x[0]), R = Float32Array.from(job.x[1]), n = L.length, oL = new Float32Array(n), oR = new Float32Array(n);
for (let i = 0; i < n; i += 128) {
  const a = L.subarray(i, i + 128), b = R.subarray(i, i + 128), x = new Float32Array(a.length), y = new Float32Array(a.length);
  p.process([[a, b]], [[x, y]]); oL.set(x, i); oR.set(y, i);
}
process.stdout.write(JSON.stringify({ out: [Array.from(oL), Array.from(oR)], defaults: ctx.__D }));
"""


@pytest.fixture(scope="module")
def x():
    rng = np.random.default_rng(0)
    a = (0.5 * rng.standard_normal((2, 8192))).astype(np.float32)
    a[:, 2000:3000] *= 0.001  # a quiet stretch for the gate
    a[:, 5000:5200] *= 4.0  # and one past full scale for the limiter
    return a


def pure_python(x, fx):
    m = strip.merged(fx)
    return strip._run_py(np.ascontiguousarray(x, np.float64), strip.coefficients(m),
                         np.array(strip._biquad("hp", 6000, 0, 0.7071, 44100.0)), strip.params(m)).astype(np.float32)


@pytest.mark.parametrize("name", list(strip.PRESETS))
def test_compiled_strip_is_the_python_strip(x, name):
    fx = {**strip.PRESETS[name], "on": True}
    y = strip.apply(x, fx)
    assert y.shape == x.shape and np.isfinite(y).all()
    assert float(np.abs(y - pure_python(x, fx)).max()) < 1e-6


@pytest.mark.skipif(not shutil.which("node"), reason="node is not on PATH")
def test_export_strip_is_the_bench_strip(x, tmp_path):
    (tmp_path / "shim.js").write_text(SHIM)
    worst = 0.0
    for name, preset in strip.PRESETS.items():
        fx = {**preset, "on": True}
        (tmp_path / "job.json").write_text(json.dumps({"sr": 44100, "fx": fx, "x": x.tolist()}))
        r = subprocess.run(["node", str(tmp_path / "shim.js"), str(ENGINE / "web" / "fx-worklet.js"), str(tmp_path / "job.json")],
                           capture_output=True, text=True, check=True)
        d = json.loads(r.stdout)
        assert d["defaults"] == strip.DEFAULT, "DEFAULT in fx-worklet.js and strip.py"
        worst = max(worst, float(np.abs(strip.apply(x, fx) - np.array(d["out"], np.float32)).max()))
    assert worst < 1e-5


@pytest.mark.skipif(not shutil.which("node"), reason="node is not on PATH")
def test_presets_in_fx_js_are_the_presets_in_strip_py():
    js = ('const fs=require("fs");const s=fs.readFileSync(process.argv[1],"utf8");const m=s.slice(0,s.indexOf("const fxClone"));'
          'process.stdout.write(JSON.stringify(new Function(m+";return {FX_DEFAULT,FX_PRESETS};")()))')
    j = json.loads(subprocess.run(["node", "-e", js, str(ENGINE / "web" / "fx.js")], capture_output=True, text=True, check=True).stdout)
    assert j["FX_DEFAULT"] == strip.DEFAULT and j["FX_PRESETS"] == strip.PRESETS


def test_off_is_untouched_and_the_limiter_holds_its_ceiling(x):
    assert strip.apply(x, {"on": False}) is x and strip.apply(x, None) is x
    y = strip.apply(x, {"on": True, "lim": {"ceil": -6}})
    assert 20 * np.log10(float(np.abs(y).max())) <= -6.0 + 0.05
    assert strip.apply(np.zeros((2, 0), np.float32), {"on": True, "hpf": 80}).shape == (2, 0)
    assert float(np.abs(strip.apply(np.zeros((2, 1000), np.float32), {"on": True, "gate": {"thr": -50}, "comp": {"thr": -20}})).max()) == 0.0


@pytest.mark.parametrize("fx", [{"p1": {"f": 400, "g": 6, "q": 0}}, {"comp": {"thr": -20, "ratio": 0}}, {"hpf": 30000}, {"foo": 1}],
                         ids=["q 0", "ratio 0", "hpf past Nyquist", "unknown key"])
def test_odd_settings_do_not_break_the_render(x, fx):
    assert np.isfinite(strip.apply(x, {"on": True, **fx})).all()
