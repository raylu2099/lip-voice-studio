"""End-to-end CLI tests with stand-in backends: no GPU, no model weights.

The voice, transcriber, lip-sync and face tools are tiny scripts here, so these
tests check the pipeline's plumbing and its refusals (wrong takes, missing
faces, failed QC, truncated or unchanged renders), not model quality."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CLI = PROJECT / 'studio.py'


def invoke(*args, env=None, timeout=90):
    full = {**os.environ, **(env or {})}
    return subprocess.run(tuple(map(str, args)), capture_output=True, text=True, timeout=timeout, env=full)


VOICE = """
import json, os, subprocess, sys
from pathlib import Path
if os.environ.get('FAKE_VOICE_FORBID'):
 sys.exit(9)
j=json.loads(Path(sys.argv[1]).read_text())
assert j['ref_text'] and Path(j['ref']).is_file()
for x in j['jobs']:
 assert '现在开始' in x['text'] and isinstance(x['seed'], int)
 assert not Path(x['out']).exists()
 subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','sine=frequency=840:duration=1.40','-y',x['out']],check=True)
"""

# Transcriber stand-in: hears the script, or a wrong number in takes listed in FAKE_ASR_WRONG
# (substrings of the take file name, e.g. "r0k" = every take of round 1).
ASR = """
import json, os, sys
from pathlib import Path
t=json.loads(Path(sys.argv[1]).read_text())
wrong=[w for w in os.environ.get('FAKE_ASR_WRONG','').split(',') if w]
out=[]
for it in t['items']:
    bad=any(w in Path(it['wav']).name for w in wrong)
    out.append({'text': '现在开始九次。' if bad else it['text'], 'words': []})
Path(t['out']).write_text(json.dumps(out, ensure_ascii=False))
"""

LIP = """
import json, subprocess, sys
from pathlib import Path
for j in json.loads(Path(sys.argv[1]).read_text()):
 assert j['id']=='shot' and Path(j['audio']).is_file()
 a=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',j['audio']]))
 assert a['streams'][0]['sample_rate']=='16000'
 d=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',j['video']]))
 assert len(d['streams'])==1 and d['streams'][0]['r_frame_rate']=='25/1'
 subprocess.run(['ffmpeg','-v','error','-i',j['video'],'-vf','hue=s=0','-an','-c:v','libx264','-y',j['out']],check=True)
"""

# Face tool stand-in. FAKE_FACE_BAD: frames without a face; FAKE_FACE_BOX: x0,y0,x1,y1;
# FAKE_QC: "fail" to report a darker chin; FAKE_FACE_LOG: append argv here.
FACE = """
import json, os, subprocess, sys
cmd=sys.argv[1]
log=os.environ.get('FAKE_FACE_LOG')
if log:
    open(log,'a').write(json.dumps(sys.argv[1:])+'\\n')
def size(p):
    s=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height','-of','json',p]))['streams'][0]
    return s['width'], s['height']
if cmd=='check':
    w,h=size(sys.argv[2])
    box=[int(v) for v in os.environ.get('FAKE_FACE_BOX','').split(',') if v] or [w//4,h//4,w*3//4,h*3//4]
    print(json.dumps({'bad':int(os.environ.get('FAKE_FACE_BAD','0')),'n':40,'width':w,'height':h,'box':box,'lo':box,'hi':box}))
elif cmd=='restore':
    src,render,out=sys.argv[2:5]
    w,h=size(src)
    subprocess.run(['ffmpeg','-v','error','-y','-i',render,'-vf',f'scale={w}:{h}','-c:v','libx264','-pix_fmt','yuv420p',out],check=True)
    print(json.dumps({'frames':1,'width':w,'height':h}))
else:
    chin=[-4.0,0,0] if os.environ.get('FAKE_QC')=='fail' else [-1.0,0,0]
    print(json.dumps({'skin':{'left_cheek':[0.1,0,0],'right_cheek':[0,0,0],'forehead':[0,0,0],'chin':chin},
        'background':[0.1,0,0],'frames':[40,40],'missing_face':0,'mouth_sharpness':5.0,
        'source_mouth_sharpness':10.0,'mouth_motion':1.5}))
"""


class StudioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.root.name)
        f = cls.folder
        cls.clip, cls.tall = f / 'base clip.mp4', f / 'portrait.mp4'
        cls.ref, cls.text, cls.ref_text = f / 'ref.wav', f / 'script.txt', f / 'ref.txt'
        cls.voice, cls.asr, cls.lip, cls.face = f / 'voice.py', f / 'asr.py', f / 'lip.py', f / 'face.py'
        cls.invalid, cls.landmarker = f / 'bad.py', f / 'face_landmarker.task'
        cls.text.write_text('现在开始。', encoding='utf-8')
        cls.ref_text.write_text('你好，今天是测试。', encoding='utf-8')
        for path, body in ((cls.voice, VOICE), (cls.asr, ASR), (cls.lip, LIP), (cls.face, FACE)):
            path.write_text(body, encoding='utf-8')
        cls.invalid.write_text("import sys; sys.exit(7)\n", encoding='utf-8')
        cls.landmarker.write_bytes(b'stand-in')
        for args in [
            ('-f', 'lavfi', '-i', 'color=blue:s=256x192:r=30:d=2.1', '-f', 'lavfi', '-i',
             'sine=frequency=240:duration=2.1', '-c:v', 'libx264', '-c:a', 'aac', cls.clip),
            ('-f', 'lavfi', '-i', 'testsrc2=s=1080x1920:r=30:d=1.8', '-c:v', 'libx264', '-preset', 'ultrafast', cls.tall),
            ('-f', 'lavfi', '-i', 'sine=frequency=440:duration=3.2', cls.ref),
        ]:
            p = invoke('ffmpeg', '-hide_banner', '-loglevel', 'error', *args)
            if p.returncode:
                raise RuntimeError(p.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.root.cleanup()

    def call(self, output, command='run', *, lip=None, voice=None, video=None, extra=(), env=None):
        args = [sys.executable, CLI, command, '--output', output]
        if command in ('run', 'clone'):
            args += ['--voice-backend', voice or self.voice, '--asr-backend', self.asr, '--asr-python', sys.executable,
                     '--ref', self.ref, '--ref-text', self.ref_text, '--script', self.text, '--seed', '13']
        if command in ('run', 'sync'):
            args += ['--lip-backend', lip or self.lip, '--face', video or self.clip, '--face-tool', self.face,
                     '--face-python', sys.executable, '--landmarker', self.landmarker]
        return invoke(*args, *extra, env=env)

    def media(self, path):
        return json.loads(invoke('ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', path).stdout)

    def test_run_validates_and_replaces_source_sound(self):
        output = self.folder / 'end-to-end.mp4'
        p = self.call(output)
        self.assertEqual(p.returncode, 0, p.stderr)
        m = self.media(output)
        self.assertEqual([s['codec_type'] for s in m['streams']], ['video', 'audio'])
        self.assertEqual(m['streams'][0]['r_frame_rate'], '25/1')
        self.assertEqual((m['streams'][0]['width'], m['streams'][0]['height']), (256, 192))
        self.assertEqual(m['streams'][1]['sample_rate'], '48000')
        self.assertAlmostEqual(float(m['streams'][1]['duration']), 1.40, delta=0.08)
        raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(output), '-vn', '-ar', '8000', '-ac', '1',
                                       '-f', 's16le', '-'])
        from array import array
        samples = array('h')
        samples.frombytes(raw)
        signs = sum((a > 0) != (b > 0) for a, b in zip(samples[1600:8000], samples[1601:8001]))
        self.assertGreater(signs, 1000)  # 840 Hz clone, not 240 Hz source
        summary = json.loads(p.stdout)
        self.assertEqual(summary['mode'], 'run')
        self.assertTrue(summary['qc']['metrics'])
        self.assertFalse(Path(str(output) + '.work').exists())

    def test_resolution_is_preserved(self):
        output = self.folder / 'portrait-out.mp4'
        p = self.call(output, 'sync', video=self.tall, extra=('--audio', self.ref, '--loop-video'))
        self.assertEqual(p.returncode, 0, p.stderr)
        v = self.media(output)['streams'][0]
        self.assertEqual((v['width'], v['height']), (1080, 1920))

    def test_clone_produces_nonempty_waveform(self):
        output = self.folder / 'clone.wav'
        p = self.call(output, 'clone')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.media(output)['streams'][0]['sample_rate'], '48000')

    def test_model_reference_rate_independent_of_export(self):
        for rate in (24000, 48000):
            script = self.folder / f'check-ref-{rate}.py'
            script.write_text(VOICE.replace(
                "for x in j['jobs']:",
                f"import wave; assert wave.open(j['ref']).getframerate() == {rate}\nfor x in j['jobs']:"))
            out = self.folder / f'export-{rate}.wav'
            extra = ('--reference-rate', str(rate)) if rate == 48000 else ()  # 24000 is the default
            result = self.call(out, 'clone', voice=script, extra=extra)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(self.media(out)['streams'][0]['sample_rate'], '48000')

    def test_misread_take_is_retaken(self):
        output = self.folder / 'retake.wav'
        p = self.call(output, 'clone', env={'FAKE_ASR_WRONG': 'r0k'})
        self.assertEqual(p.returncode, 0, p.stderr)
        seg = json.loads(p.stdout)['voice']['segments'][0]
        self.assertTrue(seg['take'].startswith('r1'), seg)
        self.assertEqual(seg['takes_tried'], 6)

    def test_segment_that_never_reads_right_fails(self):
        output = self.folder / 'never-right.wav'
        p = self.call(output, 'clone', env={'FAKE_ASR_WRONG': 'k'}, extra=('--rounds', '2', '--takes', '2'))
        self.assertEqual(p.returncode, 1)
        self.assertIn('failed after 2 rounds', p.stderr)
        self.assertIn('run the same command again', p.stderr)
        self.assertFalse(output.exists())

    def test_rerun_resumes_without_generating_speech_again(self):
        output = self.folder / 'resume.mp4'
        p = self.call(output, lip=self.invalid)
        self.assertEqual(p.returncode, 1)
        self.assertIn('exited 7', p.stderr)
        # same command again; the voice backend would now fail, so success proves the speech was reused
        p = self.call(output, env={'FAKE_VOICE_FORBID': '1'})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(output.is_file())

    def test_frame_without_face_is_refused(self):
        output = self.folder / 'no-face.mp4'
        p = self.call(output, 'sync', lip=self.invalid, extra=('--audio', self.ref, '--loop-video'),
                      env={'FAKE_FACE_BAD': '3'})
        self.assertEqual(p.returncode, 1)
        self.assertIn('face check failed', p.stderr)
        self.assertNotIn('exited 7', p.stderr)  # refused before the paid lip-sync step
        self.assertFalse(output.exists())

    def test_small_face_is_cropped_and_put_back(self):
        output = self.folder / 'small-face.mp4'
        log = self.folder / 'face-calls.jsonl'
        p = self.call(output, 'sync', video=self.tall, extra=('--audio', self.ref, '--loop-video'),
                      env={'FAKE_FACE_BOX': '460,800,620,980', 'FAKE_FACE_LOG': str(log)})
        self.assertEqual(p.returncode, 0, p.stderr)
        crop = json.loads(p.stdout)['crop']
        self.assertTrue(crop and crop[2] < 1080 and crop[2] % 2 == 0)
        calls = [json.loads(x) for x in log.read_text().splitlines()]
        self.assertIn('--crop', next(c for c in calls if c[0] == 'restore'))
        v = self.media(output)['streams'][0]
        self.assertEqual((v['width'], v['height']), (1080, 1920))

    def test_failed_qc_blocks_export_unless_accepted(self):
        output = self.folder / 'qc.mp4'
        p = self.call(output, 'sync', extra=('--audio', self.ref, '--loop-video'), env={'FAKE_QC': 'fail'})
        self.assertEqual(p.returncode, 4, p.stderr)
        self.assertIn('chin', p.stderr)
        self.assertFalse(output.exists())
        p = self.call(output, 'sync', extra=('--audio', self.ref, '--loop-video', '--accept-qc'),
                      env={'FAKE_QC': 'fail'})
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_failed_backend_leaves_no_output(self):
        output = self.folder / 'failed.mp4'
        p = self.call(output, lip=self.invalid)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('7', p.stderr)
        self.assertFalse(output.exists())

    def test_existing_output_not_overwritten(self):
        output = self.folder / 'already.mp4'
        output.write_bytes(b'keep')
        p = self.call(output)
        self.assertIn('exists', p.stderr)
        self.assertEqual(output.read_bytes(), b'keep')

    def test_short_video_is_not_silently_cut_or_looped(self):
        output = self.folder / 'too-short.mp4'
        p = self.call(output, 'sync', extra=('--audio', self.ref))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('shorter', p.stderr)
        self.assertFalse(output.exists())
        allowed = self.folder / 'loop.mp4'
        p = self.call(allowed, 'sync', extra=('--audio', self.ref, '--loop-video'))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertAlmostEqual(float(self.media(allowed)['format']['duration']), 3.2, delta=0.10)

    def test_truncated_lip_backend_is_not_mistaken_for_success(self):
        lip = self.folder / 'short-worker.py'
        lip.write_text(LIP.replace("'hue=s=0'", "'hue=s=0','-t','0.30'"))
        output = self.folder / 'truncated.mp4'
        p = self.call(output, lip=lip)
        self.assertIn('truncated', p.stderr)
        self.assertFalse(output.exists())

    def test_timed_out_lip_backend_is_not_mistaken_for_success(self):
        lip = self.folder / 'slow.py'
        lip.write_text('from time import sleep; sleep(50)')
        output = self.folder / 'timeout.mp4'
        p = self.call(output, lip=lip, extra=('--timeout', '1'))
        self.assertIn('timed out', p.stderr)
        self.assertFalse(output.exists())

    def test_silent_audio_is_rejected_before_backend(self):
        silent = self.folder / 'silent.wav'
        p = invoke('ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'anullsrc=r=16000:cl=mono', '-t', '1.3', silent)
        self.assertEqual(p.returncode, 0, p.stderr)
        output = self.folder / 'silent.mp4'
        p = self.call(output, 'sync', lip=self.invalid, extra=('--audio', silent))
        self.assertIn('silent', p.stderr.lower())
        self.assertNotIn('exited 7', p.stderr)
        self.assertFalse(output.exists())

    def test_lip_worker_exact_copy_is_rejected(self):
        lip = self.folder / 'copy-only.py'
        lip.write_text("import json,shutil,sys\nfrom pathlib import Path\n"
                       "for j in json.loads(Path(sys.argv[1]).read_text()): shutil.copyfile(j['video'],j['out'])")
        output = self.folder / 'copy-only.mp4'
        p = self.call(output, lip=lip)
        self.assertIn('unchanged video frames', p.stderr)
        self.assertFalse(output.exists())

    def test_doctor_model_mode_fails_without_voice_interpreter(self):
        p = invoke(sys.executable, CLI, 'doctor', '--models', 'voice',
                   env={'LVS_VOICE_PYTHON': str(self.folder / 'missing-python')})
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertFalse(json.loads(p.stdout)['models']['voice']['ready'])

    def test_remote_input_rejected(self):
        p = invoke(sys.executable, CLI, 'sync', '--face', 'https://example.org/test.mp4', '--audio', self.ref,
                   '--lip-backend', self.lip, '--output', self.folder / 'remote.mp4')
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('local file', p.stderr)


if __name__ == '__main__':
    unittest.main()
