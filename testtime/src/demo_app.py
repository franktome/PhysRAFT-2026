"""Interactive demo: upload a video, pick 5 consecutive input frames (start + frame step), click the objects, and generate the next 44
frames with PhysRVG + physics-engine guidance (engine_s60) next to the unguided PhysRVG baseline. The UI runs in the anysplat env
(gradio); inference runs in demo_server.py (simvenv, GPU) and the two share job directories under viz/demo_jobs/.
Usage: GRADIO_TEMP_DIR=viz/gradio_tmp python code/demo_app.py [--port 7871] [--server http://127.0.0.1:7872]"""
import argparse, json, os, time, urllib.request
import numpy as np, imageio, cv2, gradio as gr
from PIL import Image
E = os.environ.get('TESTTIME_WORK') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); JOBS = f'{E}/viz/demo_jobs'; os.makedirs(JOBS, exist_ok=True)
W, H, N_IN, N_OUT, MAX_FRAMES = 832, 480, 5, 49, 900
COLORS = [(255, 80, 80), (80, 160, 255), (90, 220, 120), (255, 200, 60)]
REGIMES = {'측면 뷰: 중력과 구조물 (pymunk 2D)': 'side', '바닥 장면: 위에서 비스듬히 본 바닥 (MuJoCo 3D + DA3 깊이)': 'floor',
           '스스로 움직이는 물체: 자동차 등 (칼만 운동)': 'agents'}
REG_OF = {v: k for k, v in REGIMES.items()}
EXAMPLES = {}
for l in open(f'{E}/data/test20.jsonl'):
    s = json.loads(l); EXAMPLES[f"{s['dataset']} · {s['sid']}"] = s
EX_REG = {'PhysBench': ('side', 0.3), 'ComPhy': ('floor', 0.3), 'Physion++': ('floor', 0.1), 'DynSuperCLEVR': ('agents', 0.3)}
SERVER = 'http://127.0.0.1:7872'

def api(path, obj, timeout=600):
    req = urllib.request.Request(SERVER + path, data=json.dumps(obj).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read())

def crop_resize(f):
    """same crop as PhysRVG's loader: scale to cover 832x480, then centre crop"""
    h, w = f.shape[:2]; sc = max(W / w, H / h); nw, nh = round(w * sc), round(h * sc)
    f = np.asarray(Image.fromarray(f[..., :3]).resize((nw, nh), Image.BILINEAR)); y, x = int(round((nh - H) / 2)), int(round((nw - W) / 2))
    return np.ascontiguousarray(f[y:y + H, x:x + W])

def read_video(path):
    rd = imageio.get_reader(path); fps = float(rd.get_meta_data().get('fps', 30) or 30); fr = []
    for f in rd:
        fr.append(crop_resize(np.asarray(f)))
        if len(fr) >= MAX_FRAMES: break
    rd.close(); return fr, fps

def sel_idx(start, step): return [int(start) + int(step) * i for i in range(N_IN)]

def draw_points(img, pts):
    im = img.copy()
    for k, p in enumerate(pts):
        if p is None: continue
        cv2.circle(im, tuple(p), 11, (255, 255, 255), -1); cv2.circle(im, tuple(p), 8, COLORS[k], -1)
        cv2.putText(im, str(k + 1), (p[0] + 12, p[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(im, str(k + 1), (p[0] + 12, p[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS[k], 2, cv2.LINE_AA)
    return im

def info_md(fr, fps, start, step):
    if not fr: return '영상을 올리거나 예시 영상을 고르세요.'
    idx = sel_idx(start, step); last = idx[0] + int(step) * (N_OUT - 1); n_gt = sum(1 for i in range(N_OUT) if idx[0] + int(step) * i < len(fr))
    return (f'**{len(fr)}프레임 · {fps:.1f} fps** (832×480으로 잘라서 사용)  \n입력 프레임: **{", ".join(map(str, idx))}** · 실효 fps **{fps / int(step):.1f}**  \n'
            f'모델은 입력 5프레임 뒤로 44프레임을 생성합니다 (원본 기준 {idx[-1] + int(step)}~{last}번에 해당). 비교용 GT는 49프레임 중 {n_gt}프레임까지 있습니다.')

def view(fr, fps, start, step, pts):
    if not fr: return [], None, info_md(fr, fps, start, step)
    idx = [min(i, len(fr) - 1) for i in sel_idx(start, step)]
    gal = [(fr[i], f'입력 {k} · 원본 {i}번') for k, i in enumerate(idx)]
    return gal, draw_points(fr[idx[0]], pts), info_md(fr, fps, start, step)

def slider_updates(fr, fps, step):
    mx = max(0, len(fr) - 1 - int(step) * (N_IN - 1))
    return gr.update(maximum=mx, value=0), gr.update(value=int(step))

def on_upload(path):
    if not path: return [], 30.0, [None] * 4, gr.update(), gr.update(), [], None, info_md([], 30, 0, 1)
    fr, fps = read_video(path); step = 2 if fps >= 50 else 1
    s_up, st_up = slider_updates(fr, fps, step); pts = [None] * 4
    return (fr, fps, pts, s_up, st_up) + tuple(view(fr, fps, 0, step, pts))

def on_example(name):
    s = EXAMPLES[name]; fr, fps = read_video(s['path']); fps = float(s.get('fps', fps))
    pts = [None] * 4
    for j in (1, 2):
        m = np.asarray(imageio.get_reader(os.path.join(os.path.dirname(s['path']), f'mask_object_{j}.mp4')).get_data(0))[..., 0] > 127
        ys, xs = np.nonzero(m)
        if len(xs) >= 10: pts[j - 1] = [int(xs.mean()), int(ys.mean())]
    reg, mu = EX_REG[s['dataset']]; s_up, st_up = slider_updates(fr, fps, 1)
    return (s['path'], fr, fps, pts, s_up, st_up) + tuple(view(fr, fps, 0, 1, pts)) + (gr.update(value=REG_OF[reg]), gr.update(value=mu))

def on_click(fr, fps, start, step, pts, which, evt: gr.SelectData):
    if not fr: return pts, gr.update(), gr.update()
    k = int(which.split()[-1]) - 1; pts = list(pts); pts[k] = [int(evt.index[0]), int(evt.index[1])]
    nxt = f'물체 {min(k + 2, 4)}' if k < 3 and pts[k + 1] is None else which
    return pts, view(fr, fps, start, step, pts)[1], gr.update(value=nxt)

def clear_points(fr, fps, start, step):
    pts = [None] * 4; return pts, view(fr, fps, start, step, pts)[1], gr.update(value='물체 1')

def new_job(fr, start, step):
    job = f'{JOBS}/{time.strftime("%Y%m%d_%H%M%S")}_{np.random.randint(1e6):06d}'; os.makedirs(job)
    idx = sel_idx(start, step); np.savez_compressed(f'{job}/frames5.npz', frames=np.stack([fr[i] for i in idx]))
    gt = [fr[idx[0] + int(step) * i] for i in range(N_OUT) if idx[0] + int(step) * i < len(fr)]
    np.savez_compressed(f'{job}/gt.npz', frames=np.stack(gt)); return job

def check_inputs(fr, start, step, pts):
    if not fr: raise gr.Error('먼저 영상을 올리거나 예시 영상을 고르세요.')
    if sel_idx(start, step)[-1] >= len(fr): raise gr.Error('입력 5프레임이 영상 끝을 넘어갑니다. 시작 프레임이나 간격을 줄이세요.')
    p = [q for q in pts if q is not None]
    if not p: raise gr.Error('첫 입력 프레임에서 움직일 물체를 1개 이상 클릭하세요.')
    return p

def on_segment(fr, start, step, pts):
    p = check_inputs(fr, start, step, pts); job = new_job(fr, start, step)
    try: r = api('/segment', dict(job=job, points=p), timeout=300)
    except Exception as e: raise gr.Error(f'추론 서버에 연결하지 못했습니다: {e}')
    if 'error' in r: raise gr.Error(r['error'])
    small = [k + 1 for k, a in enumerate(r['areas']) if a < 30]
    msg = '마스크를 확인하세요. 색이 물체를 제대로 덮지 않으면 점을 물체 중앙으로 옮겨 다시 확인하세요.' + (f' 물체 {small}의 마스크가 매우 작습니다.' if small else '')
    return r['overlay'], msg

def on_run(fr, fps, start, step, pts, regime, mu, stop, steps, seed, prompt, baseline):
    p = check_inputs(fr, start, step, pts); job = new_job(fr, start, step)
    args = dict(job=job, points=p, fps=fps / int(step), regime=REGIMES[regime], mu=float(mu), stop=float(stop), steps=int(steps), seed=int(seed),
                prompt=prompt.strip() or 'The video shows rigid body motion.', baseline=bool(baseline))
    try: api('/run', args, timeout=30)
    except Exception as e: raise gr.Error(f'추론 서버에 연결하지 못했습니다: {e}')
    t0 = time.time(); none = (None,) * 6
    while True:
        st = api('/status', dict(job=job), timeout=30); el = time.time() - t0
        if st.get('state') == 'error': raise gr.Error('생성 중 오류: ' + st.get('error', ''))
        if st.get('state') == 'done': break
        msg = f'대기 중 (앞에 작업 {st.get("ahead", 0)}개)' if st.get('state') == 'queued' else f'**{st.get("step", "")}** 진행 중'
        yield (f'{msg} · {el:.0f}초 경과',) + none
        time.sleep(2)
    info = json.load(open(f'{job}/info.json')); tm = info['times']
    g = ', '.join(f'물체 {k + 1}: {"가이드" if v else "정지로 판단, 모델에 맡김"}' for k, v in enumerate(info['guided']))
    msg = (f'완료 ({time.time() - t0:.0f}초) · {g} · 추가로 찾은 물체 {info["n_extra_bodies"]}개  \n'
           f'시간: SAM2 {tm.get("sam2", 0)}초, 시뮬레이션 {tm.get("sim", 0)}초' + (f', DA3 {tm["da3"]}초' if 'da3' in tm else '') +
           f', 물리 가이드 생성 {tm.get("ours", 0)}초' + (f', 원본 생성 {tm["baseline"]}초' if 'baseline' in tm else '') + f'  \n결과 폴더: `{job}`')
    yield (msg, f'{job}/compare.mp4', f'{job}/ours.mp4', f'{job}/baseline.mp4' if baseline else None, f'{job}/pseudo.mp4', f'{job}/tracks.png', info)

CSS = '#pick img { cursor: crosshair; } .tight { gap: 6px; }'

def build():
    with gr.Blocks(title='물리 엔진 가이드 생성 데모', css=CSS) as app:
        fr, fps, pts = gr.State([]), gr.State(30.0), gr.State([None] * 4)
        gr.Markdown('## 물리 엔진 가이드 생성 데모 (PhysRVG + engine_s60)\n영상을 올리고 연속된 입력 5프레임을 고른 뒤, 첫 입력 프레임에서 움직일 물체를 클릭하세요. '
                    '물리 엔진이 입력 프레임만 보고 이후 궤적을 시뮬레이션하고, 그 궤적으로 PhysRVG의 생성을 가이드합니다.')
        with gr.Row():
            with gr.Column(scale=5):
                ex = gr.Dropdown(list(EXAMPLES), label='예시 영상 (test20)', value=None, info='고르면 장면 유형과 물체 위치가 자동으로 채워집니다.')
                vid = gr.Video(label='샘플 영상 올리기', sources=['upload'], height=260)
            with gr.Column(scale=7):
                info = gr.Markdown('영상을 올리거나 예시 영상을 고르세요.')
                with gr.Row():
                    start = gr.Slider(0, 1, value=0, step=1, label='시작 프레임', info='입력 5프레임 중 첫 프레임의 원본 번호')
                    step = gr.Slider(1, 8, value=1, step=1, label='프레임 간격', info='1이면 연속 프레임. 60fps 영상은 2를 권장 (모델은 25~30fps 기준)')
                gal = gr.Gallery(label='선택된 입력 5프레임 (모델 입력 수 고정)', columns=5, height=150, object_fit='contain', allow_preview=False)
        with gr.Row():
            with gr.Column(scale=7):
                pick = gr.Image(label='첫 입력 프레임: 움직일 물체를 클릭', interactive=False, elem_id='pick', height=380)
                with gr.Row():
                    which = gr.Radio(['물체 1', '물체 2', '물체 3', '물체 4'], value='물체 1', label='클릭으로 지정할 물체', scale=4)
                    clr = gr.Button('점 모두 지우기', scale=1)
                seg_btn = gr.Button('마스크 확인 (SAM2)')
                seg_msg = gr.Markdown()
                seg_img = gr.Image(label='입력 5프레임의 물체 마스크', interactive=False, height=300)
            with gr.Column(scale=5):
                regime = gr.Radio(list(REGIMES), value=list(REGIMES)[0], label='장면 유형 (물리 엔진 선택)')
                mu = gr.Slider(0.0, 1.0, value=0.3, step=0.05, label='바닥 마찰 계수 (바닥 장면만)', info='ComPhy 0.3, Physion++ 0.1')
                with gr.Accordion('생성 설정', open=False):
                    stop = gr.Slider(0.2, 0.9, value=0.6, step=0.05, label='가이드 구간 (전체 디노이징 스텝 중 비율)', info='engine_s60 = 0.6')
                    steps = gr.Slider(8, 32, value=16, step=4, label='디노이징 스텝')
                    seed = gr.Number(value=0, precision=0, label='seed')
                    prompt = gr.Textbox(value='The video shows rigid body motion.', label='프롬프트')
                baseline = gr.Checkbox(value=True, label='PhysRVG 원본(가이드 없음)도 같은 seed로 생성해서 비교')
                run = gr.Button('생성', variant='primary', size='lg')
                status = gr.Markdown()
        cmp = gr.Video(label='비교: GT | PhysRVG 원본 | 물리 가이드 (INPUT = 입력 프레임)', autoplay=True, loop=True)
        with gr.Row():
            ours = gr.Video(label='물리 가이드 결과 (engine_s60)', loop=True)
            base = gr.Video(label='PhysRVG 원본', loop=True)
            pseudo = gr.Video(label='시뮬레이션 궤적으로 만든 의사 영상', loop=True)
        with gr.Row():
            tracks = gr.Image(label='엔진 궤적 (흰 점 = 관측 프레임 0~4, 선 = 시뮬레이션)', interactive=False)
            meta = gr.JSON(label='실행 정보')

        vout = [gal, pick, info]
        vid.upload(on_upload, vid, [fr, fps, pts, start, step] + vout)
        ex.change(on_example, ex, [vid, fr, fps, pts, start, step] + vout + [regime, mu])
        for c in (start, step): c.release(view, [fr, fps, start, step, pts], vout)
        step.release(lambda f, s: gr.update(maximum=max(0, len(f) - 1 - int(s) * (N_IN - 1))), [fr, step], start)
        pick.select(on_click, [fr, fps, start, step, pts, which], [pts, pick, which])
        clr.click(clear_points, [fr, fps, start, step], [pts, pick, which])
        seg_btn.click(on_segment, [fr, start, step, pts], [seg_img, seg_msg])
        run.click(on_run, [fr, fps, start, step, pts, regime, mu, stop, steps, seed, prompt, baseline], [status, cmp, ours, base, pseudo, tracks, meta])
    return app

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=7871); ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--server', default=SERVER); a = ap.parse_args(); SERVER = a.server
    auth = tuple(open(f'{E}/.app_auth').read().split()) if os.path.exists(f'{E}/.app_auth') else None
    build().queue(default_concurrency_limit=4).launch(server_name=a.host, server_port=a.port, allowed_paths=[JOBS, os.path.realpath(f'{E}/data/scenes')], auth=auth)
