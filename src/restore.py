"""독립 평가용 locked-r1. README의 실행 예시 참조. 소실부가 있으면 --arm F, C0, C5 중 하나를 명시한다.

입력: 스캔 사진, 빛샘 범위 마스크(필수), 완전 소실부 마스크(선택), 빛샘 색(white|red), 장면 문구(선택).
  마스크 PNG: 흰색 = 해당 영역, 검은색 = 아님. 사진과 같은 크기.
처리 (정답·합성 매개변수 사용 없음):
  0. 짧은 변이 --work-short(기본 512, 검증한 조건)보다 크면 그 크기로 줄여 처리한다. 출력도 처리 해상도.
  1. LaMa(big-lama)로 범위 전체를 채운다(저주파 바탕·미리 채우기용).
  2. 반투명 영역(범위): white → C1e r1 (LaMa 최저주파 + 입력 세부 × 투과율 증폭, 안쪽 4 px 되붙이기)
                       red   → 채널 회귀 (범위 밖 정상 화소로 R = aG + bB + c 최소제곱, 범위 안 R만 예측값, 안쪽 8 px 페더)
  3. 완전 소실부(64 px 이상일 때): FLUX.2 Klein Base 4B
       a. 생성기 입력 = 2단계 결과, 소실부+16 px는 LaMa 결과를 흐리게(σ12) 미리 채움   [일반 모양으로의 일반화: 미검증]
       b. 문구 = --prompt, 없으면 Qwen2.5-VL 자동 캡션(별도 프로세스) + 장면 연장 지시
       c. Klein 50단계, guidance 4, strength 1, 시드 고정, F 유지·C0 전체·C5 블록 6~10 전반 참조 차단
       d. 마무리: 생성 원본이 다시 그린 주변(소실부 밖 16–112 px)과 2단계 결과를 겹쳐 아핀 색 변환·대역별 선명도·입자를 맞추고,
          소실부 바깥 24 px에서 섞는다.
  4. 출력: final.png, generated_map.png(생성 반영 가중치), meta.json(입력 해시·설정·진단), compare/(--no-compare로 생략).
범위 밖은 입력 화소 그대로임을 검사한다."""
import argparse, json, os, sys, time, hashlib, subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent; R4 = HERE.parent

import restoration_methods as fm  # noqa: E402

VERSION = 'public-locked-r1'  # v1 대비 변경: (1) 생성 입력의 흰 화소 대체, (2) 자동 캡션 빛 묘사 제거. 검증 전 개발판
LAMA = R4 / 'models/big-lama.pt'; KLEIN = R4 / 'models/klein'; QWEN = R4 / 'models/qwen'
SEED = 20261223; OLS_SEED = 20261228; CORE_MIN = 64; GEN_PAD = 16; PREFILL_SIG = 12; FIN_RING = (16, 112); FIN_BLEND = 24
SCENE_SUFFIX = (" A seamless continuation of the surrounding scene with the same perspective, lighting and colors."
                " Natural film photograph with soft focus and fine grain.")


def sha(b): return hashlib.sha256(b).hexdigest()
def rd(p): return np.asarray(Image.open(p).convert('RGB'))
def rmask(p, shape):
    m = np.asarray(Image.open(p).convert('L')) > 127
    if m.shape != shape: raise SystemExit(f'마스크 크기 {m.shape}가 사진 {shape}와 다릅니다: {p}')
    return m


def resize(D, masks, short):
    H, W = D.shape[:2]; s = short / min(H, W)
    if s >= 1: return D, masks, 1.0
    size = (round(W * s), round(H * s))
    D2 = np.asarray(Image.fromarray(D).resize(size, Image.LANCZOS))
    return D2, [np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127 for m in masks], s


def channel_regression(D, full, seed=OLS_SEED):
    """E2 후속 ols와 같은 식(F1 A6 fit_global 'ols', E2 outputs의 8 px 페더)."""
    Df = D.astype(np.float64); idx = np.flatnonzero((~full).ravel())
    idx = np.random.default_rng(seed).choice(idx, min(len(idx), 50000), False)
    G, B = Df[..., 1].ravel(), Df[..., 2].ravel(); X = np.column_stack([G, B, np.ones_like(G)])
    if len(idx)<200 or np.linalg.cond(X[idx])>1e6: return D.copy(), None
    w, *_ = np.linalg.lstsq(X[idx], Df[..., 0].ravel()[idx], rcond=None)
    Y = Df.copy(); Y[..., 0] = (X @ w).reshape(D.shape[:2])
    a = np.minimum(1, ndi.distance_transform_edt(full) / 8)[..., None]
    return np.rint((Df + a * (Y - Df)).clip(0, 255)).astype(np.uint8), [float(v) for v in w]


def caption(img_path, out_json):
    """Qwen 자동 캡션: FLUX 전용 라이브러리 경로와 분리하려고 별도 프로세스로 실행."""
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    subprocess.run([sys.executable, str(HERE / 'caption.py'), str(img_path), str(out_json), str(QWEN)], check=True, env=env)
    from caption_clean import clean                       # v2-dev (2): 빛샘·빛 묘사 구절 제거
    j = json.loads(Path(out_json).read_text()); j['caption_raw'] = j['caption']; j['caption'], j['removed'] = clean(j['caption'])
    Path(out_json).write_text(json.dumps(j, ensure_ascii=False, indent=1)); return j['caption']


WHITE = 235


def deblank(X, gen, sigmas=(12, 24, 48, 96, 192)):
    """v2-dev (1): 생성 입력 중 흰 화소(RGB 모두 ≥ 235)를 흰색이 아닌 주변 화소의 정규화 합성곱 연장으로 바꾼다."""
    Wm = gen & (X.min(-1) >= WHITE)
    if not Wm.any(): return X, 0.0
    valid = X.min(-1) < WHITE; Xf = X.astype(np.float64); out = Xf.copy(); todo = Wm.copy()
    if not valid.any(): raise ValueError('흰색 대체용 문맥 없음')
    for s in sigmas:
        num = ndi.gaussian_filter(Xf * valid[..., None], (s, s, 0)); den = ndi.gaussian_filter(valid.astype(np.float64), s)
        ok = todo & (den > 1e-3); out[ok] = num[ok] / den[ok, None]; todo &= ~ok
        if not todo.any(): break
    if todo.any(): out[todo] = Xf[valid].mean(0)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), float(Wm.sum() / gen.sum())


def flux(X, gen, prompt, seed, arm):
    import torch
    from klein_loader import Flux2KleinInpaintPipeline
    pipe = Flux2KleinInpaintPipeline.from_pretrained(str(KLEIN), local_files_only=True, torch_dtype=torch.bfloat16).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    H, W = gen.shape; pad = ((0, -H % 16), (0, -W % 16))
    pic = Image.fromarray(np.pad(X, pad + ((0, 0),), mode='edge')); mp = Image.fromarray(np.pad(gen.astype(np.uint8) * 255, pad, mode='edge'))
    from reference_control import install
    audit=install(pipe,np.pad(gen,pad,mode="edge"),arm)
    with torch.inference_mode():
        o = pipe(prompt=prompt, image=pic, mask_image=mp, width=pic.width, height=pic.height, strength=1., guidance_scale=4.,
                 num_inference_steps=50, generator=torch.Generator(device='cuda').manual_seed(seed)).images[0]
    peak = torch.cuda.max_memory_allocated() / 2 ** 30; del pipe; torch.cuda.empty_cache()
    return np.asarray(o)[:H, :W], peak, audit()


def finish(raw, Bg, core, gen):
    """생성 원본이 다시 그린 주변과 2단계 결과의 겹침으로 색·선명도·입자를 맞추고 바깥 24 px에서 섞는다."""
    lum = lambda x: x.mean(-1)
    d_out = ndi.distance_transform_edt(~core)
    O = (~gen) & (d_out >= FIN_RING[0]) & (d_out <= FIN_RING[1]) & (Bg.max(-1) < 250)
    if O.sum() < 2000: O = (~gen) & (Bg.max(-1) < 250)
    r, B = raw.astype(np.float64), Bg.astype(np.float64); H, W = core.shape
    def fallback():
        w=np.where(core,1.,np.clip(1-d_out/FIN_BLEND,0,1))
        return np.rint(B+(r-B)*w[...,None]).astype(np.uint8),w,dict(skipped="insufficient or unstable overlap",overlap_px=int(O.sum()))
    if O.sum()<2000:return fallback()
    X = np.c_[r[O], np.ones(O.sum())]; M = np.linalg.lstsq(X, B[O], rcond=None)[0]
    res = np.abs(X @ M - B[O]).sum(1); keep = res <= np.percentile(res, 90)
    if keep.sum()<200 or np.linalg.cond(X[keep])>1e6:return fallback()
    M = np.linalg.lstsq(X[keep], B[O][keep], rcond=None)[0]
    rc = np.clip(np.c_[r.reshape(-1, 3), np.ones(H * W)] @ M, 0, 255).reshape(H, W, 3)
    ps = lambda a: float(10 * np.log10(255 ** 2 / max(((a[O] - B[O]) ** 2).mean(), 1e-9)))
    BR, BB = fm.bands(rc), fm.bands(B); s = []
    for k in range(5):
        s.append(float(np.clip(lum(BB[k])[O].std() / max(lum(BR[k])[O].std(), 1e-6), 0.5, 1.5))); BR[k] *= s[-1]
    rs = sum(BR)
    def grain(b0, b1, m):
        en = ndi.uniform_filter(np.abs(lum(b1)), 9); f = m & (en <= np.percentile(en[m], 30)); return 1.4826 * np.median(np.abs(lum(b0)[f]))
    Bs = fm.bands(rs); gB, gS = grain(BB[0], BB[1], O), grain(Bs[0], Bs[1], O); add = float(np.sqrt(max(0.0, gB ** 2 - gS ** 2)))
    if add > 0:
        n = ndi.gaussian_filter(np.random.default_rng(SEED).standard_normal((H, W)), 0.5); rs += (n / n.std() * add)[..., None]
    w = np.where(core, 1.0, np.clip(1 - d_out / FIN_BLEND, 0, 1))
    out = np.clip(np.rint(w[..., None] * rs + (1 - w[..., None]) * B), 0, 255).astype(np.uint8)
    return out, w, dict(overlap_px=int(O.sum()), overlap_psnr_before=ps(r), overlap_psnr_after_colour=ps(rc), colour_matrix=M.round(4).tolist(),
                        band_scale=s, grain_bg=float(gB), grain_gen=float(gS), grain_added=add)


def main():
    ap = argparse.ArgumentParser(description='빛샘 복원 최종 파이프라인 ' + VERSION)
    ap.add_argument('photo', type=Path); ap.add_argument('range_mask', type=Path)
    ap.add_argument('--core', type=Path, help='완전 소실부 마스크(선택)')
    ap.add_argument('--colour', choices=['white', 'red'], required=True)
    ap.add_argument('--fixed-prompt', action='store_true', help='Use only the fixed scene-continuation instruction')
    ap.add_argument('--prompt', help='장면 설명(영어 권장, 빛샘·흰 띠 설명은 넣지 않음). 없으면 자동 캡션')
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--work-short', type=int, default=512); ap.add_argument('--no-compare', action='store_true')
    ap.add_argument('--arm',choices=['F','C0','C5'])
    a = ap.parse_args(); t0 = time.time(); warn = []
    if a.out.exists() and any(a.out.iterdir()): raise SystemExit(f'출력 폴더가 비어 있지 않습니다: {a.out}')
    a.out.mkdir(parents=True, exist_ok=True)
    D0 = rd(a.photo); full0 = rmask(a.range_mask, D0.shape[:2]); core0 = rmask(a.core, D0.shape[:2]) if a.core else np.zeros_like(full0)
    if (core0 & ~full0).any(): raise ValueError(f'소실부 중 범위 밖 {int((core0 & ~full0).sum())} px. 범위 마스크를 확인하세요')
    D, (full, core), scale = resize(D0, [full0, core0], a.work_short)
    if scale < 1: warn.append(f'처리 해상도로 축소(배율 {scale:.3f}); 출력은 {D.shape[1]}×{D.shape[0]}')
    if full.sum() < 200: raise SystemExit('빛샘 범위가 너무 작습니다(200 px 미만).')
    if 0 < core.sum() < CORE_MIN: warn.append('소실부가 64 px 미만이라 생성 단계를 건너뜀'); core = np.zeros_like(core)
    meta = dict(version=VERSION, code_sha=sha(Path(__file__).read_bytes()), methods_sha=sha((HERE / 'restoration_methods.py').read_bytes()),
                photo=str(a.photo), photo_sha=sha(a.photo.read_bytes()), range_sha=sha(a.range_mask.read_bytes()), core_sha=sha(a.core.read_bytes()) if a.core else None,
                colour=a.colour, seed=a.seed, work_shape=list(D.shape[:2]), scale=scale, range_frac=float(full.mean()), core_frac=float(core.mean()))
    if core.any() and not a.arm: raise ValueError("소실부 생성에는 --arm F/C0/C5 지정 필요")
    # 1. LaMa
    M4raw = fm.lama_runner()(D, full); M4f = fm.blend_inner(M4raw, D, full)
    import torch; torch.cuda.empty_cache()
    # 2. 반투명 영역
    C = {}
    if a.colour == 'white':
        Bg, diag = fm.vbf(D, full, None, M4f, **fm.C1KW['C1e'], inner=True)
        meta['veil'] = dict(method='C1e r1', **diag)
        C['B0'] = fm.b0(D, full, M4f, inner=True); C['LaMa_range'] = M4f
    else:
        Bg, coef = channel_regression(D, full)
        if coef is None: warn.append("회귀 불안정, 반투명 영역 입력 유지")
        meta['veil'] = dict(method='channel regression (ols)', R_from_GB=coef)
        C['B0'] = fm.b0(D, full, M4f, inner=True); C['C1e'] = fm.vbf(D, full, None, M4f, **fm.C1KW['C1e'], inner=True)[0]
    Image.fromarray(Bg).save(a.out / 'background.png')
    Image.fromarray(full.astype('uint8') * 255).save(a.out / 'range_mask.png')
    Image.fromarray(core.astype('uint8') * 255).save(a.out / 'core_mask.png')
    out, gmap = Bg, np.zeros(full.shape)
    # 3. 완전 소실부
    if core.any():
        gen = ndi.binary_dilation(core, iterations=GEN_PAD)
        X = Bg.copy(); X[gen] = np.clip(ndi.gaussian_filter(M4raw.astype(np.float64), (PREFILL_SIG, PREFILL_SIG, 0)), 0, 255).astype(np.uint8)[gen]
        X, white_frac = deblank(X, gen)
        Image.fromarray(X).save(a.out / 'flux_input.png')
        if a.fixed_prompt: prompt, src = SCENE_SUFFIX.strip(), 'fixed'
        elif a.prompt: prompt, src = a.prompt + SCENE_SUFFIX, 'user'
        else:
            cap = caption(a.out / 'flux_input.png', a.out / 'caption.json'); prompt, src = cap + SCENE_SUFFIX, 'auto'
            warn.append('자동 캡션 사용: 실제 사진에서 빛샘을 장면으로 묘사할 수 있음(F2_semantic W18). 문구 직접 입력 권장')
        raw, peak, meta["attention"] = flux(X, gen, prompt, a.seed, a.arm); Image.fromarray(raw).save(a.out / 'flux_raw.png')
        out, gmap, fin = finish(raw, Bg, core, gen)
        meta['core'] = dict(method='FLUX.2 Klein Base 4B + overlap finish', prompt=prompt, prompt_source=src, gen_pad=GEN_PAD, prefill='LaMa blur σ12 + 흰 화소 정규화 합성곱 대체 (v2-dev)', prefill_white_replaced=white_frac,
                            peak_GiB=peak, finish=fin)
        C['LaMa_core'] = fm.dual(M4raw, Bg, core)
        if 'skipped' in fin:warn.append(fin['skipped'])
        alpha = np.where(core,1.,np.minimum(1.,ndi.distance_transform_edt(full)/4))
        out=np.rint(D+(out.astype(float)-D)*alpha[...,None]).astype(np.uint8)
        gmap=gmap*alpha
    if not np.array_equal(out[~full],D[~full]) or gmap[~full].any():
        raise RuntimeError("마스크 외부 변경")
    meta['outside_changed']=0
    Image.fromarray(out).save(a.out / 'final.png'); Image.fromarray(D).save(a.out / 'input_work.png')
    Image.fromarray(np.rint(gmap * 255).astype(np.uint8)).save(a.out / 'generated_map.png')
    if not a.no_compare:
        (a.out / 'compare').mkdir(exist_ok=True)
        for k, v in C.items(): Image.fromarray(v).save(a.out / 'compare' / f'{k}.png')
    meta.update(warnings=warn, seconds=round(time.time() - t0, 1), outputs=sorted(p.name for p in a.out.iterdir()))
    (a.out / 'meta.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print('완료', a.out, '| 경고:', '; '.join(warn) if warn else '없음')


if __name__ == '__main__':
    main()
