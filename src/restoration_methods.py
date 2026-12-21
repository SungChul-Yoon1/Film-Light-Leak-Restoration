"""F2 제안 방법 (F2_protocol.md §2, §3, §3.5). 이 모듈은 정답·훼손 매개변수·평가 영역을 받지 않는다.
허용 입력: 훼손 입력 D(uint8 RGB), 사용자 마스크 full/core(bool), 기존 방법·사전학습 모델의 출력(uint8 RGB).

구성 표기
  [기존]  이미 있던 알고리즘을 그대로 쓴 부분
  [신규]  F1·E2 결과를 근거로 이번에 설계한 부분
"""
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage as ndi

def blend(out, D, mask, sig=8):
    w = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sig).astype(np.float64)[..., None]
    return np.clip(np.round(w * out.astype(np.float64) + (1 - w) * D.astype(np.float64)), 0, 255).astype(np.uint8)

NB = 6  # [기존] F1 A5와 같은 6단 라플라시안 피라미드

# 후보 1 고정 값 (프로토콜 §2.3, 결과를 보고 바꾸지 않는다)
W_M1 = 0.35      # A8 LOBO 선형 결합 가중치(M1 0.36)를 반올림
A_PCT = 99.5     # 빛샘 색 A_c: 범위 안 입력의 채널별 백분위
T_MIN = 0.25     # 투과율 하한
T_SIG = 4.0      # t̂ 평활 σ(px)
T_EPS = 1.0      # 베일 모형 유효 조건: A − L_D > 1, A − L_out > 1 (코드값)
# 후보 2 고정 값
CORE_MIN = 64    # 중심부 화소가 이보다 적으면 중심부 처리를 하지 않는다
FEATHER = 4      # 중심부 안쪽 선형 페더 폭(px). 중심부 밖 가중치는 정확히 0
GROW = (8, 16, 32)

C1KW = dict(C1a=dict(use_L=True, use_V=False, gmax=0), C1b=dict(use_L=True, use_V=True, gmax=0),
            C1c=dict(use_L=True, use_V=True, gmax=2.0), C1d=dict(use_L=True, use_V=True, gmax=3.0),
            C1e=dict(use_L=False, use_V=True, gmax=2.0))
C2NAMES = ['V2', 'V3', 'V3s', 'V5'] + [f'V4_{g}' for g in GROW] + [f'V6_{g}' for g in GROW]


def bands(x):
    """[기존] F1 f1_a458_collect.bands 와 같은 정의(복사): 6단 라플라시안, 각 대역을 원 해상도로 올려 반환. 합 = 입력."""
    G = [np.asarray(x, np.float32)]
    for _ in range(NB - 1): G.append(cv2.pyrDown(G[-1]))
    L = [G[k] - cv2.pyrUp(G[k + 1], dstsize=G[k].shape[1::-1]) for k in range(NB - 1)] + [G[-1]]
    out = []
    for k, l in enumerate(L):
        y = l
        for j in range(k - 1, -1, -1): y = cv2.pyrUp(y, dstsize=G[j].shape[1::-1])
        out.append(y.astype(np.float64))
    return out


def low_high(x):
    """최저주파(마지막 대역)와 나머지 5대역의 합."""
    b = bands(x)
    return b[-1], sum(b[:-1])


def leak_colour(D, full, pct=A_PCT):
    """[신규] 빛샘 색 A_c 추정: 범위 안 입력의 채널별 높은 백분위. 입력과 마스크만 사용."""
    return np.array([np.percentile(D[..., c][full], pct) for c in range(3)], np.float64)


def blend_inner(out, D, mask, feather=FEATHER):
    """[사후 수정 r1] 마스크 안쪽 거리 기반 페더로 되붙이기. 마스크 밖은 입력 화소 그대로(가중치 정확히 0)."""
    w = np.minimum(1.0, ndi.distance_transform_edt(mask) / float(feather))[..., None]
    o = np.clip(np.round(w * np.asarray(out, np.float64) + (1 - w) * D.astype(np.float64)), 0, 255).astype(np.uint8)
    o[~mask] = D[~mask]
    return o


def vbf(D, full, M1f, M4f, use_L=True, use_V=True, gmax=2.0, w=W_M1, inner=False):
    """후보 1: 베일 일관 대역 결합 (VBF).
    D: 입력, full: 사용자 범위 마스크, M1f: M1(S-R5 DCP) final, M4f: M4i(LaMa 범위) final.
    use_L [신규]: 저주파를 두 출처(M1·M4i)로 보완. False면 M4i 저주파만(기존 단순 결합 B0와 같음).
    use_V [신규]: 한쪽 교체 L_out = min(L_D, L̂). 백색 베일은 빛을 더하기만 한다는 제약.
    gmax  [신규]: 세부 진폭 복원 상한. 0 또는 1이면 진폭 복원 없음.
      베일 모형 D = t·I + (1−t)·A 에서 t̂ = (A − L_D)/(A − L_out).
      유효 조건(A − L_D > 1 그리고 A − L_out > 1)을 만족하지 않는 화소·채널은 모형이 성립하지 않으므로 t̂ = 1(증폭 없음).
      평활(σ4) 뒤에도 무효 위치는 다시 t̂ = 1로 둔다. t̂ > 1(L_out > L_D)도 1로 자른다.
    반환: (최종 uint8, 진단 dict)"""
    Df = D.astype(np.float64)
    LD, HD = low_high(Df)
    L4 = low_high(M4f)[0]
    Lhat = w * low_high(M1f)[0] + (1 - w) * L4 if use_L else L4
    Lout = np.minimum(LD, Lhat) if use_V else Lhat
    diag = {}
    if gmax and gmax > 1:
        A = leak_colour(Df, full)
        num, den = A - LD, A - Lout
        valid = (num > T_EPS) & (den > T_EPS)
        t = np.where(valid, num / np.where(valid, den, 1.0), 1.0)
        t = np.clip(t, T_MIN, 1.0)
        t = np.stack([cv2.GaussianBlur(t[..., c].astype(np.float32), (0, 0), T_SIG) for c in range(3)], -1).astype(np.float64)
        t = np.where(valid, np.clip(t, T_MIN, 1.0), 1.0)
        g = np.minimum(1.0 / t, gmax)
        Hout = g * HD
        fm_ = full[..., None].repeat(3, -1)
        diag = dict(A=A.tolist(), frac_invalid=float((~valid)[fm_].mean()), frac_amp=float((g > 1.0 + 1e-6)[fm_].mean()),
                    frac_cap=float((g >= gmax - 1e-6)[fm_].mean()), g_med=float(np.median(g[fm_])), g_p95=float(np.percentile(g[fm_], 95)))
    else:
        Hout = HD
    Y = np.clip(Lout + Hout, 0, 255)
    return (blend_inner(Y, D, full) if inner else blend(Y, D, full)), diag


def b0(D, full, M4f, inner=False):
    """[기존] F1 A5 단순 결합(비트 000001): 최저주파 = M4i, 나머지 = 입력. inner = 사후 수정 r1 되붙이기."""
    return vbf(D, full, None, M4f, use_L=False, use_V=False, gmax=0, inner=inner)[0]


# ---------------- 후보 2: Dual-mask ----------------

def grow_core(core, full, px):
    """[신규] core를 px만큼 넓히되 범위(full) 안으로 자른다. 생성 마스크용."""
    if px <= 0: return core.copy()
    return ((ndi.distance_transform_edt(~core) <= px) & full) | core


def core_weight(core, feather=FEATHER):
    """[신규] 중심부 안쪽 거리 기반 페더: w = min(1, d_in/feather), d_in = 중심부 안에서 바깥까지의 거리(경계 화소 1).
    중심부 밖은 정확히 0이므로 배경이 화소 단위로 보존된다."""
    return np.minimum(1.0, ndi.distance_transform_edt(core) / float(feather))


def dual(gen_raw, background, core):
    """[신규] 생성 결과를 중심부에만 반영. 중심부 밖은 배경 그대로(검사 포함)."""
    w = core_weight(core)[..., None]
    out = np.clip(np.round(w * gen_raw.astype(np.float64) + (1 - w) * background.astype(np.float64)), 0, 255).astype(np.uint8)
    assert np.array_equal(out[~core], background[~core]), 'dual: 중심부 밖 변경'
    return out


def lama_runner(device='cuda'):
    """[기존] D6과 같은 big-lama TorchScript, 같은 전처리(8 배수 반사 패딩)."""
    import torch
    net = torch.jit.load(str(Path(__file__).resolve().parents[1] / 'models/big-lama.pt'), map_location=device).eval()

    def run(X, m):
        H, W = X.shape[:2]; ph, pw = (8 - H % 8) % 8, (8 - W % 8) % 8
        x = torch.from_numpy(np.pad(X, ((0, ph), (0, pw), (0, 0)), mode='reflect')).permute(2, 0, 1)[None].float().to(device) / 255
        mm = torch.from_numpy(np.pad(m.astype(np.uint8), ((0, ph), (0, pw)))).float()[None, None].to(device)
        with torch.no_grad(): y = net(x, mm)
        return np.clip(np.round(y[0].permute(1, 2, 0).cpu().numpy()[:H, :W] * 255), 0, 255).astype(np.uint8)
    return run


