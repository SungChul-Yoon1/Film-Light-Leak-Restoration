"""v2-dev: 자동 캡션에서 빛샘·빛 묘사 구절을 지운다.
쉼표·세미콜론, 그리고 with / framed by / illuminated by / lit by / 'and a(n)' 앞에서 잘라, 빛 관련 단어가 든 조각만 뺀다(구분자는 원문 유지)."""
import re
LEAK = re.compile(r"\b(light|lights|lighting|lit|illuminat\w*|streak\w*|flare\w*|glow\w*|glare|distortion\w*|leak\w*|overexpos\w*|exposure|haze|hazy|beam\w*|rays?|white band\w*|blown)\b", re.I)
SEP = re.compile(r"(\s*[,;]\s*|\s+(?=(?:with|framed by|illuminated by|lit by)\b)|\s+(?=and (?:a|an)\b))", re.I)


def clean(cap):
    body = cap.strip().rstrip('.')
    toks = SEP.split(body)                      # [조각, 구분자, 조각, 구분자, ...]
    pieces = [(toks[i - 1] if i else '', toks[i]) for i in range(0, len(toks), 2)]
    keep = [(s, p) for s, p in pieces if p.strip() and not LEAK.search(p)]
    removed = [p for s, p in pieces if LEAK.search(p)]
    if not keep: return 'A natural continuation of the surrounding scene.', removed
    out = keep[0][1] + ''.join(s + p for s, p in keep[1:])
    out = re.sub(r'\s+(with|and|framed by)\s*$', '', out).strip(' ,;')
    return out[0].upper() + out[1:] + '.', removed
