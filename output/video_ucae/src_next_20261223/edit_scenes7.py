# edit_scenes7.py : on-screen text that follows the second round of narration changes (2026-12-23). Exact replacements, each once.
import io, subprocess
E = {'sc2.js': [], 'sc3.js': [], 'sc4.js': [], 'sc5.js': []}
def rep(f, a, b): E[f].append((a, b))

# dec: the label about the two blocks was drawn over the point cloud -> bottom right
rep('sc2.js', "txt('디코더: cross-attention block 두 층', 48, 552, { s: 26, w: 500 }); txt('block = attention + 더하기 + MLP', 48, 592, { s: 21, col: GY })",
    "txt('디코더: cross-attention block 두 층', 1240, 566, { an: 'r', s: 26, w: 500 }); txt('block = attention + 더하기 + MLP', 1240, 604, { an: 'r', s: 21, col: GY })")
# dec: where the rest of the weight of the second layer is
rep('sc2.js', "txt('10번 node', Q[0] - 26, Q[1] - 86, { an: 'c', s: 25, col: YE, al: p.P(3.7) })",
    "txt('10번 node', Q[0] - 26, Q[1] - 86, { an: 'c', s: 25, col: YE, al: p.P(3.4) }); txt('고르게 읽으면 node 하나에 0.02 %', 1240, 566, { an: 'r', s: 23, col: GY, al: p.P(3.55) * (1 - p.P(4, .5)) }); txt('나머지 74 %는 부품 전체에 얇게 퍼져 있다', 1240, 604, { an: 'r', s: 23, col: GY, al: p.P(3.78) * (1 - p.P(4, .5)) })")
rep('sc2.js', "txt('26 %', Q[0] - 26, Q[1] - 46, { an: 'c', s: 46, f: 'num', col: YE, al: p.P(3.45) })", "txt('26 %', Q[0] - 26, Q[1] - 46, { an: 'c', s: 46, f: 'num', col: YE, al: p.P(3.22) })")
# pos: what the centre and the size are
rep('sc2.js', "txt('x₀: 중심   L: 부품의 크기', 178, 186, { an: 'c', s: 21, col: GY })",
    "txt('x₀: 부품을 감싸는 상자의 중심', 34, 180, { s: 19, col: GY }); txt('L: 가장 긴 변의 절반 → 좌표는 −1과 1 사이', 34, 206, { s: 19, col: GY })")
# result: validation samples; the note about the 75 % case next to its label
rep('sc2.js', "txt('복원 오차의 중앙값 (데이터셋 7개, 채널 57개)', 640, 104, { an: 'c', s: 25, col: GY })", "txt('복원 오차의 중앙값 (데이터셋 7개, 채널 57개 · 학습에 쓰지 않은 해석)', 640, 104, { an: 'c', s: 25, col: GY })")
rep('sc2.js', "txt('이때 채널을 구분해 주는 것은 상태와 tag뿐이다', x0 + 12, 556, { s: 19, col: '#ff9d92', al: p.P(2.45) })",
    "txt('구분해 주는 것은 상태와 tag뿐', x0 - 22, 548, { an: 'r', s: 20, col: '#ff9d92', al: p.P(2.3) }); txt('학습할 때 query의 이름은 가린 적이 없다', x0 - 22, 576, { an: 'r', s: 20, col: '#ff9d92', al: p.P(2.5) })")
# allnodes: who relates the nodes
rep('sc2.js', "fade(p.P(1.45), () => txt('나눠서 계산해도 결과가 같다', 400, 592, { an: 'c', s: 26 }))",
    "fade(p.P(1.3) * (1 - p.P(1.6, .4)), () => txt('나눠서 계산해도 결과가 같다', 400, 592, { an: 'c', s: 26 })); fade(p.P(1.66), () => txt('node 사이의 관계는 디코더와 그 뒤의 예측 모델이 맡는다', 400, 592, { an: 'c', s: 24, col: YE }))")
# variant: which sample, which error
rep('sc3.js', "'node를 절반만 넣고 물은 결과'", "'고무 판 · node를 절반만 넣고 물은 결과'")
rep('sc3.js', "'상대 오차, %'", "'상대 L1 오차, %'")
# pool: a real missing value
rep('sc4.js', "txt('나머지 토큰끼리 합이 다시 100 %가 된다', 640, 590, { an: 'c', s: 26, al: p.P(8.55) })",
    "txt('나머지 토큰끼리 합이 다시 100 %가 된다', 640, 576, { an: 'c', s: 26, al: p.P(8.42) }); txt('이 브래킷에서 하중은 node 93개에만 값이 있다 · 나머지 4,909개 node에서는 하중 토큰이 이렇게 빠진다', 640, 612, { an: 'c', s: 21, col: YE, al: p.P(8.6) })")
# ident: the states of the bracket's channels; the encoder only stores; the tag is used in the query too
rep('sc4.js', "on = k === 1 ? p.P(5.5, .5) : 0;", "on = k === 1 ? p.P(5.42, .5) : k === 2 ? p.P(5.58, .5) * (1 - p.P(5.68, .5)) : 0;")
rep('sc4.js', "txt('브래킷의 변위 x는 구해야 할 값 → “다음”의 줄', 60, 532, { s: 21, col: YE, al: p.P(5.62) })",
    "txt('브래킷: 하중, 변위, 응력 → “다음” · 고정 여부 → “없음”', 60, 520, { s: 21, col: YE, al: p.P(5.44) }); txt('인코더는 지금 값도 다음 값도 그대로 벡터에 담는다', 60, 558, { s: 21, al: p.P(5.68) }); txt('다음 값을 예측하는 모델은 그 뒤의 단계', 60, 590, { s: 19, col: GY, al: p.P(5.84) })")
rep('sc4.js', "{ const f = p.E(5.66, 5.92);", "{ const f = p.E(5.46, 5.56);")
rep('sc4.js', "txt('tag의 크기는 이름 벡터의 5분의 1쯤이라 색이 옅다', 60, 566, { s: 19, col: GY, al: p.P(6.7) })",
    "txt('tag의 크기는 이름 벡터의 5분의 1쯤이라 색이 옅다', 60, 564, { s: 19, col: GY, al: p.P(6.66) }); txt('디코더에 물을 때에도 같은 tag를 쓴다 → 어느 채널을 묻는지 가리킨다', 60, 600, { s: 21, col: YE, al: p.P(6.76) })")
rep('sc4.js', "txt('이름이 같은 채널이 둘이어도 tag가 달라 구분된다', 60, 532, { s: 21, col: YE, al: p.P(6.62) })", "txt('이름을 모르는 채널이 둘이어도 tag가 달라 구분된다', 60, 530, { s: 21, col: YE, al: p.P(6.52) })")
# pos card: 2-D analyses
rep('sc5.js', "txt('51', 1012, 252, { an: 'c', s: 26, f: 'num' }) });", "txt('51', 1012, 252, { an: 'c', s: 26, f: 'num' }); txt('2D 해석은 z = 0', 870, 164, { an: 'c', s: 17, col: GY }) });")

for f, R in E.items():
    s = io.open(f, encoding='utf8').read()
    for a, b in R:
        assert s.count(a) == 1, (f, s.count(a), a[:60])
        s = s.replace(a, b)
    io.open(f, 'w', encoding='utf8', newline='\n').write(s)
    r = subprocess.run(['node', '--check', f], capture_output=True, text=True)
    print(f, len(R), 'ok' if r.returncode == 0 else r.stderr[:300])
