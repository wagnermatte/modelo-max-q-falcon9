"""Max Q - modelagem com Cálculo I e validação com a telemetria da missão CRS-9."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

#Dados: telemetria da CRS-9 (1 amostra por segundo)
#Fonte: github.com/shahar603/Telemetry-Data (Shahar603, 2018), arquivo "SpaceX CRS-9/JSON/analysed.json".
#Valores extraídos da transmissão do lançamento: velocidade em relação ao solo,
#arredondada a 1 km/h, e altitude arredondada a 0,1 km nos arquivos brutos.
d = json.load(open("analysed.json"))
tT = np.array(d["time"])  #s
vT = np.array(d["velocity"])  #m/s (em relação ao solo)
hT = np.array(d["altitude"]) * 1000  # km -> m
vyT = np.array(d["velocity_y"])  #componente vertical (m/s)
jan = tT <= 150  #fase atmosférica

#Parâmetros
rho0, H = 1.225, 8500.0  # kg/m^3, m
t_ref = 67.0  #Max Q da CRS-9 na telemetria (s)
dt = 0.01
t = np.arange(0, 150 + dt / 2, dt)


def rho_exp(h):
    return rho0 * np.exp(-h / H)


def rho_isa(h):  #Atmosfera Padrão 1976 (0 a 20 km)
    T0, L, g, R = 288.15, 0.0065, 9.80665, 287.053
    T11 = T0 - L * 11000
    rho11 = rho0 * (T11 / T0) ** (g / (L * R) - 1)
    tropo = rho0 * (np.clip(T0 - L * h, 1, None) / T0) ** (g / (L * R) - 1)
    strato = rho11 * np.exp(-g * (h - 11000) / (R * T11))
    return np.where(h <= 11000, tropo, strato)


def H_loc(h):  #altura de escala local da Atmosfera Padrão: -rho / (drho/dh)
    T0, L, g, R = 288.15, 0.0065, 9.80665, 287.053
    T = np.where(h <= 11000, T0 - L * h, T0 - L * 11000)
    return np.where(h <= 11000, T / ((g / (L * R) - 1) * L), R * T / g)


#Modelos v = c t^n (subida vertical, h = c t^(n+1)/(n+1))
def perfil(c, n):
    v = c * t**n
    h = c * t ** (n + 1) / (n + 1)
    return v, h


#Modelo A (n = 1) e Modelo B (n = 2): c calibrado pelo instante t_ref
cA = 2 * 1 * H / t_ref**2
cB = 2 * 2 * H / t_ref**3
#Modelo C: n e c ajustados por mínimos quadrados a ln v = ln c + n ln t (5 a 90 s)
m = (tT >= 5) & (tT <= 90)
nC, lnc = np.polyfit(np.log(tT[m]), np.log(vT[m]), 1)
cC = np.exp(lnc)

modelos = {"A": (cA, 1.0), "B": (cB, 2.0), "C": (cC, nC)}
res = {}
for nome, (c, n) in modelos.items():
    v, h = perfil(c, n)
    q = 0.5 * rho_exp(h) * v**2
    i = np.argmax(q)
    dq = np.gradient(q, t)
    k = np.where((dq[:-1] > 0) & (dq[1:] <= 0))[0][0]
    res[nome] = dict(v=v, h=h, q=q, dq=dq, i=i)
    print(
        f"Modelo {nome}: c={c:.5f}  n={n:.4f}  t*={t[i]:.2f} s  h*={h[i]:.0f} m  "
        f"v*={v[i]:.1f} m/s  q*={q[i]/1e3:.2f} kPa  "
        f"troca de sinal em [{t[k]:.2f}; {t[k+1]:.2f}] s"
    )
    ts = (2 * n * H / c) ** (1 / (n + 1))
    print(
        f"   analítico: t*={ts:.2f} s  h*={2*n*H/(n+1):.0f} m  "
        f"v*={2*n*H/ts:.1f} m/s"
    )

#Telemetria: estimativa de referência de q, máximo e verificação da condição. q_ref = 1/2 rho_ISA(h) v^2: estimativa (velocidade em relação ao solo, sem vento), não medição.
qT = 0.5 * rho_isa(hT) * vT**2
iT = np.argmax(qT[jan])
aT = np.gradient(vT, tT)  # aceleração tangencial dv/dt
esq = vT * vyT  # v * v_vertical
dir_ = 2 * aT * H_loc(hT)  # 2 a H_loc
print(
    f"Referência estimada (Atm. Padrão): t*={tT[iT]:.0f} s  h*={hT[iT]:.0f} m  "
    f"v*={vT[iT]:.1f} m/s  "
    f"q*={qT[iT]/1e3:.2f} kPa"
)
for k in range(62, 73, 2):
    print(
        f"  t={tT[k]:.0f} s  v*vy={esq[k]:.0f}  2aH_loc={dir_[k]:.0f}  "
        f"a={aT[k]:.2f} m/s^2"
    )

#Gráficos
virgula = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))
cores = {"A": "#2E74B5", "B": "#8C6BB1", "C": "#1F3A5F"}
rot = {
    "A": "Modelo A (n = 1)",
    "B": "Modelo B (n = 2)",
    "C": f"Modelo C (n = {nC:.2f})".replace(".", ","),
}


def salvar(nome):
    ax = plt.gca()
    ax.xaxis.set_major_formatter(virgula)
    ax.yaxis.set_major_formatter(virgula)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(nome, dpi=200)
    plt.close()


plt.figure(figsize=(7, 3.6))
sel = tT <= 100
plt.plot(tT[sel], vT[sel], "o", ms=2.5, color="#C0392B", label="Telemetria CRS-9")
for nome in "ABC":
    s = t <= 100
    plt.plot(t[s], res[nome]["v"][s], color=cores[nome], lw=1.8, label=rot[nome])
plt.xlabel("Tempo t (s)")
plt.ylabel("Velocidade v (m/s)")
plt.legend()
salvar("fig/grafico1_velocidade.png")

plt.figure(figsize=(7, 3.8))
plt.plot(tT[jan], qT[jan] / 1e3, "o", ms=2.5, color="#C0392B", label="q estimado da telemetria (CRS-9)")
for nome in "ABC":
    r = res[nome]
    plt.plot(t, r["q"] / 1e3, color=cores[nome], lw=1.8, label=rot[nome])
    plt.scatter([t[r["i"]]], [r["q"][r["i"]] / 1e3], color=cores[nome], zorder=5, s=18)
plt.axvline(67, color="#C0392B", ls=":", lw=1)
plt.xlabel("Tempo t (s)")
plt.ylabel("Pressão dinâmica q (kPa)")
plt.legend()
salvar("fig/grafico2_pressao_dinamica.png")

plt.figure(figsize=(7, 3.4))
plt.plot(t, res["C"]["dq"] / 1e3, color=cores["C"], lw=2, label="Modelo C")
plt.plot(
    tT[jan],
    np.gradient(qT, tT)[jan] / 1e3,
    "o",
    ms=2.5,
    color="#C0392B",
    label="Derivada de q estimado (telemetria)",
)
plt.axhline(0, color="black", lw=0.8)
plt.axvline(t[res["C"]["i"]], color=cores["C"], ls=":", lw=1.2)
plt.xlabel("Tempo t (s)")
plt.ylabel("dq/dt (kPa/s)")
plt.legend()
salvar("fig/grafico4_derivada.png")


plt.figure(figsize=(7, 3.6))
s = (tT >= 40) & (tT <= 90)
t11 = tT[np.argmax(hT > 11000)]  #instante em que o veículo passa pela tropopausa (11 km)
plt.plot(tT[s], esq[s] / 1e3, color="#1F3A5F", lw=2, label="v · v_vert")
plt.plot(tT[s], dir_[s] / 1e3, color="#C0392B", lw=2, ls="--", marker="o", ms=2.5,
         label="2 · a · H_loc (a por diferenças centrais)")
plt.axvline(66.3, color="black", ls=":", lw=1)
plt.text(65.9, 140, "cruzamento\n≈ 66,3 s", fontsize=8, ha="right")
plt.axvspan(t11 - 1, t11, color="#d9d9d9", alpha=0.7, lw=0)
plt.text(t11 + 0.6, 40, "tropopausa (11 km):\nH_loc passa de 7,9 km\npara 6,3 km", fontsize=8)
plt.text(48.5, 150, "início da redução\nde empuxo", fontsize=8, ha="center")
plt.text(86.5, 118, "fim da redução\nde empuxo", fontsize=8, ha="center")
plt.xlabel("Tempo t (s)")
plt.ylabel("10³ m²/s²")
plt.legend(loc="upper left", fontsize=8)
salvar("fig/grafico3_condicao.png")

#Qualidade do ajuste do Modelo C
pred = cC * tT[m] ** nC
R2 = 1 - np.sum((vT[m] - pred) ** 2) / np.sum((vT[m] - vT[m].mean()) ** 2)
erro = np.abs(pred - vT[m]) / vT[m] * 100
print(f"Ajuste do Modelo C (5 a 90 s): R2={R2:.4f}  erro medio={erro.mean():.1f}%  erro max={erro.max():.1f}%")

#Desvios ao longo da trajetória (Tabela 6) - Compara cada modelo com a telemetria a cada segundo, de 20 s a 90 s.
#Densidade de referência: Atmosfera Padrão na altitude registrada (não há densidade medida).
w = (tT >= 20) & (tT <= 90)
print("Tabela 6 - desvios ao longo da trajetória (20 a 90 s): médio |e| / máximo")
for nome, (c, n) in modelos.items():
    vm = c * tT**n
    hm = c * tT ** (n + 1) / (n + 1)
    rm = rho_exp(hm)
    qm = 0.5 * rm * vm**2
    linha = []
    for rot_g, mod, refv in (("h", hm, hT), ("v", vm, vT), ("rho", rm, rho_isa(hT)), ("q", qm, qT)):
        e = 100 * (mod[w] - refv[w]) / refv[w]
        k = np.argmax(np.abs(e))
        linha.append(f"{rot_g}: {np.mean(np.abs(e)):.1f}% / {e[k]:+.1f}% (t={tT[w][k]:.0f} s)")
    print(f"  Modelo {nome}: " + " | ".join(linha))

#Ruído da derivada numérica dos dados e salto na tropopausa (discussão do Gráfico 3)
sel = (tT >= 30) & (tT <= 100)
print(f"Variação típica de a entre amostras (30 a 100 s): {np.std(np.diff(aT[sel])):.2f} m/s^2")
k11 = np.argmax(hT > 11000)
print(f"Tropopausa em t={tT[k11]:.0f} s: H_loc {H_loc(hT[k11-1]):.0f} m -> {H_loc(hT[k11]):.0f} m; "
      f"2aH_loc {dir_[k11-1]:.0f} -> {dir_[k11]:.0f}")

#Sensibilidade (Tabelas 8 e 9 e Gráfico 5)
ref = dict(h=hT[iT], v=vT[iT], q=qT[iT])


def max_q(c, n, Hs=H, dens="exp", passo=dt):
    tt = np.arange(0, 150 + passo / 2, passo)
    v = c * tt**n
    h = c * tt ** (n + 1) / (n + 1)
    rho = rho0 * np.exp(-h / Hs) if dens == "exp" else rho_isa(h)
    q = 0.5 * rho * v**2
    i = np.argmax(q)
    return tt[i], h[i], v[i], q[i]


def erros(h, v, q):
    return [100 * (x - ref[k]) / ref[k] for k, x in (("h", h), ("v", v), ("q", q))]


print("Passo de tempo (Modelo C):",
      [round(float(max_q(cC, nC, passo=p)[0]), 3) for p in (1, 0.1, 0.01, 0.001)])
cenarios = []
print("Tabela 8 - janela de ajuste (H = 8,5 km)")
for j0, j1 in [(5, 60), (5, 90), (20, 100), (5, 120)]:
    mj = (tT >= j0) & (tT <= j1)
    nj, lcj = np.polyfit(np.log(tT[mj]), np.log(vT[mj]), 1)
    cj = np.exp(lcj)
    pj = cj * tT[mj] ** nj
    R2j = 1 - np.sum((vT[mj] - pj) ** 2) / np.sum((vT[mj] - vT[mj].mean()) ** 2)
    ts, hs, vs, qs = max_q(cj, nj)
    e = erros(hs, vs, qs)
    cenarios.append((f"{j0}–{j1} s", ts, e))
    print(f"  {j0:>3} a {j1:<3} s: n={nj:.3f} R2={R2j:.3f} t*={ts:.2f} s "
          f"erros h/v/q = {e[0]:+.1f}% {e[1]:+.1f}% {e[2]:+.1f}%")
print("Tabela 9 - representação da atmosfera (janela de 5 a 90 s)")
for rot_atm, Hs, dens in [("H = 8,0 km", 8000, "exp"), ("H = 8,2 km", 8200, "exp"),
                          ("H = 8,5 km", 8500, "exp"), ("H = 8,8 km", 8800, "exp"),
                          ("Atm. Padrão 1976", H, "isa")]:
    ts, hs, vs, qs = max_q(cC, nC, Hs, dens)
    e = erros(hs, vs, qs)
    cenarios.append((rot_atm, ts, e))
    print(f"  {rot_atm:<16}: t*={ts:.2f} s h*={hs:.0f} m v*={vs:.1f} m/s q*={qs/1e3:.2f} kPa "
          f"erros h/v/q = {e[0]:+.1f}% {e[1]:+.1f}% {e[2]:+.1f}%")

x = np.arange(len(cenarios))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
a1.axhspan(66, 68, color="#cfd8e3", label="Intervalo das referências (66 a 68 s)")
a1.plot(x, [c[1] for c in cenarios], "o", color="#1F3A5F", label="t* previsto")
a1.set_ylabel("Instante do Max Q (s)")
a1.legend(loc="upper left")
a2.axhspan(-5, 5, color="#e6e6e6", label="Tolerância de ±5%")
for k, (nome_g, cor) in enumerate([("h*", "#2E74B5"), ("v*", "#8C6BB1"), ("q*", "#1F3A5F")]):
    a2.bar(x + (k - 1) * 0.25, [c[2][k] for c in cenarios], 0.25, color=cor, label=nome_g)
a2.axhline(0, color="black", lw=0.6)
a2.set_ylabel("Erro relativo à referência (%)")
a2.set_xticks(x)
a2.set_xticklabels([c[0] for c in cenarios], fontsize=8)
a2.legend(loc="upper left", ncol=4)
for ax in (a1, a2):
    ax.axvline(3.5, color="gray", ls=":", lw=0.8)
salvar("fig/grafico5_sensibilidade.png")