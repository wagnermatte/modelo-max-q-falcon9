"""Max Q - modelagem com Cálculo 1 e validação com a telemetria da missão CRS-9."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# ---------------- Dados: telemetria da CRS-9 (1 amostra por segundo) ----------------
# Fonte: github.com/shahar603/Telemetry-Data, pasta "SpaceX CRS-9/JSON/analysed.json"
d = json.load(open("analysed.json"))
tT = np.array(d["time"])  # s
vT = np.array(d["velocity"])  # m/s (em relação ao solo)
hT = np.array(d["altitude"]) * 1000  # km -> m
vyT = np.array(d["velocity_y"])  # componente vertical (m/s)
jan = tT <= 150  # fase atmosférica

# ---------------- Parâmetros ----------------
rho0, H = 1.225, 8500.0  # kg/m^3, m
t_ref = 67.0  # Max Q da CRS-9 na telemetria (s)
dt = 0.01
t = np.arange(0, 150 + dt / 2, dt)


def rho_exp(h):
    return rho0 * np.exp(-h / H)


def rho_isa(h):  # Atmosfera Padrão 1976 (0 a 20 km)
    T0, L, g, R = 288.15, 0.0065, 9.80665, 287.053
    T11 = T0 - L * 11000
    rho11 = rho0 * (T11 / T0) ** (g / (L * R) - 1)
    tropo = rho0 * (np.clip(T0 - L * h, 1, None) / T0) ** (g / (L * R) - 1)
    strato = rho11 * np.exp(-g * (h - 11000) / (R * T11))
    return np.where(h <= 11000, tropo, strato)


def H_loc(h):  # altura de escala local da Atmosfera Padrão: -rho / (drho/dh)
    T0, L, g, R = 288.15, 0.0065, 9.80665, 287.053
    T = np.where(h <= 11000, T0 - L * h, T0 - L * 11000)
    return np.where(h <= 11000, T / ((g / (L * R) - 1) * L), R * T / g)


# -------- Modelos v = c t^n (subida vertical, h = c t^(n+1)/(n+1)) --------
def perfil(c, n):
    v = c * t**n
    h = c * t ** (n + 1) / (n + 1)
    return v, h


# Modelo A (n = 1) e Modelo B (n = 2): c calibrado pelo instante t_ref
cA = 2 * 1 * H / t_ref**2
cB = 2 * 2 * H / t_ref**3
# Modelo C: n e c ajustados por mínimos quadrados a ln v = ln c + n ln t (5 a 90 s)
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

# -------- Telemetria: q(t), máximo e verificação da condição --------
qT = 0.5 * rho_isa(hT) * vT**2
iT = np.argmax(qT[jan])
aT = np.gradient(vT, tT)  # aceleração tangencial dv/dt
esq = vT * vyT  # v * v_vertical
dir_ = 2 * aT * H_loc(hT)  # 2 a H_loc
print(
    f"Telemetria (Atm. Padrão): t*={tT[iT]:.0f} s  h*={hT[iT]:.0f} m  "
    f"v*={vT[iT]:.1f} m/s  "
    f"q*={qT[iT]/1e3:.2f} kPa"
)
for k in range(62, 73, 2):
    print(
        f"  t={tT[k]:.0f} s  v*vy={esq[k]:.0f}  2aH_loc={dir_[k]:.0f}  "
        f"a={aT[k]:.2f} m/s^2"
    )

# ---------------- Gráficos ----------------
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
plt.plot(tT[jan], qT[jan] / 1e3, "o", ms=2.5, color="#C0392B", label="Telemetria CRS-9")
for nome in "ABC":
    r = res[nome]
    plt.plot(t, r["q"] / 1e3, color=cores[nome], lw=1.8, label=rot[nome])
    plt.scatter([t[r["i"]]], [r["q"][r["i"]] / 1e3], color=cores[nome], zorder=5, s=18)
plt.axvline(67, color="#C0392B", ls=":", lw=1)
plt.xlabel("Tempo t (s)")
plt.ylabel("Pressão dinâmica q (kPa)")
plt.legend()
salvar("fig/grafico3_pressao_dinamica.png")

plt.figure(figsize=(7, 3.4))
plt.plot(t, res["C"]["dq"] / 1e3, color=cores["C"], lw=2, label="Modelo C")
plt.plot(
    tT[jan],
    np.gradient(qT, tT)[jan] / 1e3,
    "o",
    ms=2.5,
    color="#C0392B",
    label="Telemetria CRS-9",
)
plt.axhline(0, color="black", lw=0.8)
plt.axvline(t[res["C"]["i"]], color=cores["C"], ls=":", lw=1.2)
plt.xlabel("Tempo t (s)")
plt.ylabel("dq/dt (kPa/s)")
plt.legend()
salvar("fig/grafico4_derivada.png")

plt.figure(figsize=(7, 3.4))
s = (tT >= 40) & (tT <= 90)
plt.plot(tT[s], esq[s] / 1e3, color="#1F3A5F", lw=2, label="v · v_vert")
plt.plot(tT[s], dir_[s] / 1e3, color="#C0392B", lw=2, ls="--", label="2 · a · H_loc")
plt.axvline(67, color="black", ls=":", lw=1)
plt.xlabel("Tempo t (s)")
plt.ylabel("10³ m²/s²")
plt.legend()
salvar("fig/grafico2_condicao.png")