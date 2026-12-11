"""
Antenna Theory Course - Report simulations
Yehia Said Gewily (21010705), Alexandria University, Dec. 2026

Part A : Loop antennas and their applications
Part B : Radiation resistance, directivity and normalized pattern of a
         thin dipole for different lengths L
Part C : H-plane sectoral horn and pyramidal horn

Run:  python antenna_sims.py      (needs numpy, scipy, matplotlib)
Output: figs/*.png  and  results.json  (all numbers quoted in the report)
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import j1, jv, fresnel, sici
from scipy.integrate import quad
from scipy.optimize import brentq

# --------------------------------------------------------------- constants
ETA = 120 * np.pi            # free-space impedance (textbook value 120*pi)
MU0 = 4e-7 * np.pi
C0 = 3e8
SIGMA_CU = 5.7e7             # copper conductivity [S/m]

FIG = "figs"
os.makedirs(FIG, exist_ok=True)
R = {}                       # every number used in the report

# --------------------------------------------------------------- plot style
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DASH = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1)),
        (0, (1, 1)), (0, (6, 2))]
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "axes.grid": True, "grid.color": "#dddddd",
    "grid.linewidth": 0.6, "axes.edgecolor": "#666666",
    "axes.prop_cycle": matplotlib.cycler(color=SERIES),
    "lines.linewidth": 1.6, "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


def db(x, floor=-60):
    x = np.abs(x)
    return np.maximum(20 * np.log10(x / x.max() + 1e-300), floor)


def tidy_polar(ax, rt=(0.5, 1.0)):
    """Clean polar axis for small multiples: 4 angle labels, zero at top."""
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetagrids([0, 90, 180, 270], fontsize=6)
    ax.set_rticks(list(rt))
    ax.tick_params(labelsize=6)


def polar_cut(ax, theta, pattern_db, label, color, ls="-", floor=-40):
    """Plot a dB pattern on a polar axis with the floor at the centre."""
    r = np.clip(pattern_db, floor, 0) - floor
    ax.plot(theta, r, color=color, ls=ls, label=label, lw=1.5)
    ax.set_rlim(0, -floor)
    ticks = np.arange(0, -floor + 1, 10)
    ax.set_rticks(ticks)
    ax.set_yticklabels([f"{t + floor:.0f}" for t in ticks], fontsize=6)


# =========================================================================
# PART A - LOOP ANTENNAS
# =========================================================================
def loop_small_Rr(C_over_lam, N=1, mu_r_eff=1.0):
    """Small loop radiation resistance: Rr = 20 pi^2 (C/lambda)^4 N^2 (mu_ce/mu0)^2."""
    return 20 * np.pi**2 * C_over_lam**4 * N**2 * mu_r_eff**2


def loop_ohmic(a, b, f, N=1):
    """High-frequency ohmic resistance of an N-turn loop (no proximity effect)."""
    Rs = np.sqrt(np.pi * f * MU0 / SIGMA_CU)
    return N * (a / b) * Rs


def loop_uniform_pattern(ka, theta):
    """Constant-current circular loop: E_phi ~ J1(ka sin(theta))."""
    return np.abs(j1(ka * np.sin(theta)))


def loop_uniform_Rr(ka):
    """Rr = eta (pi/2) ka * integral_0^{2ka} J2(y) dy   (Balanis eq. 5-63a)."""
    val, _ = quad(lambda y: jv(2, y), 0, 2 * ka, limit=400)
    return ETA * (np.pi / 2) * ka * val


def loop_uniform_D0(ka):
    th = np.linspace(1e-6, np.pi - 1e-6, 20001)
    U = j1(ka * np.sin(th))**2
    Umax = U.max()
    Prad = 2 * np.pi * np.trapezoid(U * np.sin(th), th)
    return 4 * np.pi * Umax / Prad


def part_A():
    # --- A1 : radiation resistance of small loops (turns & ferrite core)
    Cl = np.logspace(-3, np.log10(0.3), 300)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    cases = [(1, 1, "$N=1$, air core"),
             (10, 1, "$N=10$, air core"),
             (1, 100, r"$N=1$, ferrite $\mu_{ce}=100\mu_0$"),
             (10, 100, r"$N=10$, ferrite $\mu_{ce}=100\mu_0$")]
    for i, (N, mu, lab) in enumerate(cases):
        ax.loglog(Cl, loop_small_Rr(Cl, N, mu), color=SERIES[i], ls=DASH[i], label=lab)
    ax.axhline(1, color="#999999", lw=0.8)
    ax.set_xlabel(r"Loop circumference $C/\lambda$")
    ax.set_ylabel(r"$R_r$  [$\Omega$]")
    ax.set_title("Small loop: radiation resistance")
    ax.legend(frameon=False)
    save(fig, "A1_small_loop_Rr.png")

    # --- A2 : radiation efficiency of a receiving loop at broadcast/HF/VHF
    b = 0.5e-3                                # 1 mm diameter copper wire
    radii = np.logspace(-2, 0, 300)          # 1 cm .. 1 m
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    eff_table = []
    for i, (f, lab) in enumerate([(1e6, "1 MHz (AM)"), (10e6, "10 MHz (HF)"),
                                  (100e6, "100 MHz (VHF)")]):
        lam = C0 / f
        Rr = loop_small_Rr(2 * np.pi * radii / lam)
        Rl = loop_ohmic(radii, b, f)
        e = Rr / (Rr + Rl)
        ok = 2 * np.pi * radii / lam <= 0.3
        ax.loglog(radii[ok] * 100, 100 * e[ok], color=SERIES[i], ls=DASH[i], label=lab)
    # Balanis Example 5.2 check: f=100 MHz, a=lambda/25, b=1e-4 lambda
    lam = 3.0
    a = lam / 25
    bb = 1e-4 * lam
    Rr = loop_small_Rr(2 * np.pi * a / lam)
    Rl = loop_ohmic(a, bb, 100e6)
    R["A_example"] = dict(Rr=Rr, Rl=Rl, eff=Rr / (Rr + Rl))
    ax.set_xlabel("Loop radius $a$ [cm]  (single turn, 1 mm copper wire)")
    ax.set_ylabel(r"Radiation efficiency $e_{cd}$ [%]")
    ax.set_title(r"Small loop efficiency (curves stop at $C=0.3\lambda$)")
    ax.set_ylim(1e-6, 100)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "A2_loop_efficiency.png")

    # AM ferrite-rod receiver numbers (1 MHz, a = 0.5 cm, N=60, mu_ce = 150)
    f = 1e6
    lam = C0 / f
    a_r = 0.5e-2
    N = 60
    Rr_air = loop_small_Rr(2 * np.pi * a_r / lam, N)
    Rr_fer = loop_small_Rr(2 * np.pi * a_r / lam, N, 150)
    Rl = loop_ohmic(a_r, 0.1e-3, f, N)
    R["A_ferrite"] = dict(Rr_air=Rr_air, Rr_fer=Rr_fer, Rl=Rl,
                          e_air=Rr_air / (Rr_air + Rl), e_fer=Rr_fer / (Rr_fer + Rl))

    # --- A3 : direction finding - loop figure-eight and loop+sense cardioid
    phi = np.linspace(0, 2 * np.pi, 721)
    loop = np.cos(phi)                     # vertical loop, azimuth response
    cardioid = 1 + np.cos(phi)             # loop + omni sense antenna (equal, in phase)
    fig, axs = plt.subplots(1, 2, subplot_kw=dict(projection="polar"), figsize=(6.4, 3.2))
    for ax, pat, t in [(axs[0], np.abs(loop), "Loop alone (figure-eight)"),
                       (axs[1], cardioid / 2, "Loop + sense antenna (cardioid)")]:
        ax.plot(phi, pat, color=SERIES[0], lw=1.6)
        ax.set_title(t, fontsize=9, pad=12)
        tidy_polar(ax)
    fig.subplots_adjust(wspace=0.45)
    axs[0].annotate("sharp null\n(bearing)", xy=(np.pi / 2, 0.02), xytext=(np.pi / 2.6, 0.9),
                    fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.7))
    axs[1].annotate("single null\n(no 180$^\\circ$ ambiguity)", xy=(np.pi, 0.02),
                    xytext=(np.pi * 0.8, 0.85), fontsize=7,
                    arrowprops=dict(arrowstyle="->", lw=0.7))
    save(fig, "A3_direction_finding.png")
    # null sharpness: 1 deg off the null of figure-eight vs 1 deg off the peak
    R["A_DF"] = dict(null_1deg_dB=20 * np.log10(np.abs(np.cos(np.radians(91)))),
                     peak_1deg_dB=20 * np.log10(np.cos(np.radians(1))))

    # --- A4 : RFID / NFC inductive coupling (on-axis field of a reader coil)
    z = np.linspace(0.01, 0.30, 400)                 # tag distance [m]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for i, a in enumerate([0.02, 0.05, 0.10, 0.20]):
        H = a**2 / (2 * (a**2 + z**2)**1.5)          # per unit N*I  [A/m per A]
        ax.semilogy(z * 100, H, color=SERIES[i], ls=DASH[i], label=f"$a$ = {a*100:.0f} cm")
    ax.set_xlabel("Tag distance on the axis $z$ [cm]")
    ax.set_ylabel(r"$H_z/(NI)$  [m$^{-1}$]")
    ax.set_title("13.56 MHz RFID/NFC reader coil: on-axis field")
    ax.legend(frameon=False)
    save(fig, "A4_rfid_coupling.png")
    lam_nfc = C0 / 13.56e6
    R["A_nfc"] = dict(lam=lam_nfc, near_field_limit=lam_nfc / (2 * np.pi))

    # --- A5 : constant-current loop - patterns, Rr and D0 versus circumference
    th = np.linspace(0, 2 * np.pi, 1441)
    Cvals = [0.1, 0.5, 1.0, 1.5, 3.0, 5.0]
    fig, axs = plt.subplots(2, 3, subplot_kw=dict(projection="polar"), figsize=(7.0, 5.2))
    for i, (ax, Cl_) in enumerate(zip(axs.flat, Cvals)):
        pat = loop_uniform_pattern(Cl_, th)   # ka = 2*pi*a/lambda = C/lambda
        ax.set_title(f"$C={Cl_}\\lambda$", fontsize=9, pad=10)
        ax.plot(th, pat / pat.max(), color=SERIES[0], lw=1.4)
        tidy_polar(ax)
    fig.subplots_adjust(wspace=0.5, hspace=0.55)
    save(fig, "A5_loop_patterns.png")

    Cl = np.linspace(0.02, 6, 400)
    Rr = np.array([loop_uniform_Rr(c) for c in Cl])    # ka = C/lambda (2*pi*a/lambda)
    D0 = np.array([loop_uniform_D0(c) for c in Cl])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
    axs[0].semilogy(Cl, Rr, color=SERIES[0], label="exact (uniform current)")
    small = Cl < 0.6
    axs[0].semilogy(Cl[small], loop_small_Rr(Cl[small]), color=SERIES[1], ls="--",
                    label=r"small loop $20\pi^2(C/\lambda)^4$")
    big = Cl > 1.5
    axs[0].semilogy(Cl[big], 60 * np.pi**2 * Cl[big], color=SERIES[2], ls="-.",
                    label=r"large loop $60\pi^2 C/\lambda$")
    axs[0].set_xlabel(r"$C/\lambda$")
    axs[0].set_ylabel(r"$R_r$ [$\Omega$]")
    axs[0].set_title("Radiation resistance")
    axs[0].legend(frameon=False, fontsize=7)
    axs[1].plot(Cl, D0, color=SERIES[0], label="exact")
    big3 = Cl > 3
    axs[1].plot(Cl[big3], 0.682 * Cl[big3], color=SERIES[2], ls="-.",
                label=r"large loop $0.682\,C/\lambda$")
    axs[1].axhline(1.5, color=SERIES[1], ls="--", lw=1, label="small loop 1.5")
    axs[1].set_xlabel(r"$C/\lambda$")
    axs[1].set_ylabel(r"$D_0$ (linear)")
    axs[1].set_title("Directivity")
    axs[1].legend(frameon=False, fontsize=7)
    save(fig, "A6_loop_Rr_D0.png")
    R["A_loop_table"] = [dict(C=c, Rr=loop_uniform_Rr(c), D0=loop_uniform_D0(c))
                         for c in [0.1, 0.5, 1.0, 1.5, 3.0, 5.0]]
    return dict(Cl=Cl.tolist(), Rr=Rr.tolist(), D0=D0.tolist())


# =========================================================================
# PART B - DIPOLE OF LENGTH L
# =========================================================================
def dipole_F(theta, L):
    """Normalised field factor of a thin centre-fed dipole with sinusoidal current.
    L in wavelengths. F = [cos(kL/2 cos th) - cos(kL/2)] / sin th"""
    kl2 = np.pi * L
    s = np.sin(theta)
    s = np.where(np.abs(s) < 1e-9, 1e-9, s)
    return (np.cos(kl2 * np.cos(theta)) - np.cos(kl2)) / s


def dipole_Rr_closed(L):
    """Balanis eq. (4-70) / (4-79): Rr referred to the current MAXIMUM."""
    kl = 2 * np.pi * L
    Ci = lambda x: sici(x)[1]
    Si = lambda x: sici(x)[0]
    g = 0.5772156649
    return ETA / (2 * np.pi) * (
        g + np.log(kl) - Ci(kl)
        + 0.5 * np.sin(kl) * (Si(2 * kl) - 2 * Si(kl))
        + 0.5 * np.cos(kl) * (g + np.log(kl / 2) + Ci(2 * kl) - 2 * Ci(kl)))


def dipole_numeric(L, n=40001):
    th = np.linspace(1e-6, np.pi - 1e-6, n)
    F2 = dipole_F(th, L)**2
    # U = eta |I0|^2/(8 pi^2) F^2 ; Prad = 2 pi int U sin th d th
    integral = np.trapezoid(F2 * np.sin(th), th)
    Rr = ETA / (2 * np.pi) * integral            # = 2 Prad/|I0|^2
    D0 = 2 * F2.max() / integral                 # 4 pi Umax/Prad
    Fn = np.sqrt(F2 / F2.max())
    # HPBW of the major lobe
    i0 = np.argmax(F2)
    lo = i0
    while lo > 0 and Fn[lo] >= np.sqrt(0.5):
        lo -= 1
    hi = i0
    while hi < n - 1 and Fn[hi] >= np.sqrt(0.5):
        hi += 1
    hpbw = np.degrees(th[hi] - th[lo])
    if abs(np.degrees(th[i0]) - 90) > 1:           # two symmetric major lobes
        pass
    sinkl2 = np.sin(np.pi * L)**2
    Rin = Rr / sinkl2 if sinkl2 > 1e-6 else np.inf
    return dict(L=L, Rr=Rr, Rin=Rin, D0=D0, D0_dBi=10 * np.log10(D0),
                theta_max=np.degrees(th[i0]), HPBW=hpbw)


def part_B():
    Ls = [0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    table = []
    for L in Ls:
        d = dipole_numeric(L)
        d["Rr_closed"] = dipole_Rr_closed(L)
        table.append(d)
    R["B_table"] = table

    # patterns (polar, linear) - full 360 deg elevation cut
    th = np.linspace(0, 2 * np.pi, 1441)
    fig, axs = plt.subplots(2, 4, subplot_kw=dict(projection="polar"), figsize=(8.8, 4.9))
    for i, (ax, L) in enumerate(zip(axs.flat, Ls)):
        F = np.abs(dipole_F(th, L))
        ax.plot(th, F / F.max(), color=SERIES[0], lw=1.3)
        tidy_polar(ax)
        ax.set_title(f"$L={L}\\lambda$", fontsize=9, pad=10)
    fig.subplots_adjust(wspace=0.5, hspace=0.55)
    save(fig, "B1_dipole_patterns_polar.png")

    # rectangular dB overlay
    thd = np.linspace(0.1, 179.9, 1799)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, L in enumerate([0.5, 1.0, 1.25, 1.5, 2.0]):
        F = dipole_F(np.radians(thd), L)
        ax.plot(thd, db(F, -40), color=SERIES[i], ls=DASH[i], label=f"$L={L}\\lambda$")
    ax.set_xlim(0, 180)
    ax.set_ylim(-40, 2)
    ax.set_xticks(range(0, 181, 30))
    ax.set_xlabel(r"$\theta$ [deg]")
    ax.set_ylabel("Normalized pattern [dB]")
    ax.set_title("Dipole patterns in dB: lobes split once $L>1.25\\lambda$")
    ax.legend(frameon=False, ncol=5, loc="lower center", fontsize=7)
    save(fig, "B2_dipole_patterns_dB.png")

    # Rr, Rin, D0 vs L
    Lc = np.linspace(0.02, 3.0, 600)
    num = [dipole_numeric(L, 8001) for L in Lc]
    Rr = np.array([d["Rr"] for d in num])
    Rin = np.array([d["Rin"] for d in num])
    D0 = np.array([d["D0"] for d in num])
    Rr_cf = dipole_Rr_closed(Lc)

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(Lc, Rr, color=SERIES[0], label=r"$R_r$ (at current maximum)")
    ax.plot(Lc[::25], Rr_cf[::25], "o", ms=4, mfc="none", color=SERIES[0],
            label="closed form, Si/Ci (check)")
    Rin_plot = np.where(Rin < 2e3, Rin, np.nan)
    ax.plot(Lc, Rin_plot, color=SERIES[1], ls="--", label=r"$R_{in}=R_r/\sin^2(kL/2)$")
    ax.set_yscale("log")
    ax.set_ylim(0.1, 2000)
    ax.set_xlabel(r"Dipole length $L/\lambda$")
    ax.set_ylabel(r"Resistance [$\Omega$]")
    ax.set_title("Radiation and input resistance versus length")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "B3_dipole_Rr_Rin.png")

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(Lc, 10 * np.log10(D0), color=SERIES[0])
    ib = np.argmax(D0[Lc < 1.6])
    ax.plot(Lc[ib], 10 * np.log10(D0[ib]), "o", color=SERIES[0], ms=6)
    ax.annotate(f"max {10*np.log10(D0[ib]):.2f} dBi\nat $L={Lc[ib]:.2f}\\lambda$",
                xy=(Lc[ib], 10 * np.log10(D0[ib])), xytext=(Lc[ib] + 0.25, 4.6), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.set_xlabel(r"Dipole length $L/\lambda$")
    ax.set_ylabel("$D_0$ [dBi]")
    ax.set_title("Maximum directivity versus length")
    save(fig, "B4_dipole_D0.png")
    R["B_Dmax"] = dict(L=float(Lc[ib]), D0=float(D0[ib]), D0_dBi=float(10 * np.log10(D0[ib])))

    # 3-D patterns for three lengths
    fig = plt.figure(figsize=(7.5, 2.8))
    TH, PH = np.meshgrid(np.linspace(1e-3, np.pi - 1e-3, 121), np.linspace(0, 2 * np.pi, 121))
    for i, L in enumerate([0.5, 1.25, 2.0]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        F = np.abs(dipole_F(TH, L))
        F = F / F.max()
        X, Y, Z = F * np.sin(TH) * np.cos(PH), F * np.sin(TH) * np.sin(PH), F * np.cos(TH)
        ax.plot_surface(X, Y, Z, color="#5b9be6", rstride=2, cstride=2,
                        linewidth=0, antialiased=True, shade=True)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlim(-0.8, 0.8); ax.set_ylim(-0.8, 0.8); ax.set_zlim(-0.8, 0.8)
        ax.view_init(elev=18, azim=35)
        ax.set_axis_off()
        ax.set_title(f"$L={L}\\lambda$", fontsize=9)
    save(fig, "B5_dipole_3D.png")
    return dict(L=Lc.tolist(), Rr=Rr.tolist(), Rin=np.where(Rin < 1e4, Rin, None).tolist(),
                D0dB=(10 * np.log10(D0)).tolist())


# =========================================================================
# PART C - HORN ANTENNAS
# =========================================================================
def CS(x):
    """Fresnel integrals C(x), S(x) with Balanis' definition."""
    S, C = fresnel(x)
    return C, S


def DH_sectoral(a1, b, rho2, lam):
    """Directivity of an H-plane sectoral horn, Balanis eq. (13-41)."""
    u = (np.sqrt(lam * rho2) / a1 + a1 / np.sqrt(lam * rho2)) / np.sqrt(2)
    v = (np.sqrt(lam * rho2) / a1 - a1 / np.sqrt(lam * rho2)) / np.sqrt(2)
    Cu, Su = CS(u)
    Cv, Sv = CS(v)
    return 4 * np.pi * b * rho2 / (a1 * lam) * ((Cu - Cv)**2 + (Su - Sv)**2)


def DE_sectoral(b1, a, rho1, lam):
    """Directivity of an E-plane sectoral horn, Balanis eq. (13-19)."""
    q = b1 / np.sqrt(2 * lam * rho1)
    Cq, Sq = CS(q)
    return 64 * a * rho1 / (np.pi * lam * b1) * (Cq**2 + Sq**2)


def DP_pyramidal(a, b, a1, b1, rho1, rho2, lam):
    """Balanis eq. (13-52): D_P = pi lam^2/(32 a b) D_E D_H."""
    return np.pi * lam**2 / (32 * a * b) * DE_sectoral(b1, a, rho1, lam) * DH_sectoral(a1, b, rho2, lam)


# ---- aperture integration (Huygens' source, y-polarized aperture)
GL_X, GL_W = np.polynomial.legendre.leggauss(400)


def Ix(kx, a1, rho2, k):
    """H-plane aperture integral: int cos(pi x/a1) exp(-j k x^2/2rho2) exp(j kx x) dx."""
    x = GL_X * a1 / 2
    w = GL_W * a1 / 2
    amp = np.cos(np.pi * x / a1)
    ph = np.exp(-1j * k * x**2 / (2 * rho2)) if np.isfinite(rho2) else 1.0
    return (amp * ph * w) @ np.exp(1j * np.outer(x, kx))


def Iy(ky, b1, rho1, k):
    """E-plane aperture integral: int exp(-j k y^2/2rho1) exp(j ky y) dy (uniform)."""
    y = GL_X * b1 / 2
    w = GL_W * b1 / 2
    ph = np.exp(-1j * k * y**2 / (2 * rho1)) if np.isfinite(rho1) else 1.0
    return (ph * w) @ np.exp(1j * np.outer(y, ky))


def horn_cuts(a1, b1, rho1, rho2, lam, theta):
    """E-plane (phi=90) and H-plane (phi=0) patterns incl. (1+cos th)/2 obliquity."""
    k = 2 * np.pi / lam
    kt = k * np.sin(theta)
    ob = (1 + np.cos(theta)) / 2
    H = ob * Ix(kt, a1, rho2, k) * Iy(np.zeros(1), b1, rho1, k)
    E = ob * Ix(np.zeros(1), a1, rho2, k) * Iy(kt, b1, rho1, k)
    return E, H


def H_plane_closed_form(a1, rho2, lam, theta):
    """Balanis eq. (13-31) H-plane field (phi=0) of the H-plane sectoral horn."""
    k = 2 * np.pi / lam
    out = []
    for th in np.atleast_1d(theta):
        kxp = k * np.sin(th) + np.pi / a1
        kxpp = k * np.sin(th) - np.pi / a1
        s = np.sqrt(1 / (np.pi * k * rho2))
        t1p, t2p = s * (-k * a1 / 2 - kxp * rho2), s * (k * a1 / 2 - kxp * rho2)
        t1pp, t2pp = s * (-k * a1 / 2 - kxpp * rho2), s * (k * a1 / 2 - kxpp * rho2)
        f1, f2 = kxp**2 * rho2 / (2 * k), kxpp**2 * rho2 / (2 * k)
        C1, S1 = CS(t1p)
        C2, S2 = CS(t2p)
        C3, S3 = CS(t1pp)
        C4, S4 = CS(t2pp)
        I2 = np.exp(1j * f1) * ((C2 - C1) - 1j * (S2 - S1)) + \
            np.exp(1j * f2) * ((C4 - C3) - 1j * (S4 - S3))
        out.append((1 + np.cos(th)) * I2)
    return np.array(out)


def aperture_directivity(a1, b1, rho1, rho2, lam):
    """D = 4 pi |int E dA|^2 / (lam^2 int |E|^2 dA)   (broadside, Huygens aperture)."""
    k = 2 * np.pi / lam
    num = np.abs(Ix(np.zeros(1), a1, rho2, k)[0] * Iy(np.zeros(1), b1, rho1, k)[0])**2
    den = (a1 / 2) * b1          # int cos^2 over x times b1
    return 4 * np.pi * num / (lam**2 * den)


def hpbw(theta_deg, patt):
    p = np.abs(patt) / np.abs(patt).max()
    i0 = np.argmin(np.abs(theta_deg))
    i = i0
    while i < len(p) - 1 and p[i] >= np.sqrt(0.5):
        i += 1
    # linear interpolation
    t = theta_deg[i - 1] + (np.sqrt(0.5) - p[i - 1]) * (theta_deg[i] - theta_deg[i - 1]) / (p[i] - p[i - 1])
    return 2 * t


def pyramidal_design(G0_dB, a, b, lam):
    """Optimum-gain pyramidal horn design, Balanis Sec. 13.4.3 (eqs 13-56..13-58)."""
    G0 = 10**(G0_dB / 10)
    al, bl = a / lam, b / lam

    def f(chi):
        lhs = (np.sqrt(2 * chi) - bl)**2 * (2 * chi - 1)
        rhs = (G0 / (2 * np.pi) * np.sqrt(3 / (2 * np.pi)) / np.sqrt(chi) - al)**2 * \
            (G0**2 / (6 * np.pi**3) / chi - 1)
        return lhs - rhs
    chi1 = G0 / (2 * np.pi * np.sqrt(2 * np.pi))
    chi = brentq(f, 0.5 * chi1, 2 * chi1)
    rho_e = chi * lam
    rho_h = G0**2 / (8 * np.pi**3) / chi * lam
    a1 = G0 / (2 * np.pi) * np.sqrt(3 / (2 * np.pi * chi)) * lam
    b1 = np.sqrt(2 * chi) * lam
    pe = (b1 - b) * np.sqrt((rho_e / b1)**2 - 0.25)
    ph = (a1 - a) * np.sqrt((rho_h / a1)**2 - 0.25)
    # rho1/rho2 measured from the apex to the aperture centre along the axis
    rho1 = np.sqrt(rho_e**2 - (b1 / 2)**2)
    rho2 = np.sqrt(rho_h**2 - (a1 / 2)**2)
    return dict(G0=G0, chi1=chi1, chi=chi, rho_e=rho_e, rho_h=rho_h, a1=a1, b1=b1,
                pe=pe, ph=ph, rho1=rho1, rho2=rho2)


def part_C():
    # common: X-band WR-90 guide at 10 GHz
    f = 10e9
    lam = C0 / f
    a, b = 22.86e-3, 10.16e-3
    k = 2 * np.pi / lam
    R["C_guide"] = dict(f=f, lam=lam, a=a, b=b)

    # --- C1 : universal H-plane directivity curves (Balanis Fig. 13.15 style)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    a1l = np.linspace(1, 30, 600)
    opt = []
    for i, r2 in enumerate([6, 10, 15, 20, 30, 50, 75, 100]):
        D = DH_sectoral(a1l * lam, b, r2 * lam, lam) * lam / b
        ax.plot(a1l, D, color=SERIES[i], ls=DASH[i], lw=1.3, label=f"$\\rho_2={r2}\\lambda$")
        j = np.argmax(D)
        ax.plot(a1l[j], D[j], "o", color=SERIES[i], ms=3.5)
        opt.append(dict(rho2=r2, a1_opt=a1l[j], a1_rule=np.sqrt(3 * r2), D_lam_b=D[j]))
    a_rule = np.sqrt(3 * np.array([6, 10, 15, 20, 30, 50, 75, 100]))
    ax.set_xscale("log")
    ax.set_xlabel(r"H-plane aperture $a_1/\lambda$")
    ax.set_ylabel(r"$\lambda D_H / b$")
    ax.set_title(r"H-plane sectoral horn directivity (dots: optimum, $a_1\approx\sqrt{3\lambda\rho_2}$)")
    ax.legend(frameon=False, ncol=2, fontsize=7, loc="upper left")
    save(fig, "C1_DH_universal.png")
    R["C_DH_opt"] = opt

    # --- C2 : H-plane sectoral horn design example: rho2 = 10 lambda, optimum a1
    rho2 = 10 * lam
    a1 = np.sqrt(3 * lam * rho2)
    theta = np.radians(np.linspace(-90, 90, 1441))
    E, H = horn_cuts(a1, b, np.inf, rho2, lam, theta)
    Hcf = H_plane_closed_form(a1, rho2, lam, theta)
    thd = np.degrees(theta)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(thd, db(H, -50), color=SERIES[0], label="H-plane ($\\phi=0^\\circ$), aperture integration")
    ax.plot(thd[::30], db(Hcf, -50)[::30], "o", ms=3.5, mfc="none", color=SERIES[0],
            label="H-plane, Fresnel-integral closed form")
    ax.plot(thd, db(E, -50), color=SERIES[1], ls="--", label="E-plane ($\\phi=90^\\circ$)")
    ax.set_xlim(-90, 90)
    ax.set_ylim(-50, 2)
    ax.set_xticks(range(-90, 91, 30))
    ax.set_xlabel(r"$\theta$ [deg]")
    ax.set_ylabel("Normalized pattern [dB]")
    ax.set_title(f"H-plane sectoral horn, $\\rho_2=10\\lambda$, $a_1={a1/lam:.2f}\\lambda$, $b={b/lam:.3f}\\lambda$")
    ax.legend(frameon=False, fontsize=7, loc="lower center")
    save(fig, "C2_Hsectoral_patterns.png")
    DH = DH_sectoral(a1, b, rho2, lam)
    DH_num = aperture_directivity(a1, b, np.inf, rho2, lam)
    R["C_Hsect"] = dict(rho2_lam=10, a1_lam=a1 / lam, t=a1**2 / (8 * lam * rho2),
                        DH=DH, DH_dB=10 * np.log10(DH), DH_num=DH_num,
                        HPBW_H=hpbw(thd, H), HPBW_E=hpbw(thd, E),
                        err_closed=float(np.max(np.abs(db(H, -50) - db(Hcf, -50))[np.abs(thd) < 60])))

    # --- C3 : effect of the H-plane flare phase error  t = a1^2/(8 lam rho2)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    a1 = 6 * lam
    for i, t in enumerate([0.0, 0.125, 0.25, 0.375, 0.5, 1.0]):
        r2 = np.inf if t == 0 else a1**2 / (8 * lam * t)
        _, H = horn_cuts(a1, b, np.inf, r2, lam, theta)
        ax.plot(thd, db(H, -50), color=SERIES[i], ls=DASH[i], lw=1.3,
                label="$t=0$ (open waveguide aperture)" if t == 0 else f"$t={t}$")
    ax.set_xlim(0, 90)
    ax.set_ylim(-50, 2)
    ax.set_xlabel(r"$\theta$ [deg] (H-plane)")
    ax.set_ylabel("Normalized pattern [dB]")
    ax.set_title(r"H-plane pattern vs phase error $t=a_1^2/(8\lambda\rho_2)$, $a_1=6\lambda$")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    save(fig, "C3_Hplane_phase_error.png")

    # --- C4 : pyramidal horn design (Balanis Example 13.6: 22.6 dB @ 11 GHz, WR-90)
    lam_ex = C0 / 11e9
    a_in, b_in = 0.9 * 2.54e-2, 0.4 * 2.54e-2
    des = pyramidal_design(22.6, a_in, b_in, lam_ex)
    Dp = DP_pyramidal(a_in, b_in, des["a1"], des["b1"], des["rho1"], des["rho2"], lam_ex)
    Dnum = aperture_directivity(des["a1"], des["b1"], des["rho1"], des["rho2"], lam_ex)
    eap = Dp / (4 * np.pi * des["a1"] * des["b1"] / lam_ex**2)
    s = des["b1"]**2 / (8 * lam_ex * des["rho1"])
    t = des["a1"]**2 / (8 * lam_ex * des["rho2"])
    E, H = horn_cuts(des["a1"], des["b1"], des["rho1"], des["rho2"], lam_ex, theta)
    R["C_pyr"] = dict(des, f=11e9, lam=lam_ex, a=a_in, b=b_in, Dp=Dp, Dp_dB=10 * np.log10(Dp),
                      Dnum=Dnum, Dnum_dB=10 * np.log10(Dnum), eap=eap, s=s, t=t,
                      HPBW_E=hpbw(thd, E), HPBW_H=hpbw(thd, H),
                      a1_in=des["a1"] / 2.54e-2, b1_in=des["b1"] / 2.54e-2,
                      rho_e_in=des["rho_e"] / 2.54e-2, rho_h_in=des["rho_h"] / 2.54e-2,
                      pe_in=des["pe"] / 2.54e-2)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(thd, db(E, -50), color=SERIES[1], ls="--", label="E-plane ($\\phi=90^\\circ$)")
    ax.plot(thd, db(H, -50), color=SERIES[0], label="H-plane ($\\phi=0^\\circ$)")
    ax.set_xlim(-90, 90)
    ax.set_ylim(-50, 2)
    ax.set_xticks(range(-90, 91, 30))
    ax.set_xlabel(r"$\theta$ [deg]")
    ax.set_ylabel("Normalized pattern [dB]")
    ax.set_title(f"Optimum pyramidal horn, 22.6 dB at 11 GHz: $a_1={des['a1']/lam_ex:.2f}\\lambda$, $b_1={des['b1']/lam_ex:.2f}\\lambda$")
    ax.legend(frameon=False, fontsize=7, loc="lower center")
    save(fig, "C4_pyramidal_patterns.png")

    # polar view of the same cuts
    fig, axs = plt.subplots(1, 2, subplot_kw=dict(projection="polar"), figsize=(6.4, 3.2))
    th2 = np.linspace(-np.pi, np.pi, 2881)
    E2, H2 = horn_cuts(des["a1"], des["b1"], des["rho1"], des["rho2"], lam_ex, th2)
    for ax, P, tl, c in [(axs[0], E2, "E-plane", SERIES[1]), (axs[1], H2, "H-plane", SERIES[0])]:
        polar_cut(ax, th2, db(P, -40), tl, c)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_title(tl + " [dB]", fontsize=9, pad=10)
        ax.set_thetagrids(range(0, 360, 45), fontsize=6)
        ax.tick_params(labelsize=6)
    fig.subplots_adjust(wspace=0.45)
    save(fig, "C5_pyramidal_polar.png")

    # 3-D pattern of the pyramidal horn
    TH, PH = np.meshgrid(np.linspace(0, np.pi / 2.2, 120), np.linspace(0, 2 * np.pi, 160))
    kx = 2 * np.pi / lam_ex * np.sin(TH) * np.cos(PH)
    ky = 2 * np.pi / lam_ex * np.sin(TH) * np.sin(PH)
    k_ex = 2 * np.pi / lam_ex
    Fx = Ix(kx.ravel(), des["a1"], des["rho2"], k_ex).reshape(kx.shape)
    Fy = Iy(ky.ravel(), des["b1"], des["rho1"], k_ex).reshape(ky.shape)
    F = np.abs((1 + np.cos(TH)) / 2 * Fx * Fy)
    Fd = np.clip(20 * np.log10(F / F.max()), -40, 0)
    rr = (Fd + 40) / 40
    fig = plt.figure(figsize=(4.6, 3.8))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(rr * np.sin(TH) * np.cos(PH), rr * np.sin(TH) * np.sin(PH), rr * np.cos(TH),
                    facecolors=plt.cm.Blues(0.25 + 0.75 * rr), rstride=2, cstride=2,
                    linewidth=0, shade=False)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlim(-0.55, 0.55); ax.set_ylim(-0.55, 0.55); ax.set_zlim(0, 1.05)
    ax.view_init(elev=22, azim=-55)
    ax.set_xlabel("x (H-plane)", fontsize=7)
    ax.set_ylabel("y (E-plane)", fontsize=7)
    ax.set_zlabel("z", fontsize=7)
    ax.tick_params(labelsize=5)
    ax.set_title("Pyramidal horn 3-D pattern (40 dB range)", fontsize=9)
    save(fig, "C6_pyramidal_3D.png")

    # --- C7 : pyramidal horn gain vs frequency (fixed geometry of the design)
    fr = np.linspace(8.2e9, 12.4e9, 120)
    Dv = [DP_pyramidal(a_in, b_in, des["a1"], des["b1"], des["rho1"], des["rho2"], C0 / ff) for ff in fr]
    Dideal = [4 * np.pi * des["a1"] * des["b1"] / (C0 / ff)**2 for ff in fr]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(fr / 1e9, 10 * np.log10(Dv), color=SERIES[0], label="pyramidal horn $D_P$ (Balanis 13-52)")
    ax.plot(fr / 1e9, 10 * np.log10(Dideal), color=SERIES[1], ls="--",
            label=r"uniform-phase aperture $4\pi a_1b_1/\lambda^2$")
    ax.axvline(11, color="#999999", lw=0.8)
    ax.set_xlabel("Frequency [GHz]  (X-band, WR-90)")
    ax.set_ylabel("Directivity [dBi]")
    ax.set_title("Directivity of the designed horn across the band")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "C7_pyramidal_vs_freq.png")
    R["C_band"] = dict(D_8p2=10 * np.log10(Dv[0]), D_12p4=10 * np.log10(Dv[-1]))

    # --- C8: E-plane and H-plane directivity, pyramidal horn validation table
    checks = []
    for (a1l_, b1l_, r1l, r2l) in [(5.5, 2.75, 6, 6), (8, 6, 15, 20), (12, 9, 30, 50)]:
        a1_, b1_, r1, r2 = a1l_ * lam, b1l_ * lam, r1l * lam, r2l * lam
        Df = DP_pyramidal(a, b, a1_, b1_, r1, r2, lam)
        Dn = aperture_directivity(a1_, b1_, r1, r2, lam)
        checks.append(dict(a1=a1l_, b1=b1l_, rho1=r1l, rho2=r2l,
                           Dformula_dB=10 * np.log10(Df), Dnum_dB=10 * np.log10(Dn)))
    R["C_checks"] = checks
    return dict(a1l=a1l.tolist(),
                DH={str(r2): (DH_sectoral(a1l * lam, b, r2 * lam, lam) * lam / b).tolist()
                    for r2 in [6, 10, 20, 50, 100]},
                thd=thd[::4].tolist(), E=db(E, -50)[::4].tolist(), H=db(H, -50)[::4].tolist())


if __name__ == "__main__":
    webA = part_A()
    webB = part_B()
    webC = part_C()

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.integer):
            return int(o)
        return o
    with open("results.json", "w") as fh:
        json.dump(clean(R), fh, indent=1)
    with open("web_data.json", "w") as fh:
        json.dump(clean(dict(A=webA, B=webB, C=webC)), fh)
    print(json.dumps(clean(R), indent=1))
