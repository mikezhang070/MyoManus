"""Rebuild only the 190 mm MyoManus architecture plate."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
import numpy as np
from anatomical_hand_renderer import render_hand_image

OUT = Path(__file__).resolve().parents[1] / "figures" / "Fig1_Architecture_Digital_Twin"
RED, BLUE, GREEN, BLACK = "#913c36", "#3d5e85", "#486635", "#222222"


def main():
    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42})
    w = 190 / 25.4
    fig = plt.figure(figsize=(w, w * 818 / 1350), dpi=600)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1350), ylim=(818, 0))
    ax.axis("off")

    def box(x, y, width, height, color="#f4f4f4", edge="none", style="-"):
        ax.add_patch(FancyBboxPatch((x,y), width,height,boxstyle="round,pad=0,rounding_size=4",
                     fc=color,ec=edge,lw=.53,ls=style,zorder=1))

    def label(x,y,s,size=7.4,c=BLACK,b=False,align="center",limit=None):
        t = ax.text(x,y,s,ha=align,va="center",fontsize=size,color=c,
                    weight="bold" if b else "normal",linespacing=1.02,zorder=6)
        if limit:
            width = t.get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width * 1350
            if width > limit:
                t.set_fontsize(size * limit / width)

    def panel(x,y,width,height,title,c=BLACK,dash=False):
        box(x,y,width,height,"white","#999","--" if dash else "-")
        box(x+1,y+1,width-2,40,"#ededed")
        label(x+13,y+20,title,8.7,c,True,"left",width-24)

    def arrow(points,c=BLACK,ls="-"):
        ax.plot(*zip(*points),color=c,lw=.8,ls=ls,zorder=4)
        ax.annotate("",points[-1],points[-2],arrowprops=dict(arrowstyle="-|>",color=c,
                    lw=.8,ls=ls,shrinkA=0,shrinkB=0,mutation_scale=8),zorder=5)

    def card(x,y,width,height,title,rows,c=BLACK,bg="#f4f4f4"):
        box(x,y,width,height,bg)
        label(x+width/2,y+height*.19,title,7.9,c,True,limit=width-10)
        for pos,s in zip(np.linspace(.47,.82,len(rows)),rows):
            label(x+width/2,y+height*pos,s,7.25,limit=width-14)

    panel(14,18,362,154,"Data & Causal Front-End")
    for i,s in enumerate(["PhysioMio: N = 48 (238 sess., 64-ch)","Figshare: N = 20 (599 + 298 trials)",
                          "Causal IIR: 12-ch 4th-order (25 Hz)"]):
        label(27,82+i*31,s,7.6,align="left")
    panel(429,18,907,154,"Module 1 · Clinical–Identity Screen (Offline)",BLUE)
    card(441,70,286,89,"State → USE",["RMS & ext./flex. ratio","(AUC = 0.940)"],GREEN,"#eaf0e7")
    card(740,70,286,89,"Identity → BLOCK",[r"Spatial $C_B$","(72.1% between-subj.)"],RED,"#f5e9e7")
    card(1039,70,285,89,"Task Screen (TIS)",["Top-3 ADL grasps","(sphere, pinch, diameter)"])
    arrow([(376,95),(429,95)])
    arrow([(194,172),(194,222)])
    label(206,195,r"$a_{\rm ext}, a_{\rm flx}, u_{1:12}, \theta$",align="left")
    arrow([(1283,172),(1283,222)],BLUE,"--")
    label(1266,186,"state-sensitive features",7.2,BLUE,align="right")
    panel(14,222,362,535,"Module 2 · Grey-Box Neuromusculoskeletal Twin",RED)
    box(30,278,335,140)
    label(197,294,"ODE Identification",8,BLACK,True)
    for i,s in enumerate([r"$I_{\rm eff}\ddot{\theta}=g_{\rm f}a_{\rm flx}-g_{\rm e}a_{\rm ext}+c_{\rm coact}a_{\rm ext}a_{\rm flx}$",
                          r"$+\ \gamma\max(0,-\dot{\theta}-v_{\rm ode})$",
                          r"$-\ K(\theta-\theta_0)-b\dot{\theta}+c_0$","7-param convex LSQ · Decoder fit: Reps 1–2"]):
        label(197,323+i*26,s,7.15,limit=324)
    card(30,449,335,134,r"4D Surrogate Profile $\hat{\psi}_i$",
         [r"$(\alpha_{\rm ext},\beta_{\rm coact},\gamma_{\rm spast},K_{\rm pass})$",
          "Reps 1–3 features (+ ODE K)", "Within-group ICC = 0.88–0.97"],RED,"#f5e9e7")
    box(30,596,335,145)
    label(197,617,"Causal TCN & Conformal PI",7.9,BLACK,True)
    label(197,649,r"$\hat{\theta}=\hat{\theta}_{\rm phys}+\Delta\hat{\theta}_{\rm TCN}$")
    label(197,680,"Empirical 90% PI: 88.4% (Rep-3 cal.)",limit=320)
    label(197,713,"Hold-out 4.78° · 3.6 ms/step CPU",limit=320)
    arrow([(194,211),(387,211),(387,473),(365,473)])
    arrow([(198,418),(198,449)],"#666","--")
    label(211,433.5,"+K (Reps 1–3)",6.7,"#666",align="left")
    arrow([(30,348),(21,348),(21,668),(30,668)],"#888")
    panel(429,222,516,535,"Hand–Glove Twin · In-Silico Plant (N = 10)",dash=True)
    arrow([(365,506),(429,506)])
    arrow([(400,506),(400,208),(1096,208),(1096,222)])
    label(397,526,r"$\hat{\psi}_i$")
    rgb,anchors=render_hand_image(2000,1650,ss=2)
    yy,xx=np.where(rgb.min(axis=2)<145)
    scale=min(360/np.ptp(xx),297/np.ptp(yy))
    x0,y0=690-scale*(xx.min()+xx.max())/2,463-scale*(yy.min()+yy.max())/2
    artist=ax.imshow(rgb,extent=(x0,x0+2000*scale,y0+1650*scale,y0),zorder=2)
    artist.set_clip_path(plt.Rectangle((431,265),512,354,transform=ax.transData))
    for key,x,y,s,c,dx,dy in [
        ("electrode_top",511,282,"sEMG electrodes","#555",26,12),
        ("valve",703,285,r"Valve: $P(t)$",BLUE,-46,9),
        ("extensor",482,334,"Extensors\n"+r"$\alpha_{\rm ext}$",RED,38,5),
        ("flexor",501,545,r"Flexors $\gamma_{\rm spast}$",RED,37,-12),
        ("glove_IV",800,340,r"Bellows glove $\tau_{\rm glove}(P)$",BLUE,10,12),
        ("pip_V",895,396,"MCP/PIP\n"+r"$\theta,\ K_{\rm pass}$",BLACK,0,22)]:
        a,b=anchors[key]*scale+[x0,y0]
        ax.plot([x+dx,a],[y+dy,b],color=c,lw=.55,zorder=4)
        ax.scatter(a,b,s=6,color=c,edgecolor="white",lw=.4,zorder=5)
        label(x,y,s,7.5,c)
    label(482,483,"± mismatch",7)
    box(441,620,492,125)
    label(687,636,"Coupled Plant Dynamics (In-Silico Testbed)",7.7,BLACK,True)
    label(687,674,r"$I_{\rm hand}\ddot{\theta}=-K_{\rm pass}(\theta-\theta_r)-B\dot{\theta}+\tau_{\rm coact}+\tau_{\rm refl}-\tau_{\rm ext}-\tau_{\rm glove}(P)$",limit=476)
    label(687,721,"Xia–Frey fatigue · Emken slacking · ±15–35% & NL mismatch",limit=475)
    panel(1009,222,327,535,"Module 3 · FS-AAN Controller",GREEN)
    card(1020,278,300,125,"4D Twin-Driven Calibration",
         [r"$v_{\rm ctrl}=v_r(\gamma_{\rm spast}),\ T_{\rm ext}(v_r, A)$", r"$P_{\rm ff}(\alpha_{\rm ext},\beta_{\rm coact},K_{\rm pass}, A)$"])
    box(1020,433,300,141)
    label(1170,451,"Observer & Safety Supervisor",7.8,BLACK,True)
    label(1170,477,r"State sEMG, $P(t)\ \rightarrow\ \hat{M}_F(t),\ \hat{S}(t)$")
    label(1170,502,"Over-Assistance Load-Share Monitor",6.9,limit=288)
    label(1170,529,r"Brake ($v>0.85\,h_v v_{\rm ctrl}$), Rest ($\hat{M}_F>0.28$)",limit=285)
    label(1170,555,r"Shed ($\hat{S}>0.15$)")
    box(1020,606,300,135,"#f5e9e7")
    label(1170,630,"Assist-as-Needed Law",8,RED,True)
    label(1170,666,r"$P_{\rm cmd}=p_{\rm nom}$ (brake) or $\max(P_{\rm fl},p_{\rm nom})$",limit=285)
    label(1170,700,r"Cohort mean: $\tau_{\rm spast}=0.056$ N·m,")
    label(1170,724,r"$M_F=0.350$")
    for a,b in [(403,433),(574,606)]:
        arrow([(1170,a),(1170,b)])
    arrow([(1320,341),(1329,341),(1329,503),(1320,503)],"#888")
    arrow([(1329,503),(1329,674),(1320,674)],"#888")
    arrow([(945,503),(1020,503)])
    label(977,472,"sEMG,\n"+r"$\theta,\omega$",7)
    arrow([(1020,673),(945,673)],RED)
    label(978,652,r"$P_{\rm cmd}$",7,RED)
    arrow([(194,757),(194,793),(1176,793),(1176,757)],"#888","--")
    label(680,774,r"$\hat{\theta}$ & PI replay to controller: evaluated in silico (25 Hz)",7.6,"#555")
    for suffix in [".png",".pdf"]:
        fig.savefig(OUT.with_suffix(suffix),dpi=600)
    with Image.open(OUT.with_suffix(".png")) as im:
        im.convert("RGB").save(OUT.with_suffix(".tif"),dpi=(600,600),compression="tiff_lzw")
    plt.close(fig)


if __name__ == "__main__":
    main()
